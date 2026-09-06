#!/usr/bin/env python3
"""FfnWorkerBatching 场景批量跑批 + golden 二进制对拍。

用法:
    python3 run_scenarios.py --bin <编译好的 test_aclnn_ffn_v> [--out result.csv] [--quick]

对每个场景:编译好的驱动 --dump 落盘 8 个输出 → 按同参数跑 golden → torch.equal 逐输出对拍。
判据:二进制一致(rtol=atol=0),本算子非计算类,无容差空间。

⚠️ 关键:NORM(need_schedule=0)的 expert_id 取自 `ffn.expert_ids_buf`(驱动按全局 i%E 填),
   RECV(need_schedule=1)取自 token_info 的 FfnDataDesc(驱动按每块 i%E 填)。
   A>1 时两者不同,golden 必须按路径分别构造,否则对拍结论无意义。
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from ffn_worker_batching_golden import golden, compare  # noqa: E402

Y_TORCH = {0: torch.float16, 1: torch.bfloat16, 2: torch.int8}
DT_NAME = {0: "float16", 1: "bfloat16", 2: "int8"}


def scenarios(quick):
    """场景矩阵。规范 §5.1 要求支持的每条通路各 ≥50 case;这里按维度正交展开到 60+,
    6 条主路径(3 dtype × 2 调度路径)必覆盖,各维度边界逐条打到。"""
    base = dict(a=1, m=1, bs=8, k=9, h=4096, e=8)
    out = []
    for td in (0, 1, 2):
        for ns in (0, 1):
            out.append((f"主路径_td{td}_ns{ns}", {**base, "token_dtype": td, "need_schedule": ns}))
    if quick:
        return out
    dims = [
        ("A", "a", [1, 2, 4, 16, 64]),          # 1=下界
        ("BS", "bs", [1, 2, 8, 32, 64]),        # 1=下界
        ("K", "k", [1, 3, 9, 32, 64]),          # 1=下界 64=MAX_K_NUM 上界
        ("H", "h", [128, 512, 4096, 8192]),     # 128=原用例盲区 8192=大值
        ("E", "e", [1, 8, 1024, 1025]),         # 1024=GROUP_LIST_UB_CAPACITY 分界 1025=触发 FlushOut
        ("M", "m", [1, 2, 4]),
    ]
    for dname, key, vals in dims:
        for v in vals:
            for td in (0, 2):                   # 每个边界点叠 fp16 与 int8 两种 payload 宽度
                for ns in (0, 1):
                    out.append((f"{dname}={v}_td{td}_ns{ns}",
                                {**base, key: v, "token_dtype": td, "need_schedule": ns}))
    # ---- 非对齐 / 尾块 / 组合覆盖 ----
    # 上面是"每次只动一维"的正交扫描,取值又全是 2 的幂,测不到:
    #   ① 行宽非 32B 对齐(fp16 行 =2H 字节、int8 行 =H+32) → DataCopyPad 尾块;
    #   ② Y 非 32 的倍数 → sort 的 ONE_REPEAT_SORT_NUM=32 粒度补齐(Duplicate MIN_FP32 那段);
    #   ③ E 非 UB 容量整倍 → group_list 分批 FlushOut 的尾批;
    #   ④ 多维**同时**取奇值 → 各维余数叠加(单维扫描永远碰不到)。
    odd = [
        dict(a=3, bs=5, k=7, h=4097, e=13),      # Y=105(非32倍) 行宽 8194B/4129B 全非对齐
        dict(a=7, bs=3, k=11, h=127, e=3),       # 小 H 尾块 + Y=231
        dict(a=17, bs=3, k=11, h=1000, e=1023),  # E=1023 卡 FlushOut 分界下沿
        dict(a=13, bs=7, k=5, h=255, e=1027),    # E=1027 分界上沿尾批
        dict(a=5, bs=13, k=3, h=513, e=7),       # Y=195
        dict(a=33, bs=1, k=63, h=129, e=127),    # K=63(MAX_K_NUM-1) 单 BS
        dict(a=1, bs=1, k=1, h=1, e=1),          # 全下界:Y=1,H=1
        dict(a=2, bs=3, k=5, h=4095, e=17),      # H 差 1 到 4096
        dict(a=11, bs=5, k=9, h=6143, e=31),     # 大 H 非对齐,Y=495
        dict(a=4, bs=9, k=13, h=33, e=5),        # Y=468,H=33
        dict(a=23, bs=2, k=7, h=1023, e=1025),   # Y=322 + E 跨 1024
        dict(a=9, bs=7, k=3, h=2049, e=61),      # Y=189
    ]
    for i, ov in enumerate(odd):
        for td in (0, 1, 2):
            for ns in (0, 1):
                out.append((f"非对齐{i + 1}_A{ov['a']}BS{ov['bs']}K{ov['k']}H{ov['h']}E{ov['e']}_td{td}_ns{ns}",
                            {**base, **ov, "token_dtype": td, "need_schedule": ns}))

    # 去重(不同维度的默认值会重复)
    seen, uniq = set(), []
    for tag, p in out:
        k = tuple(sorted(p.items()))
        if k in seen:
            continue
        seen.add(k); uniq.append((tag, p))
    return uniq



def kernel20():
    """20 例快验集:小步快跑用。每一例堵一个不同的洞,不是随机抽样。

    覆盖:3 dtype × NORM(100)/RECV(101) 双 tilingKey;对齐/非对齐行宽;Y 是/不是 32 倍数;
    E 跨 GROUP_LIST_UB_CAPACITY(1023/1024/1025)与上界 8192;单核/多核;各维上下界;M>1;mask。
    """
    b = dict(a=1, m=1, bs=8, k=9, h=4096, e=8)
    c = []
    for td in (0, 1, 2):                                    # 1-6 主路径
        for ns in (0, 1):
            c.append((f"k20_主路径_td{td}_ns{ns}", {**b, "token_dtype": td, "need_schedule": ns}))
    c += [
        # 7-8 今天那个缺陷的复现配置(大 Y 多核 group_listing + 大 E),两条路径都打
        ("k20_bug复现_E1023_td0_ns0", {**b, "a": 17, "bs": 3, "k": 11, "h": 1000, "e": 1023,
                                        "token_dtype": 0, "need_schedule": 0}),
        ("k20_bug复现_E1023_td2_ns1", {**b, "a": 17, "bs": 3, "k": 11, "h": 1000, "e": 1023,
                                        "token_dtype": 2, "need_schedule": 1}),
        # 9-11 E 跨 UB 容量分界与上界
        ("k20_E1024分界_td0_ns0", {**b, "e": 1024, "token_dtype": 0, "need_schedule": 0}),
        ("k20_E1025_FlushOut_td2_ns1", {**b, "e": 1025, "token_dtype": 2, "need_schedule": 1}),
        ("k20_E8192上界_td0_ns0", {**b, "e": 8192, "token_dtype": 0, "need_schedule": 0}),
        # 12-13 大 Y 多核(触发多核 group_listing 分支)
        ("k20_大Y多核_td0_ns0", {**b, "a": 64, "bs": 16, "h": 512, "token_dtype": 0, "need_schedule": 0}),
        ("k20_大Y多核_td2_ns1", {**b, "a": 64, "bs": 16, "h": 512, "token_dtype": 2, "need_schedule": 1}),
        # 14 全下界:Y=1,H=1,E=1(int8 尾部 fp32 scale 的非对齐起点)
        ("k20_全下界_td2_ns0", {**b, "a": 1, "bs": 1, "k": 1, "h": 1, "e": 1,
                                "token_dtype": 2, "need_schedule": 0}),
        # 15-16 多维同时取奇值:Y 非 32 倍数 + 行宽非 32B 对齐
        ("k20_非对齐Y105_td1_ns0", {**b, "a": 3, "bs": 5, "k": 7, "h": 4097, "e": 13,
                                    "token_dtype": 1, "need_schedule": 0}),
        ("k20_非对齐Y231_td2_ns1", {**b, "a": 7, "bs": 3, "k": 11, "h": 127, "e": 3,
                                    "token_dtype": 2, "need_schedule": 1}),
        # 17-18 各维上界
        ("k20_K64上界_td0_ns0", {**b, "k": 64, "token_dtype": 0, "need_schedule": 0}),
        ("k20_A1024上界_td0_ns1", {**b, "a": 1024, "bs": 1, "k": 1, "token_dtype": 0, "need_schedule": 1}),
        # 19 M>1(token_info 块跨度)
        ("k20_M4_td2_ns0", {**b, "m": 4, "token_dtype": 2, "need_schedule": 0}),
        # 20 大 H(单行超 UB 切分)
        ("k20_H8192_td1_ns1", {**b, "h": 8192, "token_dtype": 1, "need_schedule": 1}),
    ]
    return c


def build_inputs_from_dump(dump: Path, p):
    """读驱动**实际用的**输入字节,不再在 golden 侧另行生成。

    两边各自复现同一套 PRNG 看着可行,实则极脆:C++ 的 uint64 逻辑右移与 torch int64 的算术
    右移在负数上结果不同,导致"随机数"两边不一致、y 全面对不上(实测踩过)。直接读实际输入,
    这一整类风险消失。
    """
    A, M, BS, K, E = p["a"], p["m"], p["bs"], p["k"], p["e"]
    H, td = p["h"], p["token_dtype"]
    Y = A * BS * K
    rd = lambda n, dt: torch.frombuffer(bytearray((dump / f"{n}.bin").read_bytes()), dtype=dt)
    ti = rd("in_token_info", torch.int32).clone()
    # token_data_buf 是 [A, M, BS, K, HS]:每 session 常驻 M 个 micro batch(见驱动内注释)
    tdata = rd("in_token_data", torch.int8).clone().reshape(A * M * BS * K, -1)
    mbids = rd("in_micro_batch_ids", torch.int32).clone()
    if p["need_schedule"] == 0:
        # NORM 路径读的是 expert_ids_buf,把它回填进 token_info 供 golden 使用
        eid = rd("in_expert_ids", torch.int32)
        per_blk = 2 + BS * K
        for s in range(A):
            for m in range(M):
                b = (s * M + m) * per_blk
                ti[b + 2:b + 2 + BS * K] = eid[s * BS * K:(s + 1) * BS * K]
    return ti, tdata, mbids


def load_npu(dump: Path, p, Y):
    """读驱动落盘的 8 个 .bin。全程 torch,与 golden 保持同一套张量库。"""
    E, H, td = p["e"], p["h"], p["token_dtype"]

    def rd(name, dtype):
        return torch.frombuffer(bytearray((dump / f"{name}.bin").read_bytes()), dtype=dtype)

    return {
        "y": rd("y", Y_TORCH[td]).reshape(Y, H),
        "group_list": rd("group_list", torch.int64).reshape(E, 2),
        "session_ids": rd("session_ids", torch.int32),
        "micro_batch_ids": rd("micro_batch_ids", torch.int32),
        "token_ids": rd("token_ids", torch.int32),
        "expert_offsets": rd("expert_offsets", torch.int32),
        "dynamic_scale": rd("dynamic_scale", torch.float32),
        "actual_token_num": rd("actual_token_num", torch.int64),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="编译好的 aclnn 驱动")
    ap.add_argument("--out", default="scenario_result.csv")
    ap.add_argument("--k20", action="store_true", help="20 例快验集(见 kernel20())")
    ap.add_argument("--quick", action="store_true", help="只跑 6 条主路径")
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    a = ap.parse_args()

    # 驱动需要 CANN + driver 的 LD_LIBRARY_PATH,但**只能给子进程**:
    # 把 CANN lib64 塞进本 python 进程的 LD_LIBRARY_PATH 会让解释器找不到 numpy。
    v = f"{a.cann}/opp/vendors/{a.vendor}"
    child_env = {**os.environ, "LD_LIBRARY_PATH": ":".join([
        f"{a.cann}/lib64", f"{v}/op_api/lib",
        "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"])}

    HEADER = ["testcase", "dtype", "shape", "attributes", "tilingKey", "判定指标", "结论"]
    # 增量写盘:每例跑完立刻 flush。整批只在末尾写的话,中途崩一次前面全白跑(实测崩在 79/86 丢了 78 例)。
    fh = open(a.out, "w", newline="", encoding="utf-8-sig")
    wr = csv.writer(fh)
    wr.writerow(HEADER)
    fh.flush()

    rows, npass, nfail = [], 0, 0
    for tag, p in (kernel20() if a.k20 else scenarios(a.quick)):
        with tempfile.TemporaryDirectory() as d:
            cmd = [a.bin, "--dump", d]
            for k in ("a", "m", "bs", "k", "h", "e", "token_dtype", "need_schedule"):
                cmd += [f"--{k}", str(p[k])]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=child_env)
            shape = f"A{p['a']}xM{p['m']}xBS{p['bs']}xK{p['k']}xH{p['h']}xE{p['e']}"
            if r.returncode != 0:
                rows.append([tag, DT_NAME[p["token_dtype"]], shape, "", 
                             100 if p["need_schedule"] == 0 else 101, "驱动未正常退出",
                             "DRIVER_FAIL:" + (r.stderr.strip().splitlines()[-1][:100] if r.stderr.strip() else "rc!=0")])
                nfail += 1
                continue
            ti, tdata, mbids = build_inputs_from_dump(Path(d), p)
            Y = p["a"] * p["bs"] * p["k"]
            try:
                g = golden(ti, tdata,
                           session_num=p["a"], micro_batch_num=p["m"], micro_batch_size=p["bs"],
                           selected_expert_num=p["k"], expert_num=p["e"], hidden_size=p["h"],
                           token_dtype=p["token_dtype"], need_schedule=p["need_schedule"], micro_batch_ids=mbids)
            except Exception as e:  # noqa: BLE001  单例异常不中断整批
                rows.append([tag, DT_NAME[p["token_dtype"]], shape, "",
                             100 if p["need_schedule"] == 0 else 101, "golden 计算异常",
                             "GOLDEN_ERR:" + str(e)[:100]])
                nfail += 1
                wr.writerow(rows[-1]); fh.flush()
                print(f"  GOLDEN_ERR  {tag}")
                continue
            try:
                npu = load_npu(Path(d), p, Y)
            except Exception as e:  # noqa: BLE001
                rows.append([tag, DT_NAME[p["token_dtype"]], shape, "",
                             100 if p["need_schedule"] == 0 else 101, "输出读取失败", "LOAD_FAIL:" + str(e)[:100]])
                nfail += 1
                continue
            ok, detail = compare(npu, g)
            bad = ";".join(f"{k}:{v}" for k, v in detail.items() if v != "PASS")
            npass_out = sum(1 for v in detail.values() if v == "PASS")
            rows.append([tag, DT_NAME[p["token_dtype"]],
                         # shape 列要能看出**每一维**的变化:只写 y 的话,E 扫描(group_list=[E,2])
                         # 与 M 扫描(token_info 块数 A*M)在表里会长得一模一样,看着像重复用例。
                         (f"schedule_context=[1024];y=[{Y},{p['h']}];group_list=[{p['e']},2];"
                          f"ids=[{Y}]x4;token_info=[{p['a']}x{p['m']}x(2+{p['bs']*p['k']})]"),
                         f"expert_num={p['e']},max_out_shape=[{p['a']},{p['bs']},{p['k']},{p['h']}],"
                         f"token_dtype={p['token_dtype']},need_schedule={p['need_schedule']},layer_num=1",
                         100 if p["need_schedule"] == 0 else 101,
                         f"{npass_out}/8 输出二进制一致",
                         "PASS" if ok else f"FAIL({bad[:120]})"])
            npass, nfail = npass + int(ok), nfail + int(not ok)
        wr.writerow(rows[-1])
        fh.flush()
        print(f"  {str(rows[-1][6])[:11]:11s} {tag:22s} {shape}")

    fh.close()
    print(f"\n合计 {len(rows)} 例:PASS {npass} / 非PASS {nfail}  ->  {a.out}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
