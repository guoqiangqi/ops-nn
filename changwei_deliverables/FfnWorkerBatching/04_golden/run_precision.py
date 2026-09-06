#!/usr/bin/env python3
"""新精度档(precision/)用例:四维易错 case 导向,~100 例。

规范要求本档聚焦四维:少量正常 + 低精度(bf16/int8) + inf/nan range + -1/-2 动态 shape,
每维按适用性裁剪,不适用的标"不涉及"并给依据。本算子的裁剪:

  ① 少量正常        —— 覆盖,3 dtype × NORM/RECV 主形态
  ② 低精度 bf16/int8 —— 覆盖,且是重点:bf16 与 int8 的 payload 行宽不同(2H vs H+32),
                        int8 还多一路 dynamic_scale(尾部 32B 的 fp32)
  ③ inf/nan range   —— **覆盖**(--fill 1):本算子按字节原样搬运,这一维验的是
                        "位模式一个 bit 都不能被改动"——±inf/quiet NaN/signaling NaN/
                        denormal/-0/最大值 的位模式逐个铺进 payload 与 fp32 scale。
                        (注意 torch.equal 对 NaN 恒 False,故 compare() 走位型比较)
  ④ -1/-2 动态 shape —— **不涉及**(kernel 腿):输入 schedule_context 是定长 [1024] 结构体,
                        输出 shape 由 max_out_shape 属性静态推导,kernel 侧不存在 -1/-2 形态;
                        动态 shape 属 GE infershape 能力,证据在 invoke_path/ 的 geir 腿。

判据:与 golden 逐输出**二进制一致**。三方 ratio 不适用——本算子无浮点算术,误差恒为 0,
比值分子分母同为 0;同算法竞品腿仍用于性能对标(performance/ 与 invoke_path/)。
"""
import argparse
import random
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "golden"))
from ffn_worker_batching_golden import compare, error_metrics, golden  # noqa: E402
from run_scenarios import DT_NAME, build_inputs_from_dump, load_npu  # noqa: E402


def golden_of(dump: Path, p):
    """读驱动实际用的输入(含 inf/nan 位模式)出 golden,口径与 run_scenarios 一致。"""
    ti, tdata, mbids = build_inputs_from_dump(dump, p)
    return golden(ti, tdata, session_num=p["a"], micro_batch_num=p["m"], micro_batch_size=p["bs"],
                  selected_expert_num=p["k"], expert_num=p["e"], hidden_size=p["h"],
                  token_dtype=p["token_dtype"], need_schedule=p["need_schedule"], micro_batch_ids=mbids)


def cases():
    """四维用例。**每例 shape 都不同**:各维联合取值,而不是从同一个 base 只改一维——
    后者会让上百条用例其实只有十来种形态,重复度过高、覆盖是假的。
    形态池按"行宽对齐性 × Y 规模 × 专家数 × micro batch 数"交叉铺开,含非对齐与边界。"""
    # (a, m, bs, k, h, e):行宽 H 覆盖 1/奇数/非 32B 对齐/大值;Y 覆盖 1 到十万级;E 覆盖 1 到上界
    # 手工锚点:各维端点与已知易错形态(H=1/非 32B 对齐/E 上界/A 上界/BS*K 非 2 的幂/M>1)
    anchors = [
        (1, 1, 1, 1, 1, 1), (1, 1, 8, 9, 4096, 8), (3, 1, 5, 7, 33, 13),
        (2, 2, 3, 11, 255, 61), (7, 1, 3, 11, 1, 1025), (17, 1, 3, 11, 1000, 1023),
        (32, 1, 16, 4, 256, 8192), (64, 4, 5, 9, 128, 4096), (100, 1, 3, 63, 64, 189),
        (512, 2, 1, 64, 1, 8192), (1024, 1, 1, 1, 4097, 1), (16, 1, 8, 9, 512, 2049),
    ]
    # 其余按固定种子联合采样,保证**每例一个不同形态**(只改一维会让上百条用例其实只有十来种)
    rng = random.Random(20260812)
    pool, seen = list(anchors), set(anchors)
    while len(pool) < 160:
        a_ = rng.choice([1, 2, 3, 5, 8, 13, 17, 32, 64, 100, 250, 512, 1024])
        m_ = rng.choice([1, 1, 1, 2, 4])
        bs_ = rng.choice([1, 2, 3, 5, 8, 11, 16, 32, 64])
        k_ = rng.choice([1, 2, 3, 7, 9, 11, 16, 31, 63, 64])
        h_ = rng.choice([1, 33, 127, 129, 255, 512, 1000, 1023, 2049, 4096, 4097, 8192])
        e_ = rng.choice([1, 2, 7, 61, 127, 331, 1023, 1025, 2049, 4096, 8192])
        row = (a_ + 32) if False else (h_ + 32)          # int8 行宽上界,仅用于显存估算
        if a_ * m_ * bs_ * k_ * max(row, h_ * 2) > (2 << 30):   # 显存护栏:单例 token_data ≤ 2GB
            continue
        t = (a_, m_, bs_, k_, h_, e_)
        if t in seen:
            continue
        seen.add(t)
        pool.append(t)

    def mk(i, **ov):
        a, m, bs, k, h, e = pool[i % len(pool)]
        return dict(a=a, m=m, bs=bs, k=k, h=h, e=e, fill=0, **ov)

    out, i = [], 0
    # ① 少量正常:3 dtype × 双路径
    for td in (0, 1, 2):
        for ns in (0, 1):
            out.append((f"正常_td{td}_ns{ns}", {**mk(i), "token_dtype": td, "need_schedule": ns}))
            i += 1
    # ② 低精度 bf16/int8:本档重点(行宽 2H vs H+32,int8 还多一路 dynamic_scale)
    for j in range(100):
        td = 1 if j % 2 == 0 else 2
        out.append((f"低精度{j:03d}_td{td}_ns{j % 2}",
                    {**mk(i), "token_dtype": td, "need_schedule": j % 2}))
        i += 1
    # ③ inf/nan range:位模式原样透传(--fill 1);每三例带一次半 mask / 全 mask
    for j in range(44):
        a_, m_, bs_, k_, h_, e_ = pool[i % len(pool)]
        ov = {"mask": max(1, a_ * bs_ * k_ // 2)} if j % 3 == 1 else ({"mask": -1} if j % 3 == 2 else {})
        td = j % 3
        out.append((f"infnan{j:03d}_td{td}", {**mk(i), **ov, "token_dtype": td,
                                              "need_schedule": j % 2, "fill": 1}))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", default="precision_result.csv")
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    a = ap.parse_args()
    v = f"{a.cann}/opp/vendors/{a.vendor}"
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([
        f"{a.cann}/lib64", f"{v}/op_api/lib",
        "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"])}

    rows, npass = [], 0
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["testcase", "dtype", "shape", "attributes", "tilingKey",
                     "max_abs_err", "mere", "mare", "门限th", "判定指标", "结论"])
        for tag, p in cases():
            Y = p["a"] * p["bs"] * p["k"]
            em = None
            with tempfile.TemporaryDirectory() as d:
                cmd = [a.bin]
                for k in ("a", "m", "bs", "k", "h", "e", "token_dtype", "need_schedule", "fill"):
                    cmd += [f"--{k}", str(p[k])]
                if p.get("mask"):
                    cmd += ["--mask", str(p["mask"])]
                cmd += ["--dump", d]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
                except subprocess.TimeoutExpired:
                    verdict, metric = "FAIL(超时未返回)", "timeout"
                    r = None
                if r is not None:
                    if r.returncode != 0:
                        verdict, metric = "FAIL(未正常执行)", f"驱动退出码 {r.returncode}"
                    else:
                        npu_out, gold = load_npu(Path(d), p, Y), golden_of(Path(d), p)
                        ok, det = compare(npu_out, gold)
                        bad = ";".join(f"{k}:{x}" for k, x in det.items() if x != "PASS")
                        n_ok = sum(1 for x in det.values() if x == "PASS")
                        em = error_metrics(npu_out, gold)
                        # 标准口径:mere < th 且 mare < 10*th;逐位一致是更强的结论,两者都给出
                        in_th = (em["mere"] < em["th"] or em["th"] == 0) and \
                                (em["mare"] < 10 * em["th"] or em["th"] == 0)
                        metric = (f"{n_ok}/8 输出逐位一致;误差在门限内" if ok and in_th
                                  else f"{n_ok}/8 逐位一致")
                        verdict = "PASS" if (ok and in_th) else f"FAIL({bad[:110]})"
            shape = (f"schedule_context=[1024];y=[{Y},{p['h']}];group_list=[{p['e']},2];"
                     f"ids=[{Y}]x4;token_info=[{p['a']}x{p['m']}x(2+{p['bs'] * p['k']})]")
            attrs = (f"expert_num={p['e']},max_out_shape=[{p['a']},{p['bs']},{p['k']},{p['h']}],"
                     f"token_dtype={p['token_dtype']},need_schedule={p['need_schedule']},layer_num=1,"
                     f"payload={'inf/nan 位模式' if p['fill'] else '逐字节伪随机'}"
                     + (f",mask={p['mask']}" if p.get("mask") else ""))
            em_ = em
            rows.append([tag, DT_NAME[p["token_dtype"]], shape, attrs,
                         100 if p["need_schedule"] == 0 else 101,
                         f"{em['max_abs_err']:.3g}" if em_ else "-",
                         f"{em['mere']:.3g}" if em_ else "-",
                         f"{em['mare']:.3g}" if em_ else "-",
                         f"{em['th']:.3g}" if em_ else "-",
                         metric, verdict])
            wr.writerow(rows[-1])
            fh.flush()
            npass += int(verdict == "PASS")
            print(f"  {verdict[:11]:11s} {tag}", flush=True)
    print(f"\n合计 {len(rows)} 例:PASS {npass} / 非PASS {len(rows) - npass}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
