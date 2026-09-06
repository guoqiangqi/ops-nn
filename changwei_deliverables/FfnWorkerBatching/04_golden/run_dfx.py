#!/usr/bin/env python3
"""FfnWorkerBatching 的 DFX / 边界 / 确定性专项验证。

补 run_scenarios.py（正常功能矩阵）覆盖不到的四类，对应 02_design.md §6.x 的 DFX 声明:
  ① mask 边界(全 mask / 半 mask)—— 声明「无有效 token → actual_token_num=0、group_list 全 [0,0]」
  ② 异常输入拒收               —— 声明「非法参数 tiling 拒收、不崩」
  ③ 确定性                    —— 声明 determinism.bitwise_reproducible=true
  ④ RECV 块未就绪(flag=0)      —— 设计行为:scan 轮询等待,**不返回**才是对的
外加三个上界:A=1024(MAX_SESSION_NUM)、E=8192(EXPERT_IDX_MAX)、E=5120(kernel MAX_EXPERT_NUM)。

⚠️ mask 的表达方式:**expert_id 置大值**(>=1000000),不是 token_info 的 flag=0。
   flag 只被 RECV 的 KernelScanTokenInfo 读,而且它 `while(true)` 轮询到 A 个块全部
   flag==1 才继续(ffn_wb_scan_token_info.h);NORM 路径的 expert_id 直接取自
   ffn.expert_ids_buf,根本不看 flag。早先按 flag=0 构造"全 mask"是**用例设计错**:
   NORM 假 FAIL(内核照跑 72 个 token,golden 判 0)、RECV 直接挂死(内核按设计等数据)。

判据:①③ 与 golden 二进制一致;② 期望驱动**非 0 退出且进程不崩**(返回错误码即合格,
段错误/超时不合格);④ 期望**超时不返回**(轮询等待)。
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "golden"))
from ffn_worker_batching_golden import golden, compare  # noqa: E402

DT_NAME = {0: "float16", 1: "bfloat16", 2: "int8"}
Y_TORCH = {0: torch.float16, 1: torch.bfloat16, 2: torch.int8}


def run(binary, env, params, dump=None, extra=(), timeout=900):
    cmd = [binary]
    for k, v in params.items():
        cmd += [f"--{k}", str(v)]
    if dump:
        cmd += ["--dump", str(dump)]
    cmd += list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


def load_out(d: Path, p, Y):
    rd = lambda n, dt: torch.frombuffer(bytearray((d / f"{n}.bin").read_bytes()), dtype=dt)
    return {
        "y": rd("y", Y_TORCH[p["token_dtype"]]).reshape(Y, p["h"]),
        "group_list": rd("group_list", torch.int64).reshape(p["e"], 2),
        "session_ids": rd("session_ids", torch.int32),
        "micro_batch_ids": rd("micro_batch_ids", torch.int32),
        "token_ids": rd("token_ids", torch.int32),
        "expert_offsets": rd("expert_offsets", torch.int32),
        "dynamic_scale": rd("dynamic_scale", torch.float32),
        "actual_token_num": rd("actual_token_num", torch.int64),
    }


def golden_of(d: Path, p, Y):
    rd = lambda n, dt: torch.frombuffer(bytearray((d / f"{n}.bin").read_bytes()), dtype=dt)
    ti = rd("in_token_info", torch.int32).clone()
    # token_data_buf 是 [A, M, BS, K, HS](见驱动内注释),不是 [Y, ...]
    tdata = rd("in_token_data", torch.int8).clone().reshape(
        p["a"] * p["m"] * p["bs"] * p["k"], -1)
    mbids = rd("in_micro_batch_ids", torch.int32).clone()
    if p["need_schedule"] == 0:
        eid = rd("in_expert_ids", torch.int32)
        per_blk = 2 + p["bs"] * p["k"]
        for s in range(p["a"]):
            for m in range(p["m"]):
                b = (s * p["m"] + m) * per_blk
                ti[b + 2:b + 2 + p["bs"] * p["k"]] = eid[s * p["bs"] * p["k"]:(s + 1) * p["bs"] * p["k"]]
    return golden(ti, tdata, session_num=p["a"], micro_batch_num=p["m"], micro_batch_size=p["bs"],
                  selected_expert_num=p["k"], expert_num=p["e"], hidden_size=p["h"],
                  token_dtype=p["token_dtype"], need_schedule=p["need_schedule"], micro_batch_ids=mbids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", default="dfx_result.csv")
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    a = ap.parse_args()
    v = f"{a.cann}/opp/vendors/{a.vendor}"
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([
        f"{a.cann}/lib64", f"{v}/op_api/lib",
        "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"])}

    base = dict(a=1, m=1, bs=8, k=9, h=4096, e=8, token_dtype=0, need_schedule=0)
    rows = []

    # ---- ① mask 边界 + 上界:与 golden 逐输出比对 ----
    # mask 一律用 --mask(expert_id 置大值),不用 flag——理由见文件头。
    functional = [
        ("全 mask(expert_id 大值,NORM)", {**base, "mask": -1}),
        ("全 mask(expert_id 大值,RECV)", {**base, "need_schedule": 1, "mask": -1}),
        ("半 mask(前 36/72 无效,NORM)", {**base, "mask": 36}),
        ("半 mask(前 36/72 无效,RECV)", {**base, "need_schedule": 1, "mask": 36}),
        ("A=1024 上界(MAX_SESSION_NUM)", {**base, "a": 1024, "bs": 1, "k": 1}),
        ("E=8192 上界(EXPERT_IDX_MAX)", {**base, "e": 8192}),
        ("E=5120(kernel MAX_EXPERT_NUM)", {**base, "e": 5120}),
    ]
    for tag, p in functional:
        with tempfile.TemporaryDirectory() as d:
            Y = p["a"] * p["bs"] * p["k"]
            try:
                r = run(a.bin, env, p, dump=d, timeout=600)
            except subprocess.TimeoutExpired:
                rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y},H={p['h']},E={p['e']}",
                             str(p), 100 if p["need_schedule"] == 0 else 101,
                             "600s 未返回", "FAIL(超时未返回)"])
                print(f"  {rows[-1][6][:12]:12s} {tag}")
                continue
            if r.returncode != 0:
                rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y},H={p['h']},E={p['e']}",
                             str(p), 100 if p["need_schedule"] == 0 else 101,
                             f"驱动退出码 {r.returncode}", "FAIL(未正常执行)"])
            else:
                try:
                    ok, det = compare(load_out(Path(d), p, Y), golden_of(Path(d), p, Y))
                    bad = ";".join(f"{k}:{val}" for k, val in det.items() if val != "PASS")
                    npass = sum(1 for val in det.values() if val == "PASS")
                    rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y},H={p['h']},E={p['e']}",
                                 str(p), 100 if p["need_schedule"] == 0 else 101,
                                 f"{npass}/8 输出二进制一致", "PASS" if ok else f"FAIL({bad[:110]})"])
                except Exception as e:  # noqa: BLE001
                    rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y}", str(p),
                                 100, "对拍异常", f"ERR:{str(e)[:100]}"])
        print(f"  {rows[-1][6][:12]:12s} {tag}")

    # ---- ② 异常输入:期望被拒收(非 0 退出)且不崩 ----
    invalid = [
        ("非法 token_dtype=3(合法 0~2)", {**base, "token_dtype": 3}),
        ("非法 need_schedule=2(合法 0~1)", {**base, "need_schedule": 2}),
        ("K=65 超上界(MAX_K_NUM=64)", {**base, "k": 65}),
        ("A=1025 超上界(MAX_SESSION_NUM=1024)", {**base, "a": 1025, "bs": 1, "k": 1}),
        ("E=8193 超上界(EXPERT_IDX_MAX=8192)", {**base, "e": 8193}),
        ("expert_num=0", {**base, "e": 0}),
    ]
    for tag, p in invalid:
        try:
            r = run(a.bin, env, p)
            crashed = r.returncode < 0 or r.returncode == 139     # 信号终止/段错误
            rejected = r.returncode != 0 and not crashed
            verdict = ("PASS(正确拒收)" if rejected else
                       "FAIL(进程崩溃)" if crashed else "FAIL(未拒收,竟然跑通)")
            # 进程退出码是错误码截断后的低 8 位(561002 & 0xFF = 106),没有判据价值;
            # 判据取驱动打印的 aclnn 原始错误码。
            m = re.search(r"ERROR: (-?\d+)", (r.stdout or "") + (r.stderr or ""))
            metric = (f"aclnn 返 {m.group(1)}(进程退出码 {r.returncode})" if m
                      else f"退出码 {r.returncode}")
        except subprocess.TimeoutExpired:
            verdict, metric = "FAIL(超时未返回)", "timeout"
        rows.append([tag, "—", "—", str(p), "—", metric, verdict])
        print(f"  {rows[-1][6][:12]:12s} {tag}")

    # ---- ④ RECV 块未就绪(flag=0):设计行为是轮询等待,"不返回"才对 ----
    tag = "RECV 块未就绪(flag=0)轮询等待"
    p = {**base, "need_schedule": 1, "flag": 0}
    try:
        r = run(a.bin, env, p, timeout=60)
        verdict = f"FAIL(未等待,退出码 {r.returncode})"
        metric = f"60s 内返回,退出码 {r.returncode}"
    except subprocess.TimeoutExpired:
        verdict = "PASS(按设计轮询等待)"
        metric = "60s 未返回(KernelScanTokenInfo while(true) 等 A 块全就绪)"
    rows.append([tag, "—", "—", str(p), 101, metric, verdict])
    print(f"  {rows[-1][6][:12]:12s} {tag}")

    # ---- ③ 确定性:同参数跑两次,输出必须逐位相同 ----
    for tag, p in [("确定性:同输入两次(NORM)", {**base, "a": 4}),
                   ("确定性:同输入两次(RECV)", {**base, "a": 4, "need_schedule": 1})]:
        Y = p["a"] * p["bs"] * p["k"]
        outs = []
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                r = run(a.bin, env, p, dump=d)
                outs.append(None if r.returncode else load_out(Path(d), p, Y))
            if any(o is None for o in outs):
                rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y}", str(p), 100,
                             "驱动未正常执行", "FAIL"])
            else:
                ok, det = compare(outs[0], outs[1])
                rows.append([tag, DT_NAME[p["token_dtype"]], f"Y={Y}", str(p),
                             100 if p["need_schedule"] == 0 else 101,
                             f"{sum(1 for v in det.values() if v == 'PASS')}/8 输出两次逐位相同",
                             "PASS" if ok else "FAIL(两次结果不同)"])
        print(f"  {rows[-1][6][:12]:12s} {tag}")

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["testcase", "dtype", "shape", "attributes", "tilingKey", "判定指标", "结论"])
        w.writerows(rows)
    npass = sum(1 for r in rows if r[6].startswith("PASS"))
    print(f"\n合计 {len(rows)} 例:PASS {npass} / 非PASS {len(rows) - npass}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
