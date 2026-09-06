#!/usr/bin/env python3
"""GE 图(geir)通路的批量用例:逐例下发 + 与 golden 二进制对拍。

为什么单独一个脚本:GE 图每例要重新构图 + AddGraph + RunGraph(~25s/例),
和 aclnn 腿(run_scenarios.py,毫秒级)不是一个量级,批量跑法也不同(参数走环境变量,
输出落 cwd 的 .bin)。用例规模按 changwei §5.1「每条通路 ≥50 case」。

判据与 aclnn 腿一致:8 个输出全部与 golden 二进制一致(torch.equal,无容差)。
DFX 负向用例:RunGraph 返非 0 且进程不崩即 PASS(拒收原因查 plog)。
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

DT_NAME = {0: "float16", 1: "bfloat16", 2: "int8"}
Y_TORCH = {0: torch.float16, 1: torch.bfloat16, 2: torch.int8}
# ADD_OUTPUT 的顺序(见 harness 构图段):0=y 1=group_list 2=session_ids 3=micro_batch_ids
# 4=token_ids 5=expert_offsets 6=dynamic_scale 7=actual_token_num
OUT_ORDER = ["y", "group_list", "session_ids", "micro_batch_ids", "token_ids",
             "expert_offsets", "dynamic_scale", "actual_token_num"]


def cases():
    """通路档用例:**每例一个形态**。从同一个 base 只改一维会让上百条用例其实只有十来种
    形态(且 H 全是 32B 对齐值,非对齐行宽一条都测不到),覆盖是假的。这里按锚点(各维端点
    与非对齐)+ 固定种子联合采样铺开;GE 构图昂贵,故用显存护栏把规模压在中小档。"""
    import random
    anchors = [
        (1, 1, 1, 1, 1, 1), (1, 1, 8, 9, 4096, 8), (2, 2, 3, 11, 255, 61),
        (3, 1, 5, 7, 33, 13), (4, 1, 7, 5, 1023, 127), (5, 4, 2, 9, 129, 31),
        (7, 1, 3, 11, 1, 1025), (11, 1, 5, 9, 2049, 7), (13, 2, 3, 7, 4097, 65),
        (17, 1, 3, 11, 1000, 1023), (16, 1, 8, 9, 512, 2049), (32, 1, 16, 4, 256, 8192),
        (64, 4, 5, 9, 128, 4096), (2, 1, 3, 63, 64, 189), (64, 1, 16, 8, 512, 1),
    ]
    rng = random.Random(20260812)
    pool, seen = list(anchors), set(anchors)
    while len(pool) < 72:
        a = rng.choice([1, 2, 3, 5, 8, 13, 16, 32, 64])
        m = rng.choice([1, 1, 2, 4])
        bs = rng.choice([1, 2, 3, 5, 8, 11, 16])
        k = rng.choice([1, 2, 3, 7, 9, 11, 16, 31, 63, 64])
        h = rng.choice([1, 33, 127, 129, 255, 512, 1000, 1023, 2049, 4096, 4097, 8192])
        e = rng.choice([1, 2, 7, 61, 127, 331, 1023, 1025, 2049, 4096, 8192])
        if a * m * bs * k * max(h + 32, h * 2) > (256 << 20):      # GE 构图昂贵,压在 256MB
            continue
        t = (a, m, bs, k, h, e)
        if t in seen:
            continue
        seen.add(t)
        pool.append(t)
    out = []
    for i, (a, m, bs, k, h, e) in enumerate(pool):
        out.append((f"通路{i:03d}_td{i % 3}_ns{i % 2}",
                    dict(a=a, m=m, bs=bs, k=k, h=h, e=e, td=i % 3, ns=i % 2, mask=0)))
    # DFX:mask 边界(expert_id 大值),全 mask 与半 mask 各两条路径
    for name, ov in [("dfx_全mask", {"mask": -1}), ("dfx_半mask", {"mask": 36})]:
        for ns in (0, 1):
            out.append((f"{name}_ns{ns}", dict(a=16, m=1, bs=8, k=9, h=512, e=8,
                                               td=0, ns=ns, **ov)))
    return out


INVALID = [
    ("dfx_非法token_dtype=3", {"a": 16, "m": 1, "bs": 8, "k": 9, "h": 4096, "e": 8, "td": 3, "ns": 1,
                               "mask": 0}),
    ("dfx_expert_num=8193超上界", {"a": 16, "m": 1, "bs": 8, "k": 9, "h": 4096, "e": 8193, "td": 2,
                                   "ns": 1, "mask": 0}),
]


def env_of(p, base_env):
    e = dict(base_env)
    e.update({f"FFN_{k.upper()}": str(v) for k, v in p.items()})
    return e


def load_out(d: Path, p):
    Y = p["a"] * p["bs"] * p["k"]
    rd = lambda i, dt: torch.frombuffer(  # noqa: E731
        bytearray((d / f"tc_ge_irrun_test_0008_npu_output_{i}.bin").read_bytes()), dtype=dt)
    return {
        "y": rd(0, Y_TORCH[p["td"]]).reshape(Y, p["h"]),
        "group_list": rd(1, torch.int64).reshape(p["e"], 2),
        "session_ids": rd(2, torch.int32),
        "micro_batch_ids": rd(3, torch.int32),
        "token_ids": rd(4, torch.int32),
        "expert_offsets": rd(5, torch.int32),
        "dynamic_scale": rd(6, torch.float32),
        "actual_token_num": rd(7, torch.int64),
    }


def golden_of(d: Path, p):
    Y = p["a"] * p["bs"] * p["k"]
    rd = lambda n, dt: torch.frombuffer(bytearray((d / n).read_bytes()), dtype=dt)  # noqa: E731
    ti = rd("in_token_info.bin", torch.int32).clone()
    # token_data_buf 是 [A, M, BS, K, HS](见驱动内注释),不是 [Y, ...]
    tdata = rd("in_token_data.bin", torch.int8).clone().reshape(
        p["a"] * p["m"] * p["bs"] * p["k"], -1)
    mbids = rd("in_micro_batch_ids.bin", torch.int32).clone()
    if p["ns"] == 0:   # NORM:expert_id 取自 expert_ids_buf,不是 token_info
        eid = rd("in_expert_ids.bin", torch.int32)
        per_blk = 2 + p["bs"] * p["k"]
        for s in range(p["a"]):
            for m in range(p["m"]):
                b = (s * p["m"] + m) * per_blk
                ti[b + 2:b + 2 + p["bs"] * p["k"]] = eid[s * p["bs"] * p["k"]:(s + 1) * p["bs"] * p["k"]]
    return golden(ti, tdata, session_num=p["a"], micro_batch_num=p["m"], micro_batch_size=p["bs"],
                  selected_expert_num=p["k"], expert_num=p["e"], hidden_size=p["h"],
                  token_dtype=p["td"], need_schedule=p["ns"], micro_batch_ids=mbids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", default="geir_result.csv")
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--only", default="", help="只跑指定用例(逗号分隔),用于失败复跑")
    ap.add_argument("--python-lib", dest="python_lib", default="/opt/buildtools/python-3.12.9/lib",
                    help="TBE 内嵌解释器配套的 libpython 所在目录,置于 LD_LIBRARY_PATH 首位")
    a = ap.parse_args()
    v = f"{a.cann}/opp/vendors/{a.vendor}"
    # GE 建图时 FE 会起内嵌的 TBE 解释器做 Pre-compile,必须让 ld.so 先挑到与之配套的
    # libpython;否则解析到别处的版本,表现为 _ctypes 缺符号(_PyErr_SetLocaleString)或
    # "failed to parse CPython sys.version",最终只报一句无信息量的 Run graph failed。
    base_env = {**os.environ, "LD_LIBRARY_PATH": ":".join([
        a.python_lib, f"{a.cann}/lib64", f"{v}/op_api/lib",
        "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"])}

    binary = str(Path(a.bin).resolve())
    rows = []
    _only = {x for x in a.only.split(",") if x}
    for tag, p in cases() + INVALID:
        if _only and tag not in _only:
            continue
        negative = (tag, p) in INVALID or p["td"] > 2 or p["e"] > 8192
        with tempfile.TemporaryDirectory() as d:
            try:
                r = subprocess.run([binary, "0"], cwd=d, env=env_of(p, base_env),
                                   capture_output=True, text=True, timeout=a.timeout)
                rc, crashed = r.returncode, r.returncode < 0 or r.returncode == 139
            except subprocess.TimeoutExpired:
                rc, crashed = None, False
            shape = f"schedule_context=[1024];y=[{p['a'] * p['bs'] * p['k']},{p['h']}]"
            attrs = (f"expert_num={p['e']},max_out_shape=[{p['a']},{p['bs']},{p['k']},{p['h']}],"
                     f"token_dtype={p['td']},need_schedule={p['ns']},layer_num=1"
                     + (f",mask={p['mask']}" if p["mask"] else ""))
            if negative:
                verdict = ("FAIL(超时未返回)" if rc is None else
                           "FAIL(进程崩溃)" if crashed else
                           "PASS(正确拒收)" if rc != 0 else "FAIL(未拒收,竟然跑通)")
                metric = f"RunGraph 退出码 {rc}"
            elif rc != 0:
                verdict, metric = "FAIL(未正常执行)", f"RunGraph 退出码 {rc}"
            else:
                try:
                    ok, det = compare(load_out(Path(d), p), golden_of(Path(d), p))
                    bad = ";".join(f"{k}:{val}" for k, val in det.items() if val != "PASS")
                    verdict = "PASS" if ok else f"FAIL({bad[:110]})"
                    metric = f"{sum(1 for x in det.values() if x == 'PASS')}/8 输出二进制一致"
                except Exception as e:  # noqa: BLE001
                    verdict, metric = f"ERR:{str(e)[:90]}", "对拍异常"
            rows.append([tag, DT_NAME.get(p["td"], "—"), shape, attrs,
                         100 if p["ns"] == 0 else 101, metric, verdict])
        print(f"  {verdict[:12]:12s} {tag}", flush=True)

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["testcase", "dtype", "shape", "attributes", "tilingKey", "判定指标", "结论"])
        w.writerows(rows)
    npass = sum(1 for r in rows if r[6].startswith("PASS"))
    print(f"\n合计 {len(rows)} 例:PASS {npass} / 非PASS {len(rows) - npass}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
