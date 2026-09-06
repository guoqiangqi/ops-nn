#!/usr/bin/env python3
"""按 gen_cases.py 产出的用例集跑批,与 golden 二进制对拍。

增量写盘:每例跑完立即 flush,中途中断不丢已跑结果。
失败用例保留 dump 目录,供离线复判(golden/驱动侧问题不必重跑内核)。
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "golden"))
from ffn_worker_batching_golden import compare, golden  # noqa: E402
from run_scenarios import DT_NAME, build_inputs_from_dump, load_npu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", default="result.csv")
    ap.add_argument("--keep-fail", default="")
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    a = ap.parse_args()
    v = f"{a.cann}/opp/vendors/{a.vendor}"
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([
        f"{a.cann}/lib64", f"{v}/op_api/lib",
        "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"])}
    cases = json.loads(Path(a.cases).read_text())
    if a.end:
        cases = cases[a.begin:a.end]
    elif a.begin:
        cases = cases[a.begin:]
    if a.keep_fail:
        Path(a.keep_fail).mkdir(parents=True, exist_ok=True)

    fh = open(a.out, "w", newline="", encoding="utf-8-sig")
    wr = csv.writer(fh)
    wr.writerow(["testcase", "dtype", "shape", "attributes", "tilingKey", "判定指标", "结论"])
    fh.flush()
    npass = 0
    for i, (tag, p) in enumerate(cases):
        Y = p["a"] * p["bs"] * p["k"]
        shape = (f"y=[{Y},{p['h']}];group_list=[{p['e']},2];ids=[{Y}]x4;"
                 f"token_info=[{p['a']}x{p['m']}x(2+{p['bs'] * p['k']})]")
        attrs = (f"A={p['a']},M={p['m']},BS={p['bs']},K={p['k']},H={p['h']},E={p['e']},"
                 f"token_dtype={p['token_dtype']},need_schedule={p['need_schedule']}"
                 + (f",mask={p['mask']}" if p.get("mask") else ""))
        d = tempfile.mkdtemp()
        try:
            cmd = [a.bin, "--dump", d]
            for k in ("a", "m", "bs", "k", "h", "e", "token_dtype", "need_schedule"):
                cmd += [f"--{k}", str(p[k])]
            if p.get("mask"):
                cmd += ["--mask", str(p["mask"])]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = None
            if rc is None:
                metric, verdict = "1800s 未返回", "FAIL(超时)"
            elif rc != 0:
                metric, verdict = f"驱动退出码 {rc}", "FAIL(未正常执行)"
            else:
                ti, td, mbids = build_inputs_from_dump(Path(d), p)
                g = golden(ti, td, session_num=p["a"], micro_batch_num=p["m"], micro_batch_size=p["bs"],
                           selected_expert_num=p["k"], expert_num=p["e"], hidden_size=p["h"],
                           token_dtype=p["token_dtype"], need_schedule=p["need_schedule"], micro_batch_ids=mbids)
                ok, det = compare(load_npu(Path(d), p, Y), g)
                bad = ";".join(f"{k}" for k, x in det.items() if x != "PASS")
                metric = f"{sum(1 for x in det.values() if x == 'PASS')}/8 输出二进制一致"
                verdict = "PASS" if ok else f"FAIL({bad[:100]})"
            if verdict != "PASS" and a.keep_fail:
                shutil.copytree(d, Path(a.keep_fail) / tag, dirs_exist_ok=True)
        except Exception as e:  # noqa: BLE001
            metric, verdict = "对拍异常", f"ERR:{str(e)[:90]}"
        finally:
            shutil.rmtree(d, ignore_errors=True)
        wr.writerow([tag, DT_NAME[p["token_dtype"]], shape, attrs,
                     100 if p["need_schedule"] == 0 else 101, metric, verdict])
        fh.flush()
        npass += int(verdict == "PASS")
        if verdict != "PASS" or (i + 1) % 25 == 0:
            print(f"  [{i + 1}/{len(cases)}] {verdict[:14]:14s} {tag}  Y={Y}", flush=True)
    print(f"\n合计 {len(cases)} 例:PASS {npass} / 非PASS {len(cases) - npass}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
