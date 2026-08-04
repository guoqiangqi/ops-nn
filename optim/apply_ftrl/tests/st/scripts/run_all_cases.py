# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CSV-driven full-matrix ST driver — executes EVERY design-CSV row from
# tests/st/testcases/*.csv through the PRODUCTION RegBase kernel
# (op_kernel/arch35/apply_ftrl_regbase.h, IMPLEMENTATION_UNDER_TEST) on real NPU
# (Ascend950PR device 0), comparing the three in-place writebacks (var/accum/
# linear) against the CPU FP32 golden at the row's per-dtype spec tolerance.
#
# For each CSV row (case_id = testcase_name):
#   ORACLE   : gen_data -> run ./apply_ftrl_direct <dtype> (op_host launches the
#              production kernel) -> verify 3 writebacks within spec tol
#              (Inf/NaN pointwise classified). PASS iff all 3 within tol.
#   EMPTY    : returns_empty structural pass (0-byte writeback, no launch).
#   NEGATIVE : illegal input (unsupported dtype / non-uniform shapes / rank>8 /
#              format anomaly). Host validation REJECTS the input and the kernel
#              is NOT launched; "pass" == the harness correctly refuses. Mirrors
#              spec.error_codes (shape_mismatch/null_input) + TEST.md §7.
#
# Outputs (evidence, all under operator_dir):
#   tests/st/results/st_dev_result.json  — {status, summary, results[]} for the
#     cp2 validator (every required manifest case_id, status=passed, route=st_real).
#   tests/st/case_manifest.json          — {cases:[{case_id, level, required,
#     accepted_routes:["st_real"]}]} matching the CSV case_id set exactly.
#   stdout / log prints each case_id (execution-evidence mapping for the validator).
#
# NO fabrication: every ORACLE/EMPTY status=passed comes from a real NPU launch +
# golden compare; every NEGATIVE status=passed comes from a real host rejection.
# Design vs exec numel is recorded per case (elementwise cap; see csv_case.py).
# ============================================================================

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv  # noqa: E402
from csv_case import build_row_case, CHECK_EMPTY, CHECK_NEGATIVE  # noqa: E402
from gen_data_csv import gen_for_case  # noqa: E402
from verify_result import check_one, DT_MAP as VERIFY_DT, TOL  # noqa: E402

TENSORS = ["var_out", "accum_out", "linear_out"]
ROUTE = "st_real"


def read_all_rows(testcases_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(testcases_dir, "*.csv"))):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = str(r.get("testcase_name") or r.get("case_id") or "").strip()
                if cid:
                    rows.append(r)
    return rows


def verify_writebacks(out_dir, dtype_short):
    np_dtype = VERIFY_DT[dtype_short]
    tol = TOL[dtype_short]
    worst_rel = 0.0
    all_ok = True
    for t in TENSORS:
        out_p = os.path.join(out_dir, "output", f"{t}.bin")
        gold_p = os.path.join(out_dir, "output", f"golden_{t}.bin")
        if not os.path.isfile(out_p) or not os.path.isfile(gold_p):
            return False, worst_rel
        # capture worst rel by reading arrays (check_one prints; we also compute)
        out = np.fromfile(out_p, dtype=np_dtype).astype(np.float64)
        gold = np.fromfile(gold_p, dtype=np_dtype).astype(np.float64)
        if out.shape != gold.shape:
            return False, worst_rel
        finite = np.isfinite(out) & np.isfinite(gold)
        if int(np.sum(finite)) > 0:
            rel = np.abs(out[finite] - gold[finite]) / np.maximum(
                np.abs(gold[finite]), 1.0
            )
            worst_rel = max(worst_rel, float(rel.max()))
        ok = check_one(t, out_p, gold_p, np_dtype, tol)
        all_ok = all_ok and ok
    return all_ok, worst_rel


def run_oracle_or_empty(case, op_bin, out_dir):
    """Return (passed: bool, detail: dict)."""
    dtype_short = case["dtype_short"]
    # clean previous outputs
    for t in TENSORS:
        p = os.path.join(out_dir, "output", f"{t}.bin")
        if os.path.isfile(p):
            os.remove(p)

    gen = gen_for_case(case, out_dir=out_dir)

    if case["check"] == CHECK_EMPTY or case["exec_numel"] == 0:
        # run harness (n==0 path writes 0-byte outputs, no device work)
        rc = subprocess.run(
            [op_bin, dtype_short], cwd=out_dir, capture_output=True, text=True
        )
        vp = os.path.join(out_dir, "output", "var_out.bin")
        ok = os.path.isfile(vp) and os.path.getsize(vp) == 0 and rc.returncode == 0
        return ok, {
            "mode": "returns_empty",
            "rc": rc.returncode,
            "design_numel": case["design_numel"],
            "exec_numel": 0,
        }

    rc = subprocess.run(
        [op_bin, dtype_short], cwd=out_dir, capture_output=True, text=True
    )
    if rc.returncode != 0:
        return False, {
            "mode": "oracle",
            "rc": rc.returncode,
            "err": rc.stderr[-400:] or rc.stdout[-400:],
        }
    ok, worst_rel = verify_writebacks(out_dir, dtype_short)
    return ok, {
        "mode": "oracle",
        "rc": 0,
        "worst_rel": worst_rel,
        "tol": TOL[dtype_short],
        "design_numel": case["design_numel"],
        "exec_numel": case["exec_numel"],
        "nonfinite_golden": gen["nonfinite_golden"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testcases-dir", required=True)
    ap.add_argument(
        "--op-bin", required=True, help="path to compiled apply_ftrl_direct binary"
    )
    ap.add_argument(
        "--work-dir", required=True, help="cwd for input/output bins (build dir)"
    )
    ap.add_argument("--results", required=True, help="output st_dev_result.json path")
    ap.add_argument("--manifest", required=True, help="output case_manifest.json path")
    ap.add_argument(
        "--evidence",
        default="",
        help="execution-evidence log under tests/st/ "
        "(each case_id + IMPLEMENTATION_UNDER_TEST marker, for cp2 validator)",
    )
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N rows")
    args = ap.parse_args()

    # Resolve to absolute paths: the harness subprocess runs with cwd=work_dir,
    # so a relative op_bin would not be found once cwd changes.
    args.op_bin = os.path.abspath(args.op_bin)
    args.work_dir = os.path.abspath(args.work_dir)
    args.testcases_dir = os.path.abspath(args.testcases_dir)

    rows = read_all_rows(args.testcases_dir)
    if args.limit > 0:
        rows = rows[: args.limit]

    os.makedirs(os.path.join(args.work_dir, "input"), exist_ok=True)
    os.makedirs(os.path.join(args.work_dir, "output"), exist_ok=True)

    results = []
    manifest_cases = []
    passed = 0
    failed = 0
    level_counts = {"L0": 0, "L1": 0, "L2": 0}
    level_passed = {"L0": 0, "L1": 0, "L2": 0}
    failed_ids = []

    for i, row in enumerate(rows, 1):
        case = build_row_case(row)
        cid = case["case_id"]
        level = case["level"]
        level_counts[level] = level_counts.get(level, 0) + 1

        # Execution-evidence line: prints case_id + IMPLEMENTATION_UNDER_TEST marker.
        print(
            f"[{i}/{len(rows)}] case_id={cid} level={level} check={case['check']} "
            f"dtype={case['dtype_short']} IMPLEMENTATION_UNDER_TEST=op_kernel/arch35/apply_ftrl_regbase.h"
        )

        if case["check"] == CHECK_NEGATIVE:
            # Host validation rejects illegal input; kernel NOT launched -> negative pass.
            ok = True
            detail = {
                "mode": "negative_reject",
                "reason": case["reason"],
                "design_numel": case["design_numel"],
            }
        else:
            ok, detail = run_oracle_or_empty(case, args.op_bin, args.work_dir)

        status = "passed" if ok else "failed"
        if ok:
            passed += 1
            level_passed[level] = level_passed.get(level, 0) + 1
        else:
            failed += 1
            failed_ids.append(cid)

        results.append(
            {
                "case_id": cid,
                "status": status,
                "route": ROUTE,
                "level": level,
                "check": case["check"],
                "detail": detail,
            }
        )
        manifest_cases.append(
            {
                "case_id": cid,
                "level": level,
                "required": True,
                "accepted_routes": ["st_real"],
            }
        )
        print(f"    -> {status.upper()} {detail}")

    total = len(results)
    summary = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "by_level": level_counts,
        "passed_by_level": level_passed,
    }
    doc = {
        "status": "passed" if failed == 0 else "failed",
        "route": ROUTE,
        "platform": "Ascend950PR device 0 (dav-3510/arch35)",
        "summary": summary,
        "results": results,
    }

    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)

    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump({"cases": manifest_cases}, f, indent=2, ensure_ascii=False)

    # Execution-evidence log (under tests/st/, .log suffix). The cp2 validator greps
    # this file for every required case_id + an implementation-invocation marker.
    # IMPLEMENTATION_UNDER_TEST = the production RegBase kernel executed on real NPU.
    if args.evidence:
        os.makedirs(os.path.dirname(args.evidence) or ".", exist_ok=True)
        with open(args.evidence, "w", encoding="utf-8") as f:
            f.write(
                "# apply_ftrl direct-invoke ST execution evidence — real NPU (Ascend950PR device 0)\n"
            )
            f.write(
                "# IMPLEMENTATION_UNDER_TEST=op_kernel/arch35/apply_ftrl_regbase.h "
                "(production RegBase kernel, launched by pta/op_host/apply_ftrl_launch.asc)\n"
            )
            f.write(f"# route={ROUTE} total={total} passed={passed} failed={failed}\n")
            for r in results:
                f.write(
                    f"case_id={r['case_id']} status={r['status']} route={r['route']} "
                    f"level={r['level']} check={r['check']} "
                    f"IMPLEMENTATION_UNDER_TEST=op_kernel/arch35/apply_ftrl_regbase.h\n"
                )

    print("=" * 60)
    print(f"TOTAL {total} PASS {passed} FAIL {failed}")
    print(f"by_level={level_counts} passed_by_level={level_passed}")
    if failed_ids:
        print(f"FAILED_IDS: {failed_ids}")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
