#!/usr/bin/python3
# coding=utf-8
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Parse an msprof op_summary CSV and report per-op pipe utilization.

For each FHT op it prints the MTE (load/store = memory movement) and VEC (compute)
pipe-active fractions, plus the kernel time. memory-bound + good overlap shows as
mte ~ high and total ~ the MTE-busy time (compute hidden under memory).

Usage: parse_pipe.py <prof_dir> <batch> <N>
"""
import csv
import glob
import os
import sys


def find_col(fields, *needles):
    for f in fields:
        lf = f.lower()
        if all(nd in lf for nd in needles):
            return f
    return None


def classify(op_name):
    s = op_name.lower()
    if "hadamard" not in s:
        return None
    if "dynamic" in s:
        return "fast_hadamard_dynamic"
    if "quant" in s:
        return "fast_hadamard_quant"
    return "fast_hadamard"


def main():
    prof_dir, batch, n = sys.argv[1], sys.argv[2], sys.argv[3]
    csvs = glob.glob(os.path.join(prof_dir, "**", "op_summary*.csv"), recursive=True)
    if not csvs:
        print(f"[WARN] no op_summary CSV under {prof_dir}")
        return
    rows = []
    with open(csvs[0], newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        name_col = find_col(fields, "op", "name") or find_col(fields, "name")
        time_col = (find_col(fields, "aicore", "time") or find_col(fields, "task", "duration") or
                    find_col(fields, "aiv", "time") or find_col(fields, "duration"))
        mte2_col = find_col(fields, "mte2")
        mte3_col = find_col(fields, "mte3")
        vec_col = find_col(fields, "vec", "ratio") or find_col(fields, "vector")
        rows = list(reader)
    # Self-diagnose column mapping (printed once to stderr).
    if os.environ.get("FHT_PIPE_DEBUG") or not (time_col and mte2_col):
        sys.stderr.write(f"[cols] csv={csvs[0]}\n[cols] all={fields}\n"
                         f"[cols] name={name_col} time={time_col} mte2={mte2_col} mte3={mte3_col} vec={vec_col}\n")
    if not name_col:
        print(f"[WARN] could not find op-name column in {csvs[0]}; columns={fields}")
        return

    # Aggregate per op (mean ratio, mean time) across the profiled launches.
    agg = {}
    for r in rows:
        op = classify(r.get(name_col, ""))
        if op is None:
            continue
        def g(c):
            try:
                return float(r.get(c, "") or 0.0)
            except ValueError:
                return 0.0
        a = agg.setdefault(op, [0.0, 0.0, 0.0, 0.0, 0])
        a[0] += g(time_col); a[1] += g(mte2_col); a[2] += g(mte3_col); a[3] += g(vec_col); a[4] += 1

    for op in ("fast_hadamard", "fast_hadamard_quant", "fast_hadamard_dynamic"):
        if op not in agg:
            continue
        t, m2, m3, v, c = agg[op]
        t, m2, m3, v = t / c, m2 / c, m3 / c, v / c
        mem = m2 + m3
        verdict = "mem-bound" if mem >= v else "compute-bound"
        print(f"{batch:>6} {n:>6} {op:>24} {t:>10.2f} {m2*100:>7.1f} {m3*100:>7.1f} {mem*100:>7.1f} {v*100:>7.1f}  {verdict}")


if __name__ == "__main__":
    main()
