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
        # VectorCore (AI_VECTOR_CORE) op: read the aiv_* (vector) columns -- not aic_* (cube,
        # all zero). Take both the *_ratio (fraction of kernel time) and *_time(us) per pipe.
        mte2r = find_col(fields, "aiv", "mte2", "ratio")  # GM->UB load
        mte3r = find_col(fields, "aiv", "mte3", "ratio")  # UB->GM store
        vecr = find_col(fields, "aiv", "vec", "ratio")    # compute
        mte2t = find_col(fields, "aiv", "mte2", "time")
        mte3t = find_col(fields, "aiv", "mte3", "time")
        vect = find_col(fields, "aiv", "vec", "time")
        rows = list(reader)
    if os.environ.get("FHT_PIPE_DEBUG") or not (mte2r and mte3r and vecr):
        sys.stderr.write(f"[cols] csv={csvs[0]}\n[cols] all={fields}\n"
                         f"[cols] name={name_col} mte2={mte2r} mte3={mte3r} vec={vecr}\n")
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
        a = agg.setdefault(op, [0.0] * 6 + [0])  # m2t, m2r, m3t, m3r, vt, vr, count
        a[0] += g(mte2t); a[1] += g(mte2r); a[2] += g(mte3t); a[3] += g(mte3r)
        a[4] += g(vect); a[5] += g(vecr); a[6] += 1

    b, nn = int(batch), int(n)
    for op in ("fast_hadamard", "fast_hadamard_quant", "fast_hadamard_dynamic"):
        if op not in agg:
            continue
        s2t, s2r, s3t, s3r, svt, svr, c = agg[op]
        m2t, m3t, vt = s2t / c, s3t / c, svt / c
        # Achieved per-pipe HBM bandwidth = bytes / pipe-active-time (GB/s). Cold loads now,
        # so this is real HBM (not L2). load = fp16 x; store = fp16 y or packed int4.
        load_bytes = b * nn * 2
        store_bytes = b * nn * 2 if op == "fast_hadamard" else b * nn // 2
        load_gbs = load_bytes / (m2t * 1e3) if m2t > 0 else 0.0
        store_gbs = store_bytes / (m3t * 1e3) if m3t > 0 else 0.0
        print(f"{batch:>6} {n:>6} {op:>22} {m2t:>7.2f} {s2r/c*100:>6.1f} {load_gbs:>9.1f} "
              f"{m3t:>7.2f} {s3r/c*100:>6.1f} {store_gbs:>9.1f} {vt:>7.2f} {svr/c*100:>6.1f}")


if __name__ == "__main__":
    main()
