#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Bound-utilization statistics per M-1 protocol.

Reads op_summary CSVs under PROF_<case>/ dirs and reports, per case:
  - first call (cold) separately
  - hot median of dur / vec_r / mte2_r / scal_r / S / U
  - hot best (max-U row and min-dur row, each with its counterparts)
  - four-tuple (U_vec, U_mte2, dur, S) at hot median
U = max(vec_r, mte2_r); S = aiv_time - max(aiv_mte2_time, aiv_vec_time + aiv_scalar_time).
"""

import argparse
import csv
import glob
import json
import statistics as st
import sys


def fnum(v):
    try:
        return float((v or "").strip())
    except ValueError:
        return None


def row_stats(r):
    t = fnum(r.get("aiv_time(us)"))
    if t is None or t <= 0:
        return None
    vec = fnum(r.get("aiv_vec_time(us)")) or 0.0
    scal = fnum(r.get("aiv_scalar_time(us)")) or 0.0
    mte2 = fnum(r.get("aiv_mte2_time(us)")) or 0.0
    dur = fnum(r.get("Task Duration(us)"))
    vec_r, mte2_r, scal_r = vec / t, mte2 / t, scal / t
    return {
        "dur": dur,
        "aiv_time": t,
        "vec_r": round(vec_r, 4),
        "mte2_r": round(mte2_r, 4),
        "scal_r": round(scal_r, 4),
        "U": round(max(vec_r, mte2_r), 4),
        "S": round(t - max(mte2, vec + scal), 3),
    }


def main(root):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", nargs="?", default="/data/l00607934/gqmv2_results/bound_20261029"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="number of warmup calls to discard (from L2-controlled benchmark); "
        "default 0 for legacy data; use 10 for L2-controlled runs",
    )
    args = parser.parse_args()

    out = {}
    for d in sorted(glob.glob(args.root + "/PROF_*")):
        case = d.split("PROF_")[-1]
        rows = []
        for name in ("op_summary.csv", "kernel_rows.csv"):
            try:
                rows = [
                    r
                    for r in csv.DictReader(open(d + "/" + name))
                    if "QuantMaxV2" in (r.get("Op Name") or "")
                    or "GroupedQuantMax" in (r.get("Op Name") or "")
                ]
                if rows:
                    break
            except OSError:
                continue
        if not rows:
            out[case] = {"error": "no kernel rows"}
            continue
        stats = [s for s in (row_stats(r) for r in rows) if s]
        # Discard warmup calls (frequency ramp + L2-flush cycle stabilization),
        # then the first measured call as cold-start insurance.
        skip = args.warmup + 1 if args.warmup > 0 else 1
        first = stats[0]
        hot = stats[skip:] if len(stats) > skip else stats[1:]
        med = {
            k: round(st.median(s[k] for s in hot), 3)
            for k in ("dur", "vec_r", "mte2_r", "scal_r", "U", "S")
        }
        # Q1/Q3 for knife-edge stability check (mid >= 85 AND Q1 >= 84 rule)
        sorted_u = sorted(s["U"] for s in hot)
        n = len(sorted_u)
        q1 = sorted_u[n // 4] if n >= 4 else sorted_u[0]
        q3 = sorted_u[(3 * n) // 4] if n >= 4 else sorted_u[-1]
        best_u = max(hot, key=lambda s: s["U"])
        min_dur = min(hot, key=lambda s: s["dur"])
        out[case] = {
            "calls": len(stats),
            "hot_calls": len(hot),
            "warmup_discarded": args.warmup,
            "first": first,
            "hot_median": med,
            "hot_U_q1": round(q1, 4),
            "hot_U_q3": round(q3, 4),
            "hot_best_U": best_u,
            "hot_min_dur": min_dur,
            "four_tuple_median": {
                "U_vec": med["vec_r"],
                "U_mte2": med["mte2_r"],
                "dur": med["dur"],
                "S": med["S"],
            },
        }
    dst = args.root.rstrip("/") + "/bound_stats.json"
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
    print(
        f"{'case':30s} {'dur_med':>8s} {'U_med':>7s} {'U_Q1':>7s} {'U_best':>7s} {'S_med':>7s} {'vec':>6s} {'mte2':>6s} {'scal':>6s} {'first_dur':>9s}"
    )
    for c, v in out.items():
        if "error" in v:
            print(f"{c:30s} ERROR {v['error']}")
            continue
        m, b = v["hot_median"], v["hot_best_U"]
        print(
            f"{c:30s} {m['dur']:8.2f} {m['U'] * 100:6.1f}% {v['hot_U_q1'] * 100:6.1f}% {b['U'] * 100:6.1f}% {m['S']:7.2f} "
            f"{m['vec_r'] * 100:5.1f}% {m['mte2_r'] * 100:5.1f}% {m['scal_r'] * 100:5.1f}% {v['first']['dur']:9.2f}"
        )
    print("written:", dst)


if __name__ == "__main__":
    main(
        sys.argv[1]
        if len(sys.argv) > 1
        else "/data/l00607934/gqmv2_results/bound_20261029"
    )
