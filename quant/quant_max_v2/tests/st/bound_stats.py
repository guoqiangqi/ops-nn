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
"""Bound-utilization statistics (B0 protocol).

Reads ``op_summary_*.csv`` under ``PROF_<case>[_new|_legacy]`` and reports per
case per protocol:

* ``best5``   -- mean of the 5 fastest measured calls by duration (new protocol)
* ``median``  -- median of all measured calls (legacy protocol, cross-batch)
* ``first``   -- the first target call (cold) separately
* ``q1``/``q3`` -- linearly interpolated quantiles of U (plus the legacy
  index-based value as ``q1_index`` for continuity)
* ``eff_freq_gHz`` -- ``aiv_total_cycles / 64 / aiv_time / 1000``: the
  effective per-core busy frequency implied by the row.  The CSV carries no
  frequency column, so ``r = eff_freq / --freq`` uses an *assumed* nominal
  frequency (default 1.8 GHz) and is reported as such.  NOTE: ``busy_frac``
  is the *average* per-core busy fraction (cycles summed over cores / slowest
  wall), hence <= 1 by construction; the U/r "maximum-core upper bound" reading
  is NOT adopted here (it yields >100% on this data and is not reproducible,
  see the deep-dive report appendix B.4).
* conservation columns (dur / mte2 / vec+scal / mte3 times) for the
  anti-gaming checks: duration must not degrade, mte2 work must be preserved.

U = max(vec_r, mte2_r); S = aiv_time - max(aiv_mte2_time, aiv_vec_time + aiv_scalar_time).

Protocol detection (directory suffix):
  PROF_<case>_new     -> skip 1 (untimed target prime), best5 of the rest
  PROF_<case>_legacy  -> skip --warmup + 1, median
  PROF_<case>         -> skip --warmup + 1, median (historical layout)
"""

import argparse
import csv
import glob
import json
import statistics as st

METRIC_KEYS = (
    "dur",
    "aiv_time",
    "vec_r",
    "mte2_r",
    "scal_r",
    "mte3_r",
    "U",
    "S",
    "eff_freq_gHz",
    "busy_frac",
)
CONSERVATION_KEYS = ("dur", "mte2_us", "vec_scal_us", "mte3_us")


def fnum(v):
    try:
        return float((v or "").strip())
    except ValueError:
        return None


def pct(sorted_vals, p):
    """Linear-interpolation percentile (p in [0, 1]); None on empty input."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * p
    lo = int(k)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] * (1.0 - (k - lo)) + sorted_vals[hi] * (k - lo)


def row_stats(r, freq_gHz):
    t = fnum(r.get("aiv_time(us)"))
    if t is None or t <= 0:
        return None
    vec = fnum(r.get("aiv_vec_time(us)")) or 0.0
    scal = fnum(r.get("aiv_scalar_time(us)")) or 0.0
    mte2 = fnum(r.get("aiv_mte2_time(us)")) or 0.0
    mte3 = fnum(r.get("aiv_mte3_time(us)")) or 0.0
    dur = fnum(r.get("Task Duration(us)"))
    vec_r, mte2_r, scal_r, mte3_r = vec / t, mte2 / t, scal / t, mte3 / t
    cycles = fnum(r.get("aiv_total_cycles"))
    blocks = fnum(r.get("Block Num"))
    eff_freq = None
    r_ratio = None
    if cycles is not None and cycles > 0:
        # cycles are summed over active cores (Block Num, NOT a fixed 64:
        # small shapes run on as few as 2 cores); aiv_time is the slowest wall.
        ncores = blocks if blocks and blocks > 0 else 64.0
        eff_freq = cycles / ncores / t / 1000.0  # GHz
        if freq_gHz and freq_gHz > 0:
            r_ratio = eff_freq / freq_gHz
    return {
        "dur": dur,
        "aiv_time": t,
        "vec_r": round(vec_r, 4),
        "mte2_r": round(mte2_r, 4),
        "scal_r": round(scal_r, 4),
        "mte3_r": round(mte3_r, 4),
        "U": round(max(vec_r, mte2_r), 4),
        "S": round(t - max(mte2, vec + scal), 3),
        "cycles": cycles,
        "eff_freq_gHz": None if eff_freq is None else round(eff_freq, 3),
        "busy_frac": None if r_ratio is None else round(r_ratio, 4),
        "mte2_us": round(mte2, 4),
        "vec_scal_us": round(vec + scal, 4),
        "mte3_us": round(mte3, 4),
    }


def mean_of(rows, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    return out


def fmt(v, spec):
    return "    n/a" if v is None else format(v, spec)


def median_of(rows, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(st.median(vals), 4) if vals else None
    return out


def summarize(stats, skip, mode, freq_gHz, warmup):
    """mode: 'best5' (new protocol) or 'median' (legacy)."""
    first = stats[0]
    hot = stats[skip:] if len(stats) > skip else stats[1:]
    if not hot:
        # Single-row or fully-discarded input: fall back to the rows we have.
        hot = stats[-1:]
    block = {
        "calls": len(stats),
        "hot_calls": len(hot),
        "warmup_discarded": warmup,
        "mode": mode,
        "first": first,
    }
    if mode == "best5":
        by_dur = sorted(hot, key=lambda s: (s["dur"] is None, s["dur"]))
        best = by_dur[:5]
        block["best5_calls"] = len(best)
        block["best5"] = mean_of(best, METRIC_KEYS)
        block["best5_conservation"] = mean_of(best, CONSERVATION_KEYS)
        block["median"] = median_of(hot, METRIC_KEYS)
        ref = block["best5"]
    else:
        block["median"] = median_of(hot, METRIC_KEYS)
        block["median_conservation"] = median_of(hot, CONSERVATION_KEYS)
        ref = block["median"]
    sorted_u = sorted(s["U"] for s in hot)
    block["U_q1"] = round(pct(sorted_u, 0.25), 4) if sorted_u else None
    block["U_q3"] = round(pct(sorted_u, 0.75), 4) if sorted_u else None
    n = len(sorted_u)
    block["U_q1_index"] = (
        sorted_u[n // 4] if n >= 4 else (sorted_u[0] if sorted_u else None)
    )
    block["U_min"] = sorted_u[0] if sorted_u else None
    block["U_max"] = sorted_u[-1] if sorted_u else None
    best_u = max(hot, key=lambda s: s["U"])
    min_dur = min(hot, key=lambda s: (s["dur"] is None, s["dur"]))
    block["best_U_row"] = best_u
    block["min_dur_row"] = min_dur
    if ref["U"] is not None:
        block["four_tuple"] = {
            "U_vec": ref["vec_r"],
            "U_mte2": ref["mte2_r"],
            "dur": ref["dur"],
            "S": ref["S"],
        }
    block["freq_assumption_gHz"] = freq_gHz
    return block


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="warmup calls discarded for legacy dirs (default 10; the first "
        "measured call is always dropped as cold-start insurance)",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=1.8,
        help="assumed nominal per-core frequency in GHz for r = eff_freq/freq "
        "(the CSV has no frequency column; default 1.8)",
    )
    args = parser.parse_args()

    out = {}
    for d in sorted(glob.glob(args.root + "/PROF_*")):
        dirname = d.split("PROF_")[-1]
        if dirname.endswith("_new"):
            case, protocol = dirname[: -len("_new")], "new"
        elif dirname.endswith("_legacy"):
            case, protocol = dirname[: -len("_legacy")], "legacy"
        else:
            case, protocol = dirname, "legacy"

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
            out.setdefault(case, {})[protocol] = {"error": "no kernel rows"}
            continue

        stats = [s for s in (row_stats(r, args.freq) for r in rows) if s]
        if not stats:
            out.setdefault(case, {})[protocol] = {"error": "no usable rows"}
            continue

        if protocol == "new":
            block = summarize(stats, 1, "best5", args.freq, 1)
        else:
            skip = args.warmup + 1 if args.warmup > 0 else 1
            block = summarize(stats, skip, "median", args.freq, args.warmup)
        out.setdefault(case, {})[protocol] = block

    dst = args.root.rstrip("/") + "/bound_stats.json"
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)

    print(
        f"{'case':28s} {'proto':7s} {'dur':>8s} {'U':>7s} {'Q1':>7s} {'S':>7s} "
        f"{'vec':>6s} {'mte2':>6s} {'scal':>6s} {'mte3':>6s} {'effGHz':>7s} {'busy':>6s}"
    )
    for c, protos in out.items():
        for proto in ("new", "legacy"):
            v = protos.get(proto)
            if not v:
                continue
            if "error" in v:
                print(f"{c:28s} {proto:7s} ERROR {v['error']}")
                continue
            m = v.get("best5") if proto == "new" else v.get("median")
            print(
                f"{c:28s} {proto:7s} {m['dur']:8.2f} {m['U'] * 100:6.1f}% "
                f"{v['U_q1'] * 100:6.1f}% {m['S']:7.2f} {m['vec_r'] * 100:5.1f}% "
                f"{m['mte2_r'] * 100:5.1f}% {m['scal_r'] * 100:5.1f}% "
                f"{m['mte3_r'] * 100:5.1f}% {fmt(m['eff_freq_gHz'], '7.3f')} "
                f"{fmt(m['busy_frac'], '6.3f')}"
            )
    print("written:", dst)


if __name__ == "__main__":
    main()
