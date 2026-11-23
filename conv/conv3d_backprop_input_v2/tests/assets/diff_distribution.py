#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""P4 difference distribution for 切K shapes (2.1 §2.6, O-1a evidence).

For every core-K-split case this emits the full evidence row required by 2.1
§2.6: magnitude stats, relative scale, ULP distance, out-of-tolerance counts and
the "not worse than baseline" cross-check.  Plus the **T-class structural
assertions** (T-S1/T-S2/T-S3), which *are* hard gates:

  T-S1  main-round blocks (b in {0 .. totalCnt-r-1}) are byte-identical to baseline
  T-S2  every differing element lies inside the tail r blocks
  T-S3  coreKSplitTailBlocks == r, coreKSplitMode == 2, coreKSplitUsedCore == 36

P4 itself is evidence only — the pass gate stays 2.1 §2.3 P1/P2 (see
golden_metrics.py).  This script never turns a distribution statistic into a
pass criterion.

CLI::

    python3 diff_distribution.py --cand y.bin --baseline base.bin --dtype float16 \
        --shape 1,256,8,56,56 --out diff.csv [--golden g.bin] \
        [--tail-begin-block 108 --block-elems 802816 --total-blocks 112]
    python3 diff_distribution.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

DTYPE_MAP = {
    "float16": np.float16, "fp16": np.float16,
    "bfloat16": "ml_dtypes.bfloat16", "bf16": "ml_dtypes.bfloat16",
    "float32": np.float32, "fp32": np.float32,
}

FIELDS = ["case", "dtype", "n_elem", "n_diff", "ratio_diff", "max_abs", "mean_abs",
          "p50_abs", "p90_abs", "p99_abs", "max_rel", "max_ulp",
          "n_out_of_tol", "viol_ratio", "err_max_abs_golden_base",
          "err_max_abs_golden_cand", "n_out_of_tol_ratio_diff",
          "T-S1", "T-S2", "T-S3", "verdict"]


def np_dtype(name):
    ref = DTYPE_MAP[str(name).lower()]
    if isinstance(ref, str):
        mod, attr = ref.split(".")
        return getattr(__import__(mod, fromlist=[attr]), attr)
    return ref


def to_float32(arr):
    if arr.dtype.name == "bfloat16" or arr.dtype == np.float16:
        return arr.astype(np.float32)
    return arr.astype(np.float64) if arr.dtype == np.float64 else arr.astype(np.float32)


def monotonic_int(arr, dtype_name):
    """ULP-order preserving integer encoding, evaluated per *native* dtype width.

    fp16/bf16 use 16-bit payloads (2.1 §2.6 asks for a separate histogram per
    dtype); promoting to float32 first would inflate fp16 distances by 2^13.
    """
    a = arr.ravel()
    name = str(dtype_name).lower()
    if name in ("float16", "fp16"):
        bits = a.view(np.int16).astype(np.int32)
        mask = np.int32(0x7FFF)
    elif name in ("bfloat16", "bf16"):
        u = a.view(np.uint16).astype(np.int32)
        bits = np.where(u & 0x8000, u - 0x10000, u)
        mask = np.int32(0x7FFF)
    else:
        bits = a.astype(np.float32).view(np.int32)
        mask = np.int32(0x7FFFFFFF)
    return (bits ^ ((bits >> 31) & mask)).astype(np.int64)


def ulp_distance(a, b, dtype_name="float16"):
    ia = monotonic_int(a, dtype_name)
    ib = monotonic_int(b, dtype_name)
    return np.abs(ia - ib)


def _stats(x):
    if x.size == 0:
        return dict(max=0.0, mean=0.0, p50=0.0, p90=0.0, p99=0.0)
    return dict(max=float(x.max()), mean=float(x.mean()),
                p50=float(np.percentile(x, 50)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)))


def diff_one(case, cand_path, baseline_path, *, dtype="float16", shape=None,
             rtol=1e-3, ptol=1e-3, atol=1e-8, golden_path=None,
             tail_begin_block=None, block_elems=None, total_blocks=None,
             t_s3=None):
    cand = np.fromfile(cand_path, dtype=np_dtype(dtype))
    base = np.fromfile(baseline_path, dtype=np_dtype(dtype))
    if shape:
        cand = cand.reshape(shape)
        base = base.reshape(shape)
    if cand.shape != base.shape:
        raise ValueError(f"shape mismatch {cand.shape} vs {base.shape}")
    n = cand.size
    a = to_float32(cand).ravel()
    b = to_float32(base).ravel()
    d = np.abs(a - b)
    n_diff = int((d > 0).sum())
    abs_stats = _stats(d)

    tiny = np.finfo(np.float32).tiny
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(b) > tiny, d / np.abs(b), 0.0)
    max_rel = float(np.nanmax(rel)) if rel.size else 0.0

    ulp = ulp_distance(cand.ravel(), base.ravel(), dtype)
    max_ulp = int(ulp.max()) if ulp.size else 0

    tol = atol + rtol * np.abs(b)
    viol = d > tol
    n_viol = int(viol.sum())

    out = dict(
        case=case, dtype=str(dtype), n_elem=n, n_diff=n_diff,
        ratio_diff=(n_diff / n if n else 0.0),
        max_abs=abs_stats["max"], mean_abs=abs_stats["mean"],
        p50_abs=abs_stats["p50"], p90_abs=abs_stats["p90"], p99_abs=abs_stats["p99"],
        max_rel=max_rel, max_ulp=max_ulp,
        n_out_of_tol=n_viol, viol_ratio=(n_viol / n if n else 0.0),
        err_max_abs_golden_base="", err_max_abs_golden_cand="",
        n_out_of_tol_ratio_diff="",
    )

    if golden_path:
        gold = np.fromfile(golden_path, dtype=np_dtype(dtype))
        if shape:
            gold = gold.reshape(shape)
        g = to_float32(gold).ravel()
        base_err = np.abs(b - g)
        cand_err = np.abs(a - g)
        out["err_max_abs_golden_base"] = float(base_err.max()) if base_err.size else 0.0
        out["err_max_abs_golden_cand"] = float(cand_err.max()) if cand_err.size else 0.0
        base_viol = float((base_err > (atol + rtol * np.abs(g))).mean())
        cand_viol = float((cand_err > (atol + rtol * np.abs(g))).mean())
        out["n_out_of_tol_ratio_diff"] = cand_viol - base_viol

    # ---- T-class structural assertions (hard) ----
    if (tail_begin_block is not None and block_elems is not None and total_blocks is not None):
        begin = int(tail_begin_block) * int(block_elems)
        outside = np.ones(n, dtype=bool)
        outside[begin:] = False
        diff_mask = d > 0
        out["T-S1"] = "PASS" if not diff_mask[outside].any() else "FAIL"
        out["T-S2"] = "PASS" if not diff_mask[outside].any() else "FAIL"
    else:
        out["T-S1"] = "N/A"
        out["T-S2"] = "N/A"
    if t_s3 is None:
        out["T-S3"] = "N/A"
    else:
        out["T-S3"] = "PASS" if bool(t_s3) else "FAIL"

    structural = [v for k, v in out.items() if k.startswith("T-S") and v == "FAIL"]
    out["verdict"] = "PASS" if not structural else "FAIL"
    return out


def write_report(reps, out_csv):
    if not reps:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in reps:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    with open(os.path.splitext(out_csv)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(reps, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def selftest():
    import tempfile
    fails = []

    def chk(name, cond):
        print(f"[diff selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as d:
        n = 1000
        base = np.arange(n, dtype=np.float16)
        cand = base.copy()
        # differences only in the tail region (begin block = 8 of 10 blocks, 100 elems)
        cand[800:] = cand[800:] + np.float16(1.0)
        pa, pb = os.path.join(d, "c.bin"), os.path.join(d, "b.bin")
        cand.tofile(pa)
        base.tofile(pb)
        r = diff_one("case", pa, pb, shape=(n,), tail_begin_block=8, block_elems=100,
                     total_blocks=10, t_s3=True)
        chk("differences confined to tail -> T-S1/T-S2 PASS",
            r["T-S1"] == "PASS" and r["T-S2"] == "PASS" and r["T-S3"] == "PASS"
            and r["verdict"] == "PASS" and r["n_diff"] == 200)
        chk("metrics populated", r["max_abs"] > 0 and r["max_ulp"] >= 1 and r["n_diff"] == 200)
        cand2 = base.copy()
        cand2[0] = cand2[0] + np.float16(1.0)  # outside tail
        cand2[800:] = cand2[800:] + np.float16(1.0)
        pc = os.path.join(d, "c2.bin")
        cand2.tofile(pc)
        r = diff_one("case", pc, pb, shape=(n,), tail_begin_block=8, block_elems=100,
                     total_blocks=10, t_s3=True)
        chk("difference outside tail -> T-S1 FAIL", r["T-S1"] == "FAIL"
            and r["verdict"] == "FAIL")
        # ULP: +1 for positive fp16 is 1 ULP
        nxt = np.nextafter(np.float16(1.0), np.float16(2.0))
        chk("ulp distance to nextafter(fp16) == 1",
            int(np.ravel(ulp_distance(np.float16(1.0), nxt, "float16"))[0]) == 1
            and float(nxt) > 1.0)
        bf = np_dtype("bfloat16")
        chk("ulp distance fp32 1 -> nextafter == 1",
            int(np.ravel(ulp_distance(np.float32(1.0),
                                      np.nextafter(np.float32(1.0), np.float32(2.0)),
                                      "float32"))[0]) == 1)
        # golden cross-check columns
        g = base.astype(np.float16)
        g.tofile(os.path.join(d, "g.bin"))
        r = diff_one("case", pa, pb, shape=(n,), tail_begin_block=8, block_elems=100,
                     total_blocks=10, t_s3=True, golden_path=os.path.join(d, "g.bin"))
        chk("golden cross-check populated",
            isinstance(r["err_max_abs_golden_base"], float)
            and isinstance(r["err_max_abs_golden_cand"], float))
    if fails:
        print(f"[diff selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[diff selftest] all checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand")
    ap.add_argument("--baseline")
    ap.add_argument("--golden")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--shape", default="")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--ptol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-8)
    ap.add_argument("--case", default="case")
    ap.add_argument("--tail-begin-block", type=int)
    ap.add_argument("--block-elems", type=int)
    ap.add_argument("--total-blocks", type=int)
    ap.add_argument("--ts3", choices=["PASS", "FAIL"], help="result of tiling field check")
    ap.add_argument("--out", default="diff_distribution.csv")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not (args.cand and args.baseline):
        ap.error("need --cand and --baseline")
    shape = tuple(int(x) for x in args.shape.split(",")) if args.shape else None
    t_s3 = None if args.ts3 is None else (args.ts3 == "PASS")
    rep = diff_one(args.case, args.cand, args.baseline, dtype=args.dtype, shape=shape,
                   rtol=args.rtol, ptol=args.ptol, atol=args.atol,
                   golden_path=args.golden, tail_begin_block=args.tail_begin_block,
                   block_elems=args.block_elems, total_blocks=args.total_blocks, t_s3=t_s3)
    write_report([rep], args.out)
    for k in FIELDS:
        print(f"  {k:<26} {rep[k]}")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
