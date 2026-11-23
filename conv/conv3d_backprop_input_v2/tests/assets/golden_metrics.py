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
"""Authoritative precision metrics for conv3d_backprop_input_v2 (2.1 §2.3).

Implements the *eight-column* judgement table of 2.1 v1.5 §2.3 as executable hard
assertions.  Sources (verbatim, never widened here):

  rtol = precision_tolerances[i][0]     (ttk resolve.py:243-247)
  ptol = precision_tolerances[i][1]     (ttk resolve.py:243-247)
  atol = absolute_precision[i]          (ttk resolve.py:243-247)
  P1   = (1 - precision) <= ptol        (ttk is_close.py:94-97)
  precision = #{|a-g| <= atol + rtol*|g|} / N   (np.isclose semantics, equal_nan)
  P2   = max|a-g| <= p2_threshold                   (2.1 v1.7 §2.3.2)
         p2_threshold = max(atol, 32 * ULP_dtype(max|golden|))
         ULP_dtype(v) = 2^(floor(log2(v)) - m), m = 10(fp16) / 7(bf16) / 23(fp32)
         P1 and P2 are evaluated *independently* (both asserted, no short-circuit).
  P3   = no NaN/Inf in the candidate
  P0   = bitwise equality vs baseline (未切K shape)       -> --mode p0
  P4   = difference distribution (切K shape, evidence)     -> --mode p4
  P5   = 7-buffer byte equality (determinism)              -> --mode p5

A deliberately *loose* mixed tolerance is kept **only** as a cross-check column
(``cross_check_*``).  When it disagrees with the authoritative verdict the row is
flagged ``divergence`` and the authoritative verdict wins (repo-test-develop
"权威精度断言" #4).

Every case emits, per output tensor and per metric, the five required columns
「输出张量 / 判定指标 / 实测值 / 阈值 / 结论」.

CLI examples::

    python3 golden_metrics.py --mode compare --result st_result.csv \
        --dump-dir ../tmp/golden --out precision_metrics.csv
    python3 golden_metrics.py --mode single --cand y.bin --golden g.bin \
        --dtype float16 --shape 1,64,1,32,32 --rtol 1e-3 --ptol 1e-3 --atol 1e-8
    python3 golden_metrics.py --mode p5 --dir det_out --case L0-N-01
    python3 golden_metrics.py --selftest
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import streamk_cases as sc  # noqa: E402
import bitwise_compare as bc  # noqa: E402
import diff_distribution as dd  # noqa: E402

DTYPE_MAP = {
    "float16": np.float16, "fp16": np.float16, "half": np.float16,
    "bfloat16": "ml_dtypes.bfloat16", "bf16": "ml_dtypes.bfloat16",
    "float32": np.float32, "fp32": np.float32, "float": np.float32,
}


def np_dtype(name):
    key = str(name).lower().replace(" ", "")
    ref = DTYPE_MAP[key]
    if isinstance(ref, str):
        mod, attr = ref.split(".")
        return getattr(__import__(mod, fromlist=[attr]), attr)
    return ref


#: 2.1 v1.7 §2.3.2: P2 is now relative to the golden magnitude.
#: The legacy static bound is kept as an informational column only.
P2_BOUND = {np.dtype("float16"): 1e-1, np.dtype("float32"): 1e-2}
try:  # bfloat16
    import ml_dtypes
    P2_BOUND[np.dtype(ml_dtypes.bfloat16)] = 1.0
except ImportError:  # pragma: no cover
    pass

#: ULP mantissa bits m per dtype (2.1 v1.7 §2.3.2)
ULP_M_BITS = {"float16": 10, "bfloat16": 7, "float32": 23}
P2_N_ULP = 32


def _dtype_name(dtype):
    return np.dtype(dtype).name


def _p2_bound(dtype):
    """Legacy static bound (kept for backward-compatible output only)."""
    dt = np.dtype(dtype)
    if dt.name == "bfloat16":
        return 1.0
    return P2_BOUND[dt]


def ulp_of(value, dtype):
    """ULP_dtype(value) = 2^(floor(log2|value|) - m); 0 for value==0/non-finite."""
    if value is None:
        return 0.0
    v = abs(float(value))
    if not math.isfinite(v) or v == 0.0:
        return 0.0
    m = ULP_M_BITS[_dtype_name(dtype)]
    return float(math.ldexp(1.0, math.floor(math.log2(v)) - m))


def p2_threshold_of(max_golden_abs, dtype, atol, n_ulp=P2_N_ULP):
    """2.1 v1.7 §2.3.2: max(atol, n_ulp * ULP_dtype(max|golden|))."""
    return float(max(atol, n_ulp * ulp_of(max_golden_abs, dtype)))


def _promote(arr):
    # ttk is_close._normalize_dtype: bfloat16 -> float32; fp16 -> float32 for arithmetic.
    if arr.dtype.name == "bfloat16":
        return arr.astype(np.float32)
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    return arr


def close_mask(cand, gold, rtol, atol):
    """Bit-for-bit the ttk ``is_close._close_mask`` semantics (equal_nan=True)."""
    a = _promote(np.asarray(cand))
    b = _promote(np.asarray(gold))
    finite = np.isfinite(a) & np.isfinite(b)
    within = np.abs(a - b) <= atol + rtol * np.abs(b)
    nonfinite_eq = (a == b) | (np.isnan(a) & np.isnan(b))
    return np.where(finite, within, nonfinite_eq)


def evaluate(cand, gold, *, dtype, rtol, ptol, atol,
             cross_rtol=None, cross_atol=None, cross_ratio=0.99):
    cand = np.asarray(cand)
    gold = np.asarray(gold)
    if cand.shape != gold.shape:
        raise ValueError(f"shape mismatch cand={cand.shape} gold={gold.shape}")
    n = int(gold.size)
    if n == 0:
        return dict(n_elem=0, n_bad=0, precision=1.0, one_minus_precision=0.0,
                    allowed_bad=0, pass_P1=True, max_abs=0.0, p2_bound=_p2_bound(dtype),
                    max_golden_abs=0.0, ulp=0.0, n_ulp=P2_N_ULP, p2_threshold=float(atol),
                    pass_P2=True, nan_inf=0, pass_P3=True, verdict="PASS",
                    fail_reason="", cross_check_pass=True, divergence=False,
                    note="empty tensor")
    # ---- P1 (ttk is_close semantics) ----
    ok = close_mask(cand, gold, rtol, atol)
    n_bad = int((~ok).sum())
    precision = (n - n_bad) / n
    one_minus = 1.0 - precision
    allowed_bad = int(math.floor(n * ptol))
    pass_p1 = one_minus <= ptol  # exactly ttk is_close.py:97

    # ---- P2 (2.1 v1.7 §2.3.2) ----
    a = _promote(cand)
    b = _promote(gold)
    finite = np.isfinite(a) & np.isfinite(b)
    nan_inf = int((~np.isfinite(a)).sum())
    if finite.any():
        max_abs = float(np.abs(a[finite] - b[finite]).max())
        max_golden_abs = float(np.abs(b[finite]).max())
    else:
        max_abs = 0.0
        max_golden_abs = 0.0
    if nan_inf:
        max_abs = float("inf")
    ulp = ulp_of(max_golden_abs, dtype)
    p2_thr = p2_threshold_of(max_golden_abs, dtype, atol)
    pass_p2 = (nan_inf == 0) and (max_abs <= p2_thr)
    pass_p3 = nan_inf == 0

    # both P1 and P2 are always evaluated; reason list keeps the P1 -> P2 order
    reasons = []
    if not pass_p1:
        reasons.append(f"P1:1-precision={one_minus:.6e}>ptol={ptol:.6e} (n_bad={n_bad})")
    if not pass_p2:
        reasons.append(f"P2:max_abs={max_abs:.6e}>p2_threshold={p2_thr:.6e} "
                       f"(max_golden_abs={max_golden_abs:.6e}, ulp={ulp:.6e}, n_ulp={P2_N_ULP})")
    if not pass_p3:
        reasons.append(f"P3:nan_inf={nan_inf}")
    fail_reason = "; ".join(reasons)

    # loose self-built tolerance: ONLY a cross-check (never a pass criterion)
    lrtol = cross_rtol if cross_rtol is not None else max(rtol, 1e-2)
    latol = cross_atol if cross_atol is not None else max(atol, 1e-2)
    cross_ok = close_mask(cand, gold, lrtol, latol)
    cross_precision = float(cross_ok.mean())
    cross_pass = cross_precision >= cross_ratio
    auth_pass = pass_p1 and pass_p2 and pass_p3
    divergence = (auth_pass != cross_pass)

    note = ""
    if divergence:
        note = "cross-check disagrees; authoritative metric wins (2.1 §2.3)"
    return dict(
        n_elem=n, n_bad=n_bad, precision=precision, one_minus_precision=one_minus,
        allowed_bad=allowed_bad, pass_P1=bool(pass_p1),
        max_abs=max_abs, p2_bound=_p2_bound(dtype),
        max_golden_abs=max_golden_abs, ulp=ulp, n_ulp=P2_N_ULP,
        p2_threshold=p2_thr, pass_P2=bool(pass_p2),
        nan_inf=nan_inf, pass_P3=bool(pass_p3),
        verdict="PASS" if auth_pass else "FAIL", fail_reason=fail_reason,
        cross_precision=cross_precision, cross_check_pass=bool(cross_pass),
        cross_rtol=lrtol, cross_atol=latol, divergence=bool(divergence), note=note,
    )


def format_failure(case, m):
    """2.1 v1.7 required failure payload: max_abs / p2_threshold / max_golden_abs / ulp / n_bad."""
    return (f"[FAIL] {case}: max_abs={m['max_abs']:.6e} "
            f"p2_threshold={m['p2_threshold']:.6e} "
            f"max_golden_abs={m['max_golden_abs']:.6e} ulp={m['ulp']:.6e} "
            f"n_bad={m['n_bad']} reason={m['fail_reason']}")


# ---------------------------------------------------------------------------
# row formatting: one row per (case, output, metric)
# ---------------------------------------------------------------------------
METRIC_ORDER = ("P1", "P2", "P3")


def metric_rows(case, output_idx, dtype, m):
    rows = [
        dict(case=case, output_tensor=f"y[{output_idx}]", dtype=str(dtype), metric="P1",
             measured=f"1-precision={m['one_minus_precision']:.6e} (n_bad={m['n_bad']}/{m['n_elem']})",
             threshold=f"ptol={m['ptol'] if 'ptol' in m else ''} allowed_bad<={m['allowed_bad']}",
             verdict="PASS" if m["pass_P1"] else "FAIL",
             n_elem=m["n_elem"], n_bad=m["n_bad"], precision=m["precision"],
             one_minus_precision=m["one_minus_precision"], max_abs=m["max_abs"],
             nan_inf=m["nan_inf"]),
        dict(case=case, output_tensor=f"y[{output_idx}]", dtype=str(dtype), metric="P2",
             measured=(f"max_abs={m['max_abs']:.6e} (max_golden_abs={m['max_golden_abs']:.6e}, "
                       f"ulp={m['ulp']:.6e}, n_ulp={m['n_ulp']})"),
             threshold=f"<= p2_threshold={m['p2_threshold']:.6e}",
             verdict="PASS" if m["pass_P2"] else "FAIL",
             n_elem=m["n_elem"], n_bad=m["n_bad"], precision=m["precision"],
             one_minus_precision=m["one_minus_precision"], max_abs=m["max_abs"],
             nan_inf=m["nan_inf"]),
        dict(case=case, output_tensor=f"y[{output_idx}]", dtype=str(dtype), metric="P3",
             measured=f"nan_inf={m['nan_inf']}", threshold="== 0",
             verdict="PASS" if m["pass_P3"] else "FAIL",
             n_elem=m["n_elem"], n_bad=m["n_bad"], precision=m["precision"],
             one_minus_precision=m["one_minus_precision"], max_abs=m["max_abs"],
             nan_inf=m["nan_inf"]),
    ]
    for r in rows:
        r["rtol"] = m.get("rtol", "")
        r["ptol"] = m.get("ptol", "")
        r["atol"] = m.get("atol", "")
        r["cross_check_verdict"] = "PASS" if m["cross_check_pass"] else "FAIL"
        r["divergence"] = "YES" if m["divergence"] else ""
        r["note"] = m["note"]
        r["case_verdict"] = m["verdict"]
        r["max_golden_abs"] = m.get("max_golden_abs", "")
        r["ulp"] = m.get("ulp", "")
        r["n_ulp"] = m.get("n_ulp", "")
        r["p2_threshold"] = m.get("p2_threshold", "")
        r["pass_P2"] = "PASS" if m.get("pass_P2") else "FAIL"
        r["fail_reason"] = m.get("fail_reason", "")
    return rows


ROW_FIELDS = ["case", "output_tensor", "dtype", "metric", "measured", "threshold", "verdict",
              "n_elem", "n_bad", "precision", "one_minus_precision", "rtol", "ptol", "atol",
              "max_abs", "max_golden_abs", "ulp", "n_ulp", "p2_threshold", "pass_P2",
              "nan_inf", "cross_check_verdict", "divergence", "fail_reason", "note", "case_verdict"]


# ---------------------------------------------------------------------------
# case discovery (compare mode)
# ---------------------------------------------------------------------------
def _case_meta():
    meta = {}
    for c in list(sc.CASES) + list(sc.SUPPLEMENTARY):
        meta[c["id"]] = c
    return meta


def _find_cand(dump_dir, case, idx, cand_pattern=None):
    patterns = []
    if cand_pattern:
        patterns.append(cand_pattern.format(case=case, i=idx))
    patterns += [
        f"{case}_output_{idx}.bin", f"{case}_y_{idx}.bin", f"{case}_y.bin",
        f"{case}_out_{idx}.bin", os.path.join(case, f"output_{idx}.bin"),
        os.path.join(case, "y.bin"),
    ]
    for p in patterns:
        full = p if os.path.isabs(p) else os.path.join(dump_dir, p)
        if os.path.isfile(full):
            return full
    return None


def _find_golden(dump_dir, case, idx, golden_pattern=None):
    patterns = []
    if golden_pattern:
        patterns.append(golden_pattern.format(case=case, i=idx))
    patterns += [f"{case}_golden_{idx}.bin", os.path.join(case, f"golden_{idx}.bin")]
    for p in patterns:
        full = p if os.path.isabs(p) else os.path.join(dump_dir, p)
        if os.path.isfile(full):
            return full
    return None


def _read_result_csv(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row.get("testcase_name") or row.get("case") or row.get("name")
            if name:
                rows[name] = row
    return rows


def _parse_tol(row, idx, fallback):
    """Resolve (rtol, ptol, atol, dtype) for output ``idx`` from a ttk result row."""
    dtype = fallback["dtype"]
    out_dtypes = row.get("output_dtypes") if row else None
    if out_dtypes:
        try:
            vals = ast.literal_eval(out_dtypes)
            dtype = vals[idx] if idx < len(vals) else vals[0]
        except (ValueError, SyntaxError):
            pass
    ptol = fallback["ptol"]
    rtol = fallback["rtol"]
    atol = fallback["atol"]
    pt = (row or {}).get("precision_tolerances")
    if pt:
        try:
            vals = ast.literal_eval(pt)
            if isinstance(vals, (tuple, list)) and len(vals) > 0:
                pair = vals[idx] if idx < len(vals) else vals[0]
                rtol, ptol = float(pair[0]), float(pair[1])
        except (ValueError, SyntaxError):
            pass
    ap = (row or {}).get("absolute_precision")
    if ap not in (None, ""):
        try:
            vals = ast.literal_eval(str(ap))
            if isinstance(vals, (tuple, list)):
                atol = float(vals[idx] if idx < len(vals) else vals[0])
            else:
                atol = float(vals)
        except (ValueError, SyntaxError):
            pass
    return str(dtype), float(rtol), float(ptol), float(atol)


def _normalize_case(name, meta):
    """ttk result rows are named ``ttk_kernel_<op>_<case>``; map back to the case id."""
    if name in meta:
        return name
    for cid in sorted(meta.keys(), key=len, reverse=True):
        if name == cid or name.endswith("_" + cid) or ("_" + cid + "_") in name:
            return cid
    return name


def run_compare(result_csv, dump_dir, out_csv, cand_pattern=None, golden_pattern=None,
                strict=True):
    meta = _case_meta()
    results = _read_result_csv(result_csv) if result_csv else {}
    if results:
        results = {_normalize_case(k, meta): v for k, v in results.items()}
    if results:
        cases = sorted(results.keys())
    else:
        # no result CSV: discover from the dump dir (only cases that have bins)
        cases = sorted({os.path.basename(p).split("_output_")[0]
                        for p in glob.glob(os.path.join(dump_dir or "", "*_output_*.bin"))})
        if not cases:
            cases = sorted(meta.keys())
    rows, summary = [], []
    for case in cases:
        if case not in meta:
            # unknown case: cannot resolve the authoritative tolerance table -> skip loudly
            print(f"[warn] {case}: not in streamk_cases; skipped (no authoritative tolerance)",
                  file=sys.stderr)
            continue
        c = meta[case]
        cand = _find_cand(dump_dir, case, 0, cand_pattern)
        gold = _find_golden(dump_dir, case, 0, golden_pattern)
        if not (cand and gold):
            if results:
                print(f"[warn] {case}: candidate/golden bin not found in {dump_dir}; skipped",
                      file=sys.stderr)
            continue
        dtype, rtol, ptol, atol = _parse_tol(results.get(case), 0, c)
        expect_shape = tuple(c["y_phys"]) if c["data_format"] == "NCDHW" else tuple(c["y_phys"])
        cand_a = np.fromfile(cand, dtype=np_dtype(dtype)).reshape(expect_shape)
        gold_a = np.fromfile(gold, dtype=np_dtype(dtype)).reshape(expect_shape)
        m = evaluate(cand_a, gold_a, dtype=dtype, rtol=rtol, ptol=ptol, atol=atol)
        m["rtol"], m["ptol"], m["atol"] = rtol, ptol, atol
        rr = metric_rows(case, 0, dtype, m)
        rows += rr
        summary.append(dict(case=case, dtype=dtype, verdict=m["verdict"],
                            one_minus_precision=m["one_minus_precision"], ptol=ptol,
                            max_abs=m["max_abs"], p2_bound=m["p2_bound"],
                            max_golden_abs=m["max_golden_abs"], ulp=m["ulp"],
                            n_ulp=m["n_ulp"], p2_threshold=m["p2_threshold"],
                            n_bad=m["n_bad"], fail_reason=m["fail_reason"],
                            divergence=m["divergence"], note=m["note"]))
    write_rows(rows, out_csv)
    if strict and any(s["verdict"] != "PASS" for s in summary):
        bad = [s for s in summary if s["verdict"] != "PASS"]
        print(f"[FAIL] {len(bad)} case(s) failed the authoritative metric: "
              f"{[b['case'] for b in bad]}", file=sys.stderr)
        for b in bad:
            print(format_failure(b["case"], b), file=sys.stderr)
        return 1
    print(f"[ok] {len(summary)} case(s) evaluated -> {out_csv}")
    return 0


def write_rows(rows, out_csv):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in ROW_FIELDS})
    json_path = os.path.splitext(out_csv)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False, default=str)
        fh.write("\n")


# ---------------------------------------------------------------------------
# P0 / P4 / P5 modes
# ---------------------------------------------------------------------------
def run_p0(cand, baseline, dtype, shape, out_csv, case="case"):
    rows = bc.compare_bins(case, cand, baseline, dtype=dtype, shape=shape)
    rows = [rows]
    bc.write_rows(rows, out_csv)
    ok = rows[0]["verdict"] == "PASS"
    return 0 if ok else 1


def run_p4(cand, baseline, dtype, shape, out_csv, case="case", tail=None, block_elems=None,
           total_blocks=None):
    rep = dd.diff_one(case, cand, baseline, dtype=dtype, shape=shape,
                      tail_begin_block=tail, block_elems=block_elems,
                      total_blocks=total_blocks)
    dd.write_report([rep], out_csv)
    return 0


def run_p5(det_dir, case, shape, dtype, out_csv=None, buffers=None):
    rep = bc.det_compare(det_dir, case, shape=shape, dtype=dtype, buffers=buffers)
    if out_csv:
        bc.write_rows(rep["rows"], out_csv)
    return 0 if rep["verdict"] == "PASS" else 1


# ---------------------------------------------------------------------------
# self-test (synthetic, no NPU/CANN needed)
# ---------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(0)
    fails = []

    def chk(name, cond):
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    # P1 boundary: 10000 elems, ptol=1e-3 -> allowed_bad=10 (floor(N*ptol))
    gold = rng.uniform(0, 1, 10000).astype(np.float32)
    cand = gold.copy()
    cand[0] += 5.0  # 1 bad
    m = evaluate(cand, gold, dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("P1 1 bad / 10000 passes", m["n_bad"] == 1 and m["pass_P1"])
    cand[1:12] += 5.0  # total 12 bad > allowed 10
    m = evaluate(cand, gold, dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("P1 12 bad / 10000 fails", m["n_bad"] == 12 and not m["pass_P1"])
    chk("P1 allowed_bad == floor(N*ptol)", m["allowed_bad"] == 10)

    # ---- P2 (2.1 v1.7 §2.3.2): max_abs <= max(atol, 32*ULP(max|golden|)) ----
    # fp16: golden max = 100 -> e=6, m=10 -> ULP=2^-4=0.0625, threshold=max(1e-8, 2.0)=2.0
    gold = np.full(64, 100.0, dtype=np.float16)
    cand = gold.copy()
    cand[0] = np.float16(101.875)          # +30 ULP
    m = evaluate(cand, gold, dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P2 fp16 max_golden_abs==100", m["max_golden_abs"] == 100.0)
    chk("P2 fp16 ulp==0.0625", m["ulp"] == 0.0625)
    chk("P2 fp16 p2_threshold==2.0", m["p2_threshold"] == 2.0)
    chk("P2 fp16 30ULP passes", m["pass_P2"] and m["max_abs"] == 1.875)
    cand[0] = np.float16(102.0625)         # +33 ULP
    m = evaluate(cand, gold, dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P2 fp16 33ULP fails", (not m["pass_P2"]) and m["max_abs"] == 2.0625)

    # bf16: m=7 -> ULP=0.5 at 100, threshold=16.0
    bf = np_dtype("bfloat16")
    gold = np.full(16, 100.0, dtype=bf)
    cand = gold.copy()
    cand[0] = np_dtype("bfloat16")(115.0)   # +30 ULP
    m = evaluate(cand, gold, dtype="bfloat16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P2 bf16 ulp==0.5 / threshold==16", m["ulp"] == 0.5 and m["p2_threshold"] == 16.0)
    chk("P2 bf16 30ULP passes", m["pass_P2"] and m["max_abs"] == 15.0)
    cand[0] = np_dtype("bfloat16")(116.5)   # +33 ULP
    m = evaluate(cand, gold, dtype="bfloat16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P2 bf16 33ULP fails", (not m["pass_P2"]) and m["max_abs"] == 16.5)

    # fp32: m=23 -> ULP=2^-17, threshold=32*2^-17
    gold = np.full(16, 100.0, dtype=np.float32)
    cand = gold.copy()
    cand[0] = np.float32(100.0 + 30 * 2 ** -17)
    m = evaluate(cand, gold, dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("P2 fp32 threshold = 32*2^-17", abs(m["p2_threshold"] - 32 * 2 ** -17) < 1e-15
        and m["pass_P2"])
    cand[0] = np.float32(100.0 + 33 * 2 ** -17)
    m = evaluate(cand, gold, dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("P2 fp32 33ULP fails", not m["pass_P2"])

    # atol dominates when the golden magnitude is tiny (ULP << atol)
    m = evaluate(np.array([1e-20], np.float32), np.array([1e-20], np.float32),
                 dtype="float32", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P2 atol dominates tiny golden", m["p2_threshold"] == 1e-8)

    # P1 and P2 are both evaluated (no short-circuit): a P2-only failure must
    # still report a P1 verdict, and vice versa.
    m = evaluate(np.array([102.0625], np.float16), np.array([100.0], np.float16),
                 dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    ok = m["pass_P2"]  # placeholder to keep flake quiet
    chk("P2-fail case still carries P1 verdict", isinstance(m["pass_P1"], bool) and not ok)
    chk("fail_reason lists P1 then P2", m["fail_reason"].find("P1:") < m["fail_reason"].find("P2:"))

    # ---- L0-N-08 regression profile (2.1 v1.7 expected values) ----
    rng_l0n08 = np.random.default_rng(8)
    gold = rng_l0n08.uniform(90.0, 110.0, 65536).astype(np.float16)
    cand = gold.copy()
    cand[0] = np.float16(cand[0] + np.float16(0.5))
    m = evaluate(cand, gold, dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("L0-N-08 pass_P1", m["pass_P1"])
    chk("L0-N-08 max_abs==0.5", m["max_abs"] == 0.5)
    chk("L0-N-08 max_golden_abs ~= 1e2", 90.0 <= m["max_golden_abs"] <= 110.0)
    chk("L0-N-08 ulp==0.0625", m["ulp"] == 0.0625)
    chk("L0-N-08 p2_threshold==2.0", m["p2_threshold"] == 2.0)
    chk("L0-N-08 pass_P2", m["pass_P2"])
    chk("L0-N-08 failure payload fields",
        all(k in format_failure("L0-N-08", m) for k in
            ("max_abs=", "p2_threshold=", "max_golden_abs=", "ulp=", "n_bad=")))

    # P3: NaN in candidate
    cand = np.array([1.0, np.nan], dtype=np.float16)
    m = evaluate(cand, np.array([1.0, 1.0], np.float16), dtype="float16",
                 rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P3 NaN detected", m["nan_inf"] == 1 and not m["pass_P3"])

    # equal_nan semantics: both NaN counts as equal for P1 (ttk equal_nan=True)
    cand = np.array([np.nan], dtype=np.float16)
    gold = np.array([np.nan], dtype=np.float16)
    m = evaluate(cand, gold, dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8)
    chk("P1 both-NaN is equal (ttk equal_nan)", m["n_bad"] == 0)
    chk("P3 still fails on NaN", not m["pass_P3"])

    # authoritative vs loose cross-check divergence
    gold = np.zeros(1000, dtype=np.float32)
    cand = np.zeros(1000, dtype=np.float32)
    cand[:50] = 0.0015   # relative error tiny in absolute terms; atol=1e-8 -> 50 bad
    m = evaluate(cand, gold, dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("divergence flagged, authoritative wins",
        (not m["pass_P1"]) and m["cross_check_pass"] and m["divergence"]
        and m["verdict"] == "FAIL")

    # atol is authoritative (1e-8), not the requirement's literal 1e-3
    m = evaluate(np.array([1e-4], np.float32), np.array([0.0], np.float32),
                 dtype="float32", rtol=1e-4, ptol=1e-3, atol=1e-8)
    chk("atol=1e-8 is applied (1e-4 > 1e-8 -> bad)", m["n_bad"] == 1)

    # metric row shape (five required columns present)
    rows = metric_rows("C-U1", 0, "float16",
                       evaluate(np.zeros(4, np.float16), np.zeros(4, np.float16),
                                dtype="float16", rtol=1e-3, ptol=1e-3, atol=1e-8))
    need = {"output_tensor", "metric", "measured", "threshold", "verdict"}
    chk("five required columns present", need.issubset(set(rows[0])))
    need_v17 = {"max_golden_abs", "ulp", "n_ulp", "p2_threshold", "pass_P2", "fail_reason"}
    chk("v1.7 P2 fields present in rows", need_v17.issubset(set(rows[0])))
    chk("three metrics emitted", [r["metric"] for r in rows] == ["P1", "P2", "P3"])

    if fails:
        print(f"[selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[selftest] all checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["compare", "single", "p0", "p4", "p5", "selftest"],
                    default="compare")
    ap.add_argument("--result", help="ttk result CSV (compare mode)")
    ap.add_argument("--dump-dir", help="directory holding candidate + golden bins")
    ap.add_argument("--cand-pattern")
    ap.add_argument("--golden-pattern")
    ap.add_argument("--out", default="precision_metrics.csv")
    ap.add_argument("--cand")
    ap.add_argument("--golden")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--shape", default="", help="comma separated, e.g. 1,64,1,32,32")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--ptol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-8)
    ap.add_argument("--case", default="case")
    ap.add_argument("--dir", help="determinism output dir (p5)")
    ap.add_argument("--tail-begin-block", type=int)
    ap.add_argument("--block-elems", type=int)
    ap.add_argument("--total-blocks", type=int)
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="alias for --mode selftest")
    args = ap.parse_args(argv)

    if args.mode == "selftest" or args.selftest:
        return selftest()
    shape = tuple(int(x) for x in args.shape.split(",")) if args.shape else None
    if args.mode == "compare":
        if not (args.result or args.dump_dir):
            ap.error("compare mode needs --result and/or --dump-dir")
        return run_compare(args.result, args.dump_dir, args.out, args.cand_pattern,
                           args.golden_pattern, strict=not args.no_strict)
    if args.mode == "single":
        dtype = args.dtype
        cand = np.fromfile(args.cand, dtype=np_dtype(dtype))
        gold = np.fromfile(args.golden, dtype=np_dtype(dtype))
        if shape:
            cand, gold = cand.reshape(shape), gold.reshape(shape)
        m = evaluate(cand, gold, dtype=dtype, rtol=args.rtol, ptol=args.ptol, atol=args.atol)
        m["rtol"], m["ptol"], m["atol"] = args.rtol, args.ptol, args.atol
        rows = metric_rows(args.case, 0, dtype, m)
        write_rows(rows, args.out)
        for r in rows:
            print(f"{r['case']} {r['output_tensor']} {r['metric']}: "
                  f"measured={r['measured']} threshold={r['threshold']} -> {r['verdict']}")
        if m["verdict"] != "PASS":
            print(format_failure(args.case, m), file=sys.stderr)
            return 1
        return 0
    if args.mode == "p0":
        return run_p0(args.cand, args.golden, args.dtype, shape, args.out, args.case)
    if args.mode == "p4":
        return run_p4(args.cand, args.golden, args.dtype, shape, args.out, args.case,
                      args.tail_begin_block, args.block_elems, args.total_blocks)
    if args.mode == "p5":
        return run_p5(args.dir, args.case, shape, args.dtype, args.out)
    return 2


if __name__ == "__main__":
    sys.exit(main())
