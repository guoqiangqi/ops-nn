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
"""Offline golden harness for conv3d_backprop_input_v2.

Mode B of ``repo-test-develop``: the CPU golden is the repo's single
``tests/assets/golden.py`` (NOT re-authored — 2.1 §2.1).  This script is the
*executor* around it:

  * ``--gen-inputs``  deterministic input generation + ``.bin`` dump (reused by
    ttk prepare / det_launch / A-B replay so that cross-process comparison never
    mixes RNG differences, 2.1 §2.4.2 "输入固化").
  * ``--golden``      run the golden and dump ``<case>_golden_0.bin`` (raw bytes).
  * ``--selfcheck``   independent naive CPU reference (direct scatter-accumulate
    definition of dx) on a curated small subset; asserts the golden agrees.
  * ``--list``        list available cases.

Everything is deterministic and runs on CPU; no NPU / CANN package required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import golden as golden_mod  # noqa: E402
import input as input_mod  # noqa: E402
import streamk_cases as sc  # noqa: E402

NP_DTYPE = {
    "float16": np.float16,
    "bfloat16": "ml_dtypes.bfloat16",
    "float32": np.float32,
    "int32": np.int32,
    "int64": np.int64,
}


def np_dtype(name):
    ref = NP_DTYPE[name]
    if isinstance(ref, str):
        mod, attr = ref.split(".")
        return getattr(__import__(mod, fromlist=[attr]), attr)
    return ref


def rng_for(case_id, salt=0):
    h = hashlib.sha256(f"{case_id}|{salt}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _uniform(rng, shape, rng_range, dtype):
    lo, hi = float(rng_range[0]), float(rng_range[1])
    arr = rng.uniform(lo, hi, size=tuple(shape)).astype(np.float32)
    return arr.astype(np_dtype(dtype))


def build_inputs(case, seed_salt=0):
    """Create (input_size, filter, out_backprop) as numpy arrays for one case."""
    rng = rng_for(case["id"], seed_salt)
    ranges = case["ranges"]
    input_size = np.asarray(case["input_size"], dtype=np_dtype(case["input_size_dtype"]))
    flt = _uniform(rng, case["f"], ranges[1], case["dtype"])
    obp = _uniform(rng, case["dy"], ranges[2], case["dy_dtype"])
    # Same-source truncation: golden must see the exact bytes the device sees.
    if case["dtype"] == "float32" and case.get("enable_hf32"):
        flt = input_mod.conv3d_backprop_input_v2_input(
            input_size, flt, obp, input_dtypes=("int32", "float32", "float32"),
            enable_hf32=True)[1]
        obp = input_mod.conv3d_backprop_input_v2_input(
            input_size, flt, obp, input_dtypes=("int32", "float32", "float32"),
            enable_hf32=True)[2]
    return input_size, flt, obp


def call_golden(case, input_size, flt, obp):
    kwargs = dict(
        strides=case["strides"],
        pads=case["pads"],
        dilations=case["dilations"],
        groups=case["groups"],
        data_format=case["data_format"],
        enable_hf32=bool(case.get("enable_hf32", False)),
        input_formats=list(case["input_formats"]),
        output_formats=list(case["output_formats"]),
        input_ori_shapes=[list((5,)), list(case["f"]),
                          list(case.get("dy_phys", case["dy"]))],
        output_ori_shapes=[list(case.get("y_phys", case["y"]))],
        input_dtypes=[case["input_size_dtype"], case["dtype"], case["dy_dtype"]],
        output_dtypes=[case["dtype"]],
        short_soc_version="Ascend950",
    )
    return golden_mod.conv3d_backprop_input_v2_golden(input_size, flt, obp, **kwargs)


def dump_case(case, out_dir, do_golden=True):
    os.makedirs(out_dir, exist_ok=True)
    input_size, flt, obp = build_inputs(case)
    files = {}
    for name, arr in (("input_size", input_size), ("filter", flt), ("out_backprop", obp)):
        p = os.path.join(out_dir, f"{case['id']}_{name}.bin")
        arr.tofile(p)
        files[name] = dict(path=p, shape=list(arr.shape), dtype=str(arr.dtype),
                           sha256=_sha256(p))
    meta = dict(case=case["id"], dtype=case["dtype"],
                y=list(case.get("y_phys", case["y"])),
                y_logical=list(case["y"]), filter=list(case["f"]),
                out_backprop=list(case.get("dy_phys", case["dy"])),
                strides=case["strides"], pads=case["pads"], dilations=case["dilations"],
                groups=case["groups"], data_format=case["data_format"],
                input_size=list(case["input_size"]),
                input_size_dtype=case["input_size_dtype"],
                input_formats=list(case["input_formats"]),
                output_formats=list(case["output_formats"]),
                ranges=[list(r) for r in case["ranges"]], inputs=files)
    if do_golden:
        out = call_golden(case, input_size, flt, obp)
        expect_shape = tuple(case.get("y_phys", case["y"]))
        if tuple(out.shape) != expect_shape:
            raise RuntimeError(f"{case['id']}: golden shape {out.shape} != {expect_shape}")
        p = os.path.join(out_dir, f"{case['id']}_golden_0.bin")
        np.ascontiguousarray(out).tofile(p)
        meta["golden"] = dict(path=p, shape=list(out.shape), dtype=str(out.dtype),
                              n_elem=int(out.size), sha256=_sha256(p),
                              finite=bool(np.isfinite(out.astype(np.float32)).all()))
    with open(os.path.join(out_dir, f"{case['id']}_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return meta


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# independent naive reference (definition-level, float64) for --selfcheck
# ---------------------------------------------------------------------------
def naive_dx_reference(y_shape, filter_shape, dy, filt, strides, pads, dilations, groups):
    """Direct definition of conv3d_backprop_input (scatter-accumulate), float64.

    y[n,ci,di,hi,wi] = sum_{co,kd,kh,kw} dy[n,co,do,ho,wo] * W[co,ci,kd,kh,kw]
    with do = (di + padFront - kd*dilD) / strideD  (only when divisible & in range)
    """
    n, cin, di_, hi, wi = y_shape
    cout, cin_g, kd, kh, kw = filter_shape
    sd, sh, sw = strides
    pf, pb, pt, pbot, pl, pr = pads
    dd, dh, dw = dilations
    dy = np.asarray(dy, dtype=np.float64)
    w = np.asarray(filt, dtype=np.float64)
    assert dy.shape[1] == cout and cin == cin_g * groups
    out = np.zeros(y_shape, dtype=np.float64)
    cout_g = cout // groups
    for n_i in range(n):
        for c_i in range(cin):
            g = c_i // cin_g
            for d_i in range(di_):
                dnum = d_i + pf
                for kd_i in range(kd):
                    if (dnum - kd_i * dd) % sd != 0:
                        continue
                    do = (dnum - kd_i * dd) // sd
                    if do < 0 or do >= dy.shape[2]:
                        continue
                    for h_i in range(hi):
                        hnum = h_i + pt
                        for kh_i in range(kh):
                            if (hnum - kh_i * dh) % sh != 0:
                                continue
                            ho = (hnum - kh_i * dh) // sh
                            if ho < 0 or ho >= dy.shape[3]:
                                continue
                            wrow = w[g * cout_g:(g + 1) * cout_g, c_i - g * cin_g, kd_i, kh_i, :]
                            for w_i in range(wi):
                                wnum = w_i + pl
                                for kw_i in range(kw):
                                    if (wnum - kw_i * dw) % sw != 0:
                                        continue
                                    wo = (wnum - kw_i * dw) // sw
                                    if wo < 0 or wo >= dy.shape[4]:
                                        continue
                                    out[n_i, c_i, d_i, h_i, w_i] += np.dot(
                                        dy[n_i, g * cout_g:(g + 1) * cout_g, do, ho, wo],
                                        wrow[:, kw_i])
    return out


SELFCHECK_CASES = [
    # min shape: y = dy * W exactly
    dict(id="SELFCHECK-MIN", dtype="float16", y=(1, 1, 1, 1, 1), f=(1, 1, 1, 1, 1),
         dy=(1, 1, 1, 1, 1), pads=[0, 0, 0, 0, 0, 0], strides=[1, 1, 1, 1, 1],
         dilations=[1, 1, 1, 1, 1], groups=1, data_format="NCDHW",
         input_formats=("ND", "NCDHW", "NCDHW"), output_formats=("NCDHW",),
         input_size=[1, 1, 1, 1, 1], input_size_dtype="int32", dy_dtype="float16",
         ranges=((0, 1), (0, 1), (0, 1)), rtol=1e-3, ptol=1e-3, atol=1e-8,
         expect={}, assertions=[], reference=None, notes="", perf=False,
         supplementary=False, filter_ndhwc=False, filter_dhwcn=False),
    # strided / dilated / grouped small case
    dict(id="SELFCHECK-SMALL", dtype="float32", y=(1, 2, 3, 4, 4), f=(4, 1, 2, 2, 2),
         dy=(1, 4, 4, 6, 6), pads=[1, 1, 1, 1, 1, 1], strides=[1, 2, 2],
         dilations=[1, 2, 2], groups=2, data_format="NCDHW",
         input_formats=("ND", "NCDHW", "NCDHW"), output_formats=("NCDHW",),
         input_size=[1, 2, 3, 4, 4], input_size_dtype="int32", dy_dtype="float32",
         ranges=((-1, 1), (-1, 1), (-1, 1)), rtol=1e-4, ptol=1e-4, atol=1e-8,
         expect={}, assertions=[], reference=None, notes="", perf=False,
         supplementary=False, filter_ndhwc=False, filter_dhwcn=False),
]
# strides/dilations in golden are 5-element (N,C,D,H,W); normalise the small case
SELFCHECK_CASES[1]["strides"] = [1, 1, 1, 2, 2]
SELFCHECK_CASES[1]["dilations"] = [1, 1, 1, 2, 2]


def selfcheck(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for case in SELFCHECK_CASES:
        input_size, flt, obp = build_inputs(case, seed_salt=7)
        got = call_golden(case, input_size, flt, obp)
        if case["data_format"] == "NCDHW":
            ref = naive_dx_reference(case["y"], case["f"], obp, flt, case["strides"][2:],
                                     case["pads"], case["dilations"][2:], case["groups"])
        else:
            raise RuntimeError("selfcheck only supports NCDHW")
        got_f = got.astype(np.float64)
        # max_abs / P1 against the independent definition (same metric shape as 2.1 §2.3)
        diff = np.abs(got_f - ref)
        tol = case["atol"] + case["rtol"] * np.abs(ref)
        precision = float((diff <= tol).mean())
        p1 = (1.0 - precision) <= case["ptol"]
        # golden uses fp16/fp32 accumulation; a definition-level float64 reference
        # can only be compared with a dtype-scaled tolerance (cross-check only).
        dtype_eps = 2 ** -10 if case["dtype"] == "float16" else 2 ** -23
        cross_max = max(1e-3, 64 * dtype_eps * float(np.abs(ref).max()))
        ok = p1 and float(diff.max()) <= cross_max
        rows.append(dict(case=case["id"], dtype=case["dtype"], shape=list(got.shape),
                         n_elem=int(got.size), n_bad=int((diff > tol).sum()),
                         precision=precision, one_minus_precision=1 - precision,
                         ptol=case["ptol"], pass_P1=p1, max_abs=float(diff.max()),
                         cross_max=cross_max, pass_definition=bool(ok),
                         finite=bool(np.isfinite(got_f).all())))
        if not ok:
            raise SystemExit(f"golden selfcheck FAILED for {case['id']}: {rows[-1]}")
    report = os.path.join(out_dir, "golden_selfcheck.json")
    with open(report, "w", encoding="utf-8") as fh:
        json.dump(dict(golden_module=golden_mod.__file__, rows=rows), fh, indent=2,
                  ensure_ascii=False)
        fh.write("\n")
    for r in rows:
        print(f"[selfcheck] {r['case']}: shape={r['shape']} n_bad={r['n_bad']} "
              f"1-precision={r['one_minus_precision']:.3e} max_abs={r['max_abs']:.3e} "
              f"P1={'PASS' if r['pass_P1'] else 'FAIL'} definition=PASS")
    print(f"[selfcheck] report -> {report}")
    return rows


def all_cases():
    out = list(sc.CASES) + list(sc.SUPPLEMENTARY)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "tmp", "golden_out"))
    ap.add_argument("--case", action="append", default=[], help="case id (repeatable)")
    ap.add_argument("--all", action="store_true", help="all 46 new + 1 supplementary cases")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--gen-inputs", action="store_true", help="dump deterministic inputs")
    ap.add_argument("--golden", action="store_true", help="also compute + dump golden")
    ap.add_argument("--selfcheck", action="store_true", help="independent definition check")
    ap.add_argument("--max-elems", type=int, default=200_000_000,
                    help="skip cases whose dy+g+filter exceed this many elements")
    args = ap.parse_args(argv)

    cases = all_cases()
    if args.list:
        for c in cases:
            print(f"{c['id']:<10} {c['level']:<3} {c['kind']:<8} {c['dtype']:<8} "
                  f"y={tuple(c['y'])} f={tuple(c['f'])} dy={tuple(c['dy'])}")
        return 0
    if args.selfcheck:
        selfcheck(args.out)
        return 0

    selected = cases if args.all else [c for c in cases if c["id"] in set(args.case)]
    if not selected:
        print("nothing selected: use --all / --case / --selfcheck / --list", file=sys.stderr)
        return 2
    for c in selected:
        if c["kind"] == "negative":
            print(f"[skip] {c['id']}: negative/validation case — golden is undefined here "
                  f"(expected: parameter-check error, see st/arch35/negative)")
            continue
        if 0 in tuple(c["y"]) or 0 in tuple(c["dy"]):
            print(f"[skip] {c['id']}: empty tensor (Di=0) — CPU golden conv_transpose3d rejects it; "
                  f"L2-01 behaviour is frozen by first execution (2.1 §4.3 E-5)")
            continue
        n = int(np.prod(c["f"])) + int(np.prod(c["dy"])) + int(np.prod(c["y"]))
        if n > args.max_elems:
            print(f"[skip] {c['id']}: {n} elems > --max-elems {args.max_elems}")
            continue
        meta = dump_case(c, args.out, do_golden=args.golden)
        print(f"[ok] {c['id']}: inputs dumped"
              + (f", golden {meta['golden']['shape']} {meta['golden']['dtype']} "
                 f"finite={meta['golden']['finite']}" if args.golden else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
