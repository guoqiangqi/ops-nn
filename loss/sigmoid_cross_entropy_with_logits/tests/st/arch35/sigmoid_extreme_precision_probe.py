#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Reproducible precision-evidence probe for SigmoidCrossEntropyWithLogits extreme cases.

This tool does NOT use the tested NPU operator to build the reference. It reads the
TTK npy dumps produced by a kernel run and, for every case, derives an INDEPENDENT
float64 reference straight from the dumped inputs, then reports both the
community-default ``stat_rel_err`` verdict and the CANN float-compute
mixed-tolerance contract verdict (references/float_compute.md).

Usage
-----
1) Run the extreme suite with dumps enabled (from the ops-test-kit root)::

     python3 -m ttk kernel \
       -i <ops-nn>/loss/sigmoid_cross_entropy_with_logits/tests/st/arch35/\
ttk_kernel_sigmoid_cross_entropy_with_logits_extreme.csv \
       --plugin <ops-nn>/loss/sigmoid_cross_entropy_with_logits/tests/assets \
       --dev 0 --seed 0 --dump in,out,golden --dump-format npy --single-log

   The default comparator (stat_rel_err) reports the BEFORE result; add
   ``--compare close`` to let TTK itself evaluate the mixed-tolerance contract
   (tolerances are carried per row in the CSV columns) for the AFTER result.

2) Point this probe at the dump directory (env NPU_DUMP_PATH of the run)::

     python3 sigmoid_extreme_precision_probe.py <dump_dir>

The probe cross-checks TTK's own verdicts and additionally enforces the second
contract condition (max_abs_error <= max_abs_error_limit) that ``--compare close``
alone does not check.
"""

import glob
import json
import os
import sys

import ml_dtypes
import numpy as np

# ---- community-default stat_rel_err (ttk/core_modules/comparison/{stat_rel_err,resolve}.py) ----
SRE_FLOOR = 1e-7
SRE_MARE_RATIO = 10
SRE_TH = {"float16": 2**-10, "bfloat16": 2**-7, "float32": 2**-13}

# ---- CANN mixed-tolerance contract (float_compute.md): (rtol, atol, ratio, fixed_limit) ----
MT_TOL = {
    "float16": (2**-9, 2**-9, 0.99, 1e-1),
    "bfloat16": (2**-6, 2**-6, 0.99, 1e-0),
    "float32": (2**-10, 2**-16, 0.99, 1e-2),
}
MT_ULP = {"float16": 2**-10, "bfloat16": 2**-7, "float32": 2**-23}


def load(path):
    """Load a TTK npy dump; reinterpret a raw ``|V2`` void payload as bfloat16."""
    arr = np.load(path, allow_pickle=True)
    if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
        arr = arr.view(ml_dtypes.bfloat16)
    return arr


def dtype_name(arr):
    return str(arr.dtype).split(".")[-1].replace("'>", "")


def fp64_reference(predict, target):
    """Independent stable reference in float64 from the dumped inputs (no NPU op)."""
    p = predict.astype(np.float64)
    t = target.astype(np.float64)
    return np.maximum(p, 0.0) - p * t + np.log1p(np.exp(-np.abs(p)))


def stat_rel_err(npu, golden, dname):
    promote = np.promote_types(np.float32, np.promote_types(npu.dtype, golden.dtype))
    a = npu.astype(promote).ravel()
    g = golden.astype(promote).ravel()
    th = SRE_TH[dname]
    rel = np.abs(a - g) / (np.abs(g) + SRE_FLOOR)
    mask = np.isfinite(a) & np.isfinite(g)
    mere = float(np.mean(rel[mask]))
    mare = float(np.max(rel[mask]))
    return {
        "mere": mere,
        "mare": mare,
        "threshold": th,
        "mare_limit": SRE_MARE_RATIO * th,
        "pass": bool(mere < th and mare < SRE_MARE_RATIO * th),
    }


def mixed_tolerance(npu, golden, dname):
    rtol, atol, req_ratio, fixed = MT_TOL[dname]
    limit = max(fixed, 32 * MT_ULP[dname])
    a = npu.astype(np.float64).ravel()
    g = golden.astype(np.float64).ravel()
    abs_err = np.abs(a - g)
    matched = float(np.sum(abs_err <= atol + rtol * np.abs(g))) / a.size
    max_abs = float(np.max(abs_err))
    return {
        "matched_ratio": matched,
        "required_matched_ratio": req_ratio,
        "max_abs_error": max_abs,
        "max_abs_error_limit": limit,
        "rtol": rtol,
        "atol": atol,
        "pass": bool(matched >= req_ratio and max_abs <= limit),
    }


def main():
    dump = sys.argv[1] if len(sys.argv) > 1 else "."
    names = sorted(
        os.path.basename(f).split("_dyn_input_")[0]
        for f in glob.glob(os.path.join(dump, "*_dyn_input_0.npy"))
    )
    if not names:
        print("No TTK dumps (*_dyn_input_0.npy) found in %r" % dump)
        return 1

    rows = []
    for name in names:
        pre = os.path.join(dump, name)
        predict = load(pre + "_dyn_input_0.npy")
        target = load(pre + "_dyn_input_1.npy")
        golden = load(pre + "_golden_0.npy")
        npu = load(pre + "_dyn_output_0.npy")
        dname = dtype_name(npu)

        ref = fp64_reference(predict, target).ravel()
        g64 = golden.astype(np.float64).ravel()
        n64 = npu.astype(np.float64).ravel()
        rows.append(
            {
                "case": name.replace("SigmoidCrossEntropyWithLogits_", ""),
                "dtype": dname,
                "golden_vs_fp64_maxabs": float(np.max(np.abs(g64 - ref))),
                "npu_vs_fp64_maxabs": float(np.max(np.abs(n64 - ref))),
                "npu_vs_golden_maxabs": float(np.max(np.abs(n64 - g64))),
                "min_abs_golden": float(np.min(np.abs(g64))),
                "stat_rel_err": stat_rel_err(npu.ravel(), golden.ravel(), dname),
                "mixed_tolerance": mixed_tolerance(npu.ravel(), golden.ravel(), dname),
            }
        )

    header = "%-9s %-8s %11s %11s %11s %10s | %-4s %-4s" % (
        "case",
        "dtype",
        "gold~fp64",
        "npu~fp64",
        "npu~gold",
        "min|gold|",
        "SRE",
        "MT",
    )
    print(header)
    for r in rows:
        print(
            "%-9s %-8s %11.3e %11.3e %11.3e %10.2e | %-4s %-4s"
            % (
                r["case"],
                r["dtype"],
                r["golden_vs_fp64_maxabs"],
                r["npu_vs_fp64_maxabs"],
                r["npu_vs_golden_maxabs"],
                r["min_abs_golden"],
                "PASS" if r["stat_rel_err"]["pass"] else "FAIL",
                "PASS" if r["mixed_tolerance"]["pass"] else "FAIL",
            )
        )
    n_sre = sum(r["stat_rel_err"]["pass"] for r in rows)
    n_mt = sum(r["mixed_tolerance"]["pass"] for r in rows)
    print("\nBEFORE  stat_rel_err (community default): %d/%d PASS" % (n_sre, len(rows)))
    print("AFTER   mixed_tolerance (CANN contract):  %d/%d PASS" % (n_mt, len(rows)))
    print("\nJSON:\n" + json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
