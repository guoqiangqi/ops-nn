#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""
l2_normalize iteration-2 integration smoke driver (cannsim).

Per case:
  1. generate a deterministic finite input (mixed magnitudes so the eps floor
     sqrt(max(x^2-sum, eps)) actually engages on part of the lanes);
  2. run the smoke binary (mainline kernels, direct-invoke <<<>>> under camodel);
  3. compare against the FP64 oracle golden (spec numpy_expr semantics evaluated
     in float64) with the per-dtype mixed tolerance + double gates:
       fp16: rtol = atol = 2^-9, matched_ratio >= 0.99, max_abs_error <= 0.1
       fp32: rtol = 2^-10, atol = 2^-16, matched_ratio >= 0.99, max_abs_error <= 0.01

Usage (cannsim env injected by run_smoke.sh):
  python3 scripts/run_smoke_all.py [--binary build/l2n_smoke] [--only SUBSTR]
"""

import argparse
import os
import subprocess
import sys
import zlib

import numpy as np

FP16_RTOL = 0.001953125  # 2^-9
FP16_ATOL = 0.001953125  # 2^-9
FP32_RTOL = 0.0009765625  # 2^-10
FP32_ATOL = 0.0000152587890625  # 2^-16
RATIO_GATE = 0.99
FP16_MAX_ABS_LIMIT = 0.1
FP32_MAX_ABS_LIMIT = 0.01

# ---------------------------------------------------------------------------
# Smoke matrix: every template gets >= 1 fp16 case and >= 1 fp32 case
# (task acceptance: 5 templates x >=1 case, incl. >= 1 fp32 case).
# ---------------------------------------------------------------------------
CASES = [
    # (name, template, dtype, shape, axis, eps)
    ("elewise_f16_multicore_tail", "elewise", "fp16", [5000], [], 1e-4),
    ("elewise_f32_multicore_tail", "elewise", "fp32", [5000], [], 1e-4),
    ("arfull_f16_pad2vl_multibatch", "ar_fullload", "fp16", [512, 100], [1], 1e-4),
    ("arfull_f32_pad2vl_multibatch", "ar_fullload", "fp32", [512, 100], [1], 1e-4),
    ("arsplit_f16_twochunk", "ar_split_d", "fp16", [4, 20000], [1], 1e-4),
    ("arsplit_f32_twochunk", "ar_split_d", "fp32", [4, 20000], [1], 1e-4),
    ("ara_f16_fullload", "ara_strided", "fp16", [4, 64, 128], [1], 1e-4),
    ("ara_f16_rowsplit", "ara_strided", "fp16", [2, 300, 64], [1], 1e-4),
    ("ara_f32_fullload", "ara_strided", "fp32", [4, 64, 128], [1], 1e-4),
    ("mseg_f16_bc4_arar", "multi_seg", "fp16", [2, 3, 4], [0, 2], 1e-4),
    ("mseg_f16_rar_ara", "multi_seg", "fp16", [2, 3, 4, 5], [0, 2], 1e-4),
    ("mseg_f32_bc4_arar", "multi_seg", "fp32", [2, 3, 4], [0, 2], 1e-4),
    ("mseg_f16_eps0", "multi_seg", "fp16", [2, 3, 4, 5], [1, 3], 0.0),
]


def gen_input(shape, dtype, seed):
    """Deterministic finite input: 70% moderate values, 30% sub-eps values so the
    eps floor path (sqrt(max(., eps))) engages, plus a few large values."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    moderate = rng.uniform(-2.0, 2.0, size=n)
    small = rng.uniform(-0.005, 0.005, size=n)  # |x|^2 < 1e-4 -> floor engages
    mask = rng.random(size=n) < 0.3
    data = np.where(mask, small, moderate)
    # sprinkle a few larger magnitudes (finite, fp16-safe: |x| <= 10 -> x^2 <= 100)
    idx = rng.integers(0, n, size=max(1, n // 64))
    data[idx] = rng.choice([-10.0, 10.0], size=len(idx))
    arr = data.astype(np.float16 if dtype == "fp16" else np.float32).reshape(shape)
    return arr


def golden_f64(x, axis, eps):
    """FP64 oracle (spec numpy_expr semantics evaluated in float64)."""
    x64 = x.astype(np.float64)
    axes = tuple(axis)
    square = x64 * x64
    if len(axes) > 0:
        square_sum = np.sum(square, axis=axes, keepdims=True)
    else:
        square_sum = square  # empty axis: s = x^2, no reduction
    denominator = np.sqrt(np.maximum(square_sum, np.float64(eps)))
    return x64 / denominator


def stable_seed(name):
    """Process-independent seed (Python hash() is randomized per process)."""
    return zlib.crc32(name.encode("utf-8"))


def run_case(binary, workdir, case):
    name, tmpl, dtype, shape, axis, eps = case
    np_dt = np.float16 if dtype == "fp16" else np.float32
    x = gen_input(shape, dtype, seed=stable_seed(name))
    input_path = os.path.join(workdir, name + ".input.bin")
    output_path = os.path.join(workdir, name + ".output.bin")
    x.tofile(input_path)

    env = os.environ.copy()
    env["L2N_TMPL"] = tmpl
    env["L2N_DTYPE"] = dtype
    env["L2N_SHAPE"] = ",".join(str(d) for d in shape)
    env["L2N_AXIS"] = ",".join(str(a) for a in axis)
    env["L2N_EPS"] = repr(eps)
    env["L2N_INPUT"] = input_path
    env["L2N_OUTPUT"] = output_path

    proc = subprocess.run(
        [binary], env=env, capture_output=True, text=True, timeout=3600
    )
    # exit 134 (SIGABRT) is a known camodel teardown artifact; the output file
    # being on disk is the acceptance criterion (probe run.sh precedent).
    if proc.returncode not in (0, 134):
        return {
            "status": "RUN_FAIL",
            "detail": "exit=%d stderr:%s" % (proc.returncode, proc.stderr[-200:]),
        }
    if not os.path.exists(output_path):
        return {
            "status": "RUN_FAIL",
            "detail": "exit=%d but no output file" % proc.returncode,
        }

    actual = np.fromfile(output_path, dtype=np_dt).astype(np.float64)
    golden = golden_f64(x, axis, eps).reshape(-1)
    if actual.size != golden.size:
        return {
            "status": "FAIL",
            "detail": "size mismatch out=%d golden=%d" % (actual.size, golden.size),
        }

    if dtype == "fp16":
        rtol, atol, max_abs = FP16_RTOL, FP16_ATOL, FP16_MAX_ABS_LIMIT
    else:
        rtol, atol, max_abs = FP32_RTOL, FP32_ATOL, FP32_MAX_ABS_LIMIT
    err = np.abs(actual - golden)
    tol = atol + rtol * np.abs(golden)
    matched = float(np.count_nonzero(err <= tol)) / golden.size
    max_abs_err = float(err.max())
    ok = (matched >= RATIO_GATE) and (max_abs_err <= max_abs)
    return {
        "status": "PASS" if ok else "FAIL",
        "matched_ratio": matched,
        "max_abs_error": max_abs_err,
        "detail": "ratio=%.6f maxAbs=%.3e (gates ratio>=%.2f maxAbs<=%g)"
        % (matched, max_abs_err, RATIO_GATE, max_abs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/l2n_smoke")
    ap.add_argument("--workdir", default="build/smoke_io")
    ap.add_argument(
        "--only", default="", help="run only cases whose name contains SUBSTR"
    )
    args = ap.parse_args()

    binary = os.path.abspath(args.binary)
    if not os.path.exists(binary):
        print("[ERROR] binary not found: %s (build first, see run_smoke.sh)" % binary)
        return 1
    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)

    results = []
    for case in CASES:
        if args.only and args.only not in case[0]:
            continue
        name, tmpl, dtype, shape, axis, eps = case
        print(
            "[run ] %-28s tmpl=%-12s dtype=%s shape=%s axis=%s eps=%g"
            % (name, tmpl, dtype, shape, axis, eps)
        )
        res = run_case(binary, workdir, case)
        res["name"] = name
        results.append(res)
        print("       -> %s: %s" % (res["status"], res["detail"]))

    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_err = sum(1 for r in results if r["status"] == "RUN_FAIL")
    print("")
    print("=" * 76)
    print(
        "l2_normalize iteration-2 integration smoke (cannsim): %d cases" % len(results)
    )
    print("  PASS=%d  FAIL=%d  RUN_FAIL=%d" % (n_pass, n_fail, n_err))
    if results:
        print(
            "  max_abs_error : %s"
            % ", ".join("%.3e" % r.get("max_abs_error", float("nan")) for r in results)
        )
        print(
            "  matched_ratio : %s"
            % ", ".join("%.6f" % r.get("matched_ratio", float("nan")) for r in results)
        )
    print("=" * 76)
    return 0 if (n_fail == 0 and n_err == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
