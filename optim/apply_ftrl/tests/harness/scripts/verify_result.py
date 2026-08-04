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
# Result verification — ApplyFtrl kernel-direct ST harness (per-case × per-dtype).
# ----------------------------------------------------------------------------
#   Usage:  python3 verify_result.py <case_id> <fp32|fp16|bf16>
#
#   Compares NPU outputs (var_out / accum_out / linear_out) against CPU golden with:
#     * per-dtype max_relative tolerance on FINITE elements (spec numerical_tolerance):
#         bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4
#     * pointwise NaN / +-Inf classification for degenerate cases (lr=0, accum=0,
#       grad NaN/Inf): golden NaN <-> output NaN ; golden +-Inf <-> output same-sign Inf.
#   All three writeback tensors must pass for the case×dtype to PASS.
#
#   The empty-tensor case ([0]) has no writeback to compare and is a structural pass
#   (handled by run.sh which does not invoke this script for the empty case).
# ============================================================================

import sys
import numpy as np
import ml_dtypes

DT_MAP = {
    "fp32": np.float32,
    "fp16": np.float16,
    "bf16": ml_dtypes.bfloat16,
}
TOL = {
    "fp32": 1.3e-4,
    "fp16": 9.8e-4,
    "bf16": 7.8e-3,
}

TENSORS = ["var_out", "accum_out", "linear_out"]


def check_one(name, out_path, gold_path, np_dtype, tol):
    output = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)
    golden = np.fromfile(gold_path, dtype=np_dtype).astype(np.float64)

    if output.shape != golden.shape:
        print(
            f"[FAIL] {name}: shape mismatch output {output.shape} vs golden {golden.shape}"
        )
        return False
    if output.size == 0:
        print(f"[PASS] {name}: empty tensor (0 elements)")
        return True

    g_nan = np.isnan(golden)
    o_nan = np.isnan(output)
    g_pinf = np.isposinf(golden)
    o_pinf = np.isposinf(output)
    g_ninf = np.isneginf(golden)
    o_ninf = np.isneginf(output)

    # Special-value classification (must match pointwise, do not enter rel-err).
    nan_mismatch = int(np.sum(g_nan != o_nan))
    pinf_mismatch = int(np.sum(g_pinf != o_pinf))
    ninf_mismatch = int(np.sum(g_ninf != o_ninf))
    special_mismatch = nan_mismatch + pinf_mismatch + ninf_mismatch

    # Finite elements: max_relative with abs floor (matches probe semantics).
    finite = np.isfinite(golden) & np.isfinite(output)
    n_fin = int(np.sum(finite))
    if n_fin > 0:
        o = output[finite]
        g = golden[finite]
        abs_err = np.abs(o - g)
        denom = np.maximum(np.abs(g), 1.0)
        rel_err = abs_err / denom
        max_rel = float(rel_err.max())
        max_abs = float(abs_err.max())
        n_fail = int(np.sum(abs_err > (tol + tol * np.abs(g))))
        num_ok = n_fail == 0
    else:
        max_rel = 0.0
        max_abs = 0.0
        n_fail = 0
        num_ok = True

    ok = num_ok and (special_mismatch == 0)
    status = "PASS" if ok else "FAIL"
    n_special = int(np.sum(g_nan | g_pinf | g_ninf))
    print(
        f"[{status}] {name}: max_rel={max_rel:.3e} max_abs={max_abs:.3e} tol={tol:.1e} "
        f"finite={n_fin} special={n_special} num_fail={n_fail} "
        f"nan_mm={nan_mismatch} pinf_mm={pinf_mismatch} ninf_mm={ninf_mismatch}"
    )
    if not ok and n_fin > 0 and not num_ok:
        worst = np.argsort(-abs_err)[:6]
        print(f"       worst golden={g[worst].tolist()}")
        print(f"       worst output={o[worst].tolist()}")
    return ok


def main():
    if len(sys.argv) < 3 or sys.argv[2] not in DT_MAP:
        print("Usage: python3 verify_result.py <case_id> <fp32|fp16|bf16>")
        sys.exit(2)
    case_id = sys.argv[1]
    dt_name = sys.argv[2]
    np_dtype = DT_MAP[dt_name]
    tol = TOL[dt_name]

    print(f"=== ST verify: case={case_id} dtype={dt_name} tol={tol:.1e} ===")
    all_ok = True
    for t in TENSORS:
        ok = check_one(t, f"output/{t}.bin", f"output/golden_{t}.bin", np_dtype, tol)
        all_ok = all_ok and ok

    if all_ok:
        print(
            f"[PASS] {case_id}/{dt_name}: all 3 writeback tensors within tol {tol:.1e}"
        )
        sys.exit(0)
    else:
        print(f"[FAIL] {case_id}/{dt_name}: one or more tensors exceed tol {tol:.1e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
