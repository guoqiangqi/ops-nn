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
# 精度比对 — 浮点计算类社区标准（MERE/MARE，单标杆，spec.yaml numerical_tolerance）
#   按 dtype 取 Threshold（=对应 spec rtol/atol）；PASS: MERE < Threshold 且 MARE < 10×Threshold
#   MERE = mean(rel), MARE = max(rel)
#     fp16 : 2^-10 ≈ 9.766e-4   near0=2e-3   atol=2e-3
#     bf16 : 2^-7  ≈ 7.813e-3   near0=2e-2   atol=2e-2
#     fp32 : 2^-13 ≈ 1.221e-4   near0=1e-3   atol=1.221e-4
#
# 近零 golden 鲁棒化（probe/PROBE_SUMMARY.md #3/#5 + 本任务指引「对近零值用绝对容差」）：
#   对 |golden| < NEAR_ZERO 的元素，相对误差对微小绝对误差极敏感（分母趋零会虚高 MARE），
#   故这些元素改用绝对容差判定：|actual-golden| <= ATOL 视为命中（rel 记 0，不污染 MERE/MARE）；
#   超出 ATOL 才记越界触发 FAIL。非近零元素仍按标准相对误差 rel=|actual-golden|/(|golden|+1e-7) 计入。
#   bf16 的 NEAR_ZERO/ATOL 按 bf16 精度刻度（O(1) 处 1 ulp ≈ 2^-7）放大到 fp16 框架的 ~8 倍。
# 三输出 var/accum/linear 均须通过。空 Tensor（0 元素）直接 PASS。
#
# 用法: python3 verify_result.py <dtype:fp16|fp32|bf16>
#   输出读取按目标 dtype 解析（fp16: np.float16, fp32: np.float32, bf16: ml_dtypes.bfloat16）。
# ============================================================================

import sys

import numpy as np
import ml_dtypes

# dtype -> (numpy 读取类型, THRESHOLD, NEAR_ZERO, ATOL)
SPEC = {
    "fp16": (np.float16,        2.0 ** -10, 2.0e-3, 2.0e-3),
    "bf16": (ml_dtypes.bfloat16, 2.0 ** -7, 2.0e-2, 2.0e-2),
    "fp32": (np.float32,        2.0 ** -13, 1.0e-3, 2.0 ** -13),
}

dtype_str = sys.argv[1] if len(sys.argv) > 1 else "fp16"
if dtype_str not in SPEC:
    print(f"[verify] ERROR: unknown dtype '{dtype_str}' (expect fp16|fp32|bf16)")
    sys.exit(1)
READ_DT, THRESHOLD, NEAR_ZERO, ATOL = SPEC[dtype_str]
MERE_LIMIT = THRESHOLD
MARE_LIMIT = 10.0 * THRESHOLD


def metrics(actual_path, golden_fp32_path):
    actual = np.fromfile(actual_path, dtype=READ_DT).astype(np.float64)
    golden = np.fromfile(golden_fp32_path, dtype=np.float32).astype(np.float64)
    if actual.shape != golden.shape:
        return None
    n = actual.size
    if n == 0:
        return {"empty": True}
    abs_err = np.abs(actual - golden)
    near = np.abs(golden) < NEAR_ZERO
    far = ~near
    rel = np.zeros_like(abs_err)
    rel[far] = abs_err[far] / (np.abs(golden[far]) + 1e-7)
    # 近零元素：绝对容差内记 rel=0；超出则记为越界（大值）以触发 FAIL。
    nz_fail = near & (abs_err > ATOL)
    rel[nz_fail] = 1.0e9
    mere = float(np.mean(rel))
    mare = float(np.max(rel))
    return {
        "empty": False,
        "mere": mere,
        "mare": mare,
        "n": int(n),
        "near_zero": int(np.sum(near)),
        "nz_fail": int(np.sum(nz_fail)),
        "max_abs": float(np.max(abs_err)),
    }


def main():
    items = [
        ("var",    "output/var_out.bin",    "output/golden_var.bin"),
        ("accum",  "output/accum_out.bin",  "output/golden_accum.bin"),
        ("linear", "output/linear_out.bin", "output/golden_linear.bin"),
    ]
    all_pass = True
    print(f"=== {dtype_str} precision (MERE<{MERE_LIMIT:.3e}, MARE<{MARE_LIMIT:.3e}; "
          f"near-zero |g|<{NEAR_ZERO:.0e} use atol={ATOL:.3e}) ===")
    for name, act, gold in items:
        m = metrics(act, gold)
        if m is None:
            print(f"  [{name:7s}] ERROR: shape mismatch")
            all_pass = False
            continue
        if m["empty"]:
            print(f"  [{name:7s}] empty tensor (0 elem) -> PASS")
            continue
        ok = (m["mere"] < MERE_LIMIT) and (m["mare"] < MARE_LIMIT)
        all_pass &= ok
        print(f"  [{name:7s}] MERE={m['mere']:.3e}  MARE={m['mare']:.3e}  "
              f"max_abs={m['max_abs']:.3e}  near0={m['near_zero']}/{m['n']} "
              f"nz_fail={m['nz_fail']}  -> {'PASS' if ok else 'FAIL'}")

    print("=== RESULT:", "PASS ===" if all_pass else "FAIL ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
