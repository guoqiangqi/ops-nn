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
# 精度比对 — bf16 浮点计算类社区标准（MERE/MARE，单标杆，spec.yaml §4.4 / numerical_tolerance）
#   Threshold = 2^-7 ≈ 7.813e-3 ; PASS: MERE < Threshold 且 MARE < 10×Threshold
#   MERE = mean(rel), MARE = max(rel)
#
# 近零 golden 鲁棒化（probe/PROBE_SUMMARY.md #3 + 本任务指引「对近零值用绝对容差」）：
#   对 |golden| < NEAR_ZERO 的元素，相对误差对微小绝对误差极敏感（分母趋零会虚高 MARE），
#   故这些元素改用绝对容差判定：|actual-golden| <= ATOL 视为命中（rel 记 0，不污染 MERE/MARE）。
#   非近零元素仍按标准相对误差 rel = |actual-golden| / (|golden| + 1e-7) 计入。
#   阈值按 bf16 精度刻度（O(1) 处 1 ulp ≈ 2^-7 ≈ 7.8e-3）放大到 fp16 框架的 ~8 倍。
# 三输出 var/accum/linear 均须通过。空 Tensor（0 元素）直接 PASS。
# 输出读取：kernel 输出为 bf16（2 字节/元素），用 ml_dtypes.bfloat16 解析后 cast 到 fp64 比对。
# ============================================================================

import sys

import numpy as np
import ml_dtypes

BF16 = ml_dtypes.bfloat16

THRESHOLD = 2.0 ** -7           # 7.813e-3
MERE_LIMIT = THRESHOLD
MARE_LIMIT = 10.0 * THRESHOLD
NEAR_ZERO = 2.0e-2              # 近零 golden 阈值（bf16，约 2~3 个 ulp@O(1) 量级以上）
ATOL = 2.0e-2                   # 近零元素绝对容差（bf16 末位舍入级别）


def metrics(actual_bf16_path, golden_fp32_path):
    actual = np.fromfile(actual_bf16_path, dtype=BF16).astype(np.float64)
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
    print(f"=== bf16 precision (MERE<{MERE_LIMIT:.3e}, MARE<{MARE_LIMIT:.3e}; "
          f"near-zero |g|<{NEAR_ZERO:.0e} use atol={ATOL:.0e}) ===")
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
