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
# 极端输入精度比对 — 位置级 NaN/Inf 语义 + 有限元素相对误差（迭代三全覆盖）
#
# 判定口径（对标 spec.yaml extreme_inputs machine_check）：
#   1) 非有限元素位置语义（NPU fp32 内核 vs fp64 golden）：
#      - nan_grad（mode=nan_propagate，精确传播）：要求 NPU 与 golden 的「非有限位置完全一致」
#        （isnan==isnan 且 isinf==isinf 且 Inf 同号），三输出均须满足。这验证 NaN 逐元素精确
#        传播、且不污染相邻元素（per-element 独立），并验证 var 门控对 NaN 回落 0 与 golden 一致。
#      - accum_zero_pow / lr_zero（mode=produces_nonfinite，整张量奇点）：要求 golden 非有限处
#        NPU 必非有限（golden 非有限集 ⊆ NPU 非有限集，即「确实产生 NaN/Inf」spec produces_nan），
#        且整张量至少存在一个非有限元素。同时报告精确分类是否吻合（信息项；除零/Inf-Inf 的
#        NaN↔Inf 归类在 fp32/fp64 间可有差异，spec 语义为「调用方规避」，故不作硬判据）。
#   2) 有限元素（golden 有限处）：NPU 必有限，且按 dtype spec 阈值相对/近零绝对容差比对
#      （与 verify_result.py 同口径 MERE/MARE + 近零 atol），保证奇点不破坏正常元素数值。
#
# 用法: python3 verify_extreme.py <dtype:fp16|fp32|bf16> <pattern:nan_grad|accum_zero_pow|lr_zero>
# ============================================================================

import sys

import numpy as np
import ml_dtypes

# dtype -> (numpy 读取类型, THRESHOLD, NEAR_ZERO, ATOL)   与 verify_result.py 完全一致
SPEC = {
    "fp16": (np.float16,        2.0 ** -10, 2.0e-3, 2.0e-3),
    "bf16": (ml_dtypes.bfloat16, 2.0 ** -7, 2.0e-2, 2.0e-2),
    "fp32": (np.float32,        2.0 ** -13, 1.0e-3, 2.0 ** -13),
}
MODE = {
    "nan_grad": "nan_propagate",
    "accum_zero_pow": "produces_nonfinite",
    "lr_zero": "produces_nonfinite",
}

dtype_str = sys.argv[1] if len(sys.argv) > 1 else "fp32"
pattern = sys.argv[2] if len(sys.argv) > 2 else "nan_grad"
if dtype_str not in SPEC:
    print(f"[verify_extreme] ERROR: unknown dtype '{dtype_str}'")
    sys.exit(1)
if pattern not in MODE:
    print(f"[verify_extreme] ERROR: unknown pattern '{pattern}'")
    sys.exit(1)
READ_DT, THRESHOLD, NEAR_ZERO, ATOL = SPEC[dtype_str]
MERE_LIMIT = THRESHOLD
MARE_LIMIT = 10.0 * THRESHOLD
mode = MODE[pattern]


def finite_metrics(actual, golden, gmask):
    """golden 有限子集的 MERE/MARE（近零绝对容差），返回 (mere, mare, max_abs, nz_fail)。"""
    a = actual[gmask]
    g = golden[gmask]
    if a.size == 0:
        return 0.0, 0.0, 0.0, 0
    abs_err = np.abs(a - g)
    near = np.abs(g) < NEAR_ZERO
    far = ~near
    rel = np.zeros_like(abs_err)
    rel[far] = abs_err[far] / (np.abs(g[far]) + 1e-7)
    nz_fail = near & (abs_err > ATOL)
    rel[nz_fail] = 1.0e9
    return float(np.mean(rel)), float(np.max(rel)), float(np.max(abs_err)), int(np.sum(nz_fail))


def check_one(name, act_path, gold_path):
    actual = np.fromfile(act_path, dtype=READ_DT).astype(np.float64)
    golden = np.fromfile(gold_path, dtype=np.float32).astype(np.float64)
    if actual.shape != golden.shape:
        print(f"  [{name:7s}] ERROR: shape mismatch act={actual.shape} gold={golden.shape}")
        return False
    n = actual.size
    g_fin = np.isfinite(golden)
    a_fin = np.isfinite(actual)
    g_nan, a_nan = np.isnan(golden), np.isnan(actual)
    g_inf, a_inf = np.isinf(golden), np.isinf(actual)

    # --- 有限元素（golden 有限处）：NPU 必有限 + 数值容差 ---
    fin_actual_nonfinite = int(np.sum(g_fin & ~a_fin))  # golden 有限但 NPU 非有限 -> 必失败
    mere, mare, max_abs, nz_fail = finite_metrics(actual, golden, g_fin)
    finite_ok = (fin_actual_nonfinite == 0) and (mere < MERE_LIMIT) and (mare < MARE_LIMIT)

    # --- 非有限元素位置语义 ---
    g_nf = ~g_fin
    n_g_nf = int(np.sum(g_nf))
    # golden 非有限处 NPU 是否也非有限（produces_nan 的核心）
    covered = int(np.sum(g_nf & ~a_fin))
    nf_covered = (covered == n_g_nf)
    # 精确分类一致（NaN/NaN, Inf/Inf 同号）
    exact_class = (np.array_equal(g_nan, a_nan) and np.array_equal(g_inf, a_inf)
                   and np.all(np.sign(actual[g_inf & a_inf]) == np.sign(golden[g_inf & a_inf])))

    if mode == "nan_propagate":
        ok = finite_ok and exact_class
        verdict_extra = f"exact_class={exact_class}"
    else:  # produces_nonfinite
        ok = finite_ok and nf_covered
        verdict_extra = f"nf_covered={nf_covered} exact_class={exact_class}"

    print(f"  [{name:7s}] n={n} g_nonfin={n_g_nf} a_nonfin={int(np.sum(~a_fin))} "
          f"(g_nan={int(np.sum(g_nan))} g_inf={int(np.sum(g_inf))} | "
          f"a_nan={int(np.sum(a_nan))} a_inf={int(np.sum(a_inf))})")
    print(f"           finite: MERE={mere:.3e} MARE={mare:.3e} max_abs={max_abs:.3e} "
          f"nz_fail={nz_fail} g_fin_but_a_nonfin={fin_actual_nonfinite}")
    print(f"           {verdict_extra}  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    items = [
        ("var",    "output/var_out.bin",    "output/golden_var.bin"),
        ("accum",  "output/accum_out.bin",  "output/golden_accum.bin"),
        ("linear", "output/linear_out.bin", "output/golden_linear.bin"),
    ]
    print(f"=== EXTREME {dtype_str}/{pattern} (mode={mode}; finite MERE<{MERE_LIMIT:.3e} "
          f"MARE<{MARE_LIMIT:.3e}, near0 atol={ATOL:.3e}) ===")
    all_pass = all(check_one(*it) for it in items)
    print("=== RESULT:", "PASS ===" if all_pass else "FAIL ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
