# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""精度比对模块 - fused_sgd

对标 CANN 浮点计算类算子精度验收社区标准（MERE/MARE Threshold 单标杆）。
判据（对齐 docs/TEST.md §4 / docs/spec.yaml numerical_tolerance.per_dtype）：

    通过标准：MERE < Threshold 且 MARE < 10 * Threshold

    | dtype    | Threshold |
    |----------|-----------|
    | float32  | 2^-13 ≈ 1.22e-4 |
    | float16  | 2^-10 ≈ 9.77e-4 |
    | bfloat16 | 2^-7  ≈ 7.81e-3 |

NaN/Inf 处理：golden 与 actual 在同一位置同为 NaN / 同号 Inf 视为一致（逐元素传播语义），
仅对有限元素参与 MERE/MARE 统计。
"""

import torch


# ============================================================================
# 浮点精度阈值（对齐 spec numerical_tolerance.per_dtype）
# ============================================================================

FLOAT_THRESHOLDS = {
    torch.float16: 2 ** (-10),       # ~0.000977
    torch.bfloat16: 2 ** (-7),       # ~0.00781
    torch.float32: 2 ** (-13),       # ~0.000122
    torch.float64: 2 ** (-13),
}


def _get_threshold(dtype: torch.dtype) -> float:
    return FLOAT_THRESHOLDS.get(dtype, 2 ** (-13))


# ============================================================================
# NaN / Inf 一致性检查
# ============================================================================

def _special_consistent(golden_f: torch.Tensor, actual_f: torch.Tensor):
    """返回 (special_ok, finite_mask)。

    special_ok: NaN 位置一致 且 Inf 位置同号一致
    finite_mask: 两侧均为有限值的位置（用于 MERE/MARE 统计）
    """
    g_nan = torch.isnan(golden_f)
    a_nan = torch.isnan(actual_f)
    nan_ok = torch.equal(g_nan, a_nan)

    g_inf = torch.isinf(golden_f)
    a_inf = torch.isinf(actual_f)
    inf_pos_ok = torch.equal(g_inf, a_inf)
    # 同号检查（仅在两侧都是 inf 的位置）
    both_inf = g_inf & a_inf
    sign_ok = True
    if both_inf.any():
        sign_ok = torch.equal(torch.sign(golden_f[both_inf]), torch.sign(actual_f[both_inf]))

    special_ok = bool(nan_ok and inf_pos_ok and sign_ok)
    finite_mask = torch.isfinite(golden_f) & torch.isfinite(actual_f)
    return special_ok, finite_mask


# ============================================================================
# 浮点比对：MERE/MARE Threshold
# ============================================================================

def _compare_float(golden: torch.Tensor, actual: torch.Tensor, tag: str = "") -> bool:
    golden_f = golden.flatten().float()
    actual_f = actual.flatten().float()

    if golden_f.numel() != actual_f.numel():
        print(f"    [{tag}] 元素数不一致: golden={golden_f.numel()} actual={actual_f.numel()}")
        return False

    special_ok, finite_mask = _special_consistent(golden_f, actual_f)
    if not special_ok:
        print(f"    [{tag}] NaN/Inf 位置或符号不一致")
        return False

    gf = golden_f[finite_mask]
    af = actual_f[finite_mask]
    if gf.numel() == 0:
        # 全为特殊值且已一致
        return True

    eps = torch.finfo(torch.float32).tiny
    relative_errors = (gf - af).abs() / (gf.abs() + eps)
    mere = relative_errors.mean().item()
    mare = relative_errors.max().item()

    threshold = _get_threshold(golden.dtype)
    mare_threshold = 10 * threshold

    mere_pass = mere < threshold
    mare_pass = mare < mare_threshold
    passed = mere_pass and mare_pass

    if not passed:
        print(f"    [{tag}] MERE: {mere:.6e} (阈值 {threshold:.6e}) {'PASS' if mere_pass else 'FAIL'}")
        print(f"    [{tag}] MARE: {mare:.6e} (阈值 {mare_threshold:.6e}) {'PASS' if mare_pass else 'FAIL'}")
        diff = (gf - af).abs()
        max_idx = diff.argmax().item()
        print(f"    [{tag}] 最大差异位置: golden={gf[max_idx].item():.6f} actual={af[max_idx].item():.6f}")

    return passed


# ============================================================================
# 单 tensor 统一入口
# ============================================================================

def compare_tensor(golden: torch.Tensor, actual: torch.Tensor, tag: str = "") -> bool:
    if golden.shape != actual.shape:
        print(f"    [{tag}] shape 不一致: golden={tuple(golden.shape)} actual={tuple(actual.shape)}")
        return False
    if golden.dtype.is_floating_point:
        return _compare_float(golden, actual, tag)
    return torch.equal(golden, actual)


# ============================================================================
# TensorList / 多输出比对入口
# ============================================================================

def compare_lists(golden_list, actual_list, name: str = "") -> bool:
    """比对两个 list[Tensor]（逐槽 MERE/MARE）。"""
    if len(golden_list) != len(actual_list):
        print(f"    [{name}] list 长度不一致: golden={len(golden_list)} actual={len(actual_list)}")
        return False
    all_ok = True
    for i, (g, a) in enumerate(zip(golden_list, actual_list)):
        ok = compare_tensor(g, a, tag=f"{name}[{i}]")
        all_ok = all_ok and ok
    return all_ok


def compare_outputs(golden_tuple, actual_tuple) -> bool:
    """比对 (params, grads, y) 三输出（每项为 list[Tensor]）。"""
    g_params, g_grads, g_y = golden_tuple
    a_params, a_grads, a_y = actual_tuple
    ok_p = compare_lists(g_params, a_params, "params")
    ok_g = compare_lists(g_grads, a_grads, "grads")
    ok_y = compare_lists(g_y, a_y, "y")
    return ok_p and ok_g and ok_y


# 兼容 add_example 样例调用名（单 tensor）
def compare_results(golden: torch.Tensor, actual: torch.Tensor) -> bool:
    return compare_tensor(golden, actual, tag="out")
