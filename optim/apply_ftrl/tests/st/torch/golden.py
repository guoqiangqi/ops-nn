#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
apply_ftrl PyTorch ST — CPU golden 计算模块。

语义严格对齐 `ops-nn/optim/apply_ftrl/tests/assets/golden.py`（ttk Kernel 流程 golden）
与 `operators/apply_ftrl/docs/spec.yaml` math_semantics.formula（V1，无 l2_shrinkage；
accum/accum_new 直接取幂，不取 abs），保证 PyTorch ST 与 C++ ST 同一数值口径。

数值稳定性（spec.numerical_stability.internal_fp32_compute）：
    全 dtype（fp32/fp16/bf16）内部全程 float32 计算（对齐原 DAG T=float），
    fp16/bf16 输入先 Cast->fp32，末尾再 Cast 回原 dtype 输出（bf16 舍入用 torch）。

输入顺序（op_host/apply_ftrl_def.cpp）：var, accum, linear, grad, lr, l1, l2, lr_power
输出（in-place 写回 var/accum/linear）：[var_out, accum_out, linear_out]
"""

import numpy as np
import torch


def _to_f32_np(t: torch.Tensor) -> np.ndarray:
    """张量升 float32 numpy（fp16/bf16 -> fp32；fp32 保持）。"""
    return t.detach().cpu().to(torch.float32).numpy().astype(np.float32)


def _scalar_f32(t: torch.Tensor) -> np.float32:
    """0-D / size-1 标量张量取出为 float32 标量。"""
    return np.float32(float(t.detach().cpu().to(torch.float32).reshape(-1)[0]))


def _cast_back(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """fp32 numpy 结果按原 dtype 舍入回 torch 张量（bf16 用 torch 保证舍入正确）。"""
    return torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32))).to(dtype)


def apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    """
    FTRL-proximal (V1) 权重更新 golden，内部全程 float32，计算顺序严格对齐原 DAG。

    公式（逐元素）：
        accum_new       = accum + grad * grad
        index           = -lr_power
        accum_new_power = accum_new ** index
        accum_power     = accum ** index
        linear_new      = linear + grad - (accum_new_power - accum_power) * var / lr
        quadratic       = accum_new_power / lr + 2 * l2
        sign(linear_new)= (linear_new > 0) - (linear_new < 0)
        var_out         = (|linear_new| > l1) ? (sign*l1 - linear_new) / quadratic : 0
        accum_out       = accum_new
        linear_out      = linear_new

    输入/输出均为 CPU torch.Tensor，返回 [var_out, accum_out, linear_out]（原 dtype）。
    """
    out_dtype = var.dtype

    # 空 tensor（N=0）直接返回，不产生计算（spec boundary B2 / returns_empty）。
    if var.numel() == 0:
        return [
            var.detach().cpu().clone(),
            accum.detach().cpu().clone(),
            linear.detach().cpu().clone(),
        ]

    var_f = _to_f32_np(var)
    accum_f = _to_f32_np(accum)
    linear_f = _to_f32_np(linear)
    grad_f = _to_f32_np(grad)

    lr_f = _scalar_f32(lr)
    l1_f = _scalar_f32(l1)
    l2_f = _scalar_f32(l2)
    lrp_f = _scalar_f32(lr_power)

    # 1) grad^2 -> accum_new
    grad_sq = (grad_f * grad_f).astype(np.float32)
    accum_new = (accum_f + grad_sq).astype(np.float32)

    # 2) index = lr_power * (-1)
    index = (lrp_f * np.float32(-1.0)).astype(np.float32)

    # 3) 幂：直接对 accum_new / accum 取幂（不取 abs，对齐 DAG）
    accum_new_power = np.power(accum_new, index).astype(np.float32)
    accum_power = np.power(accum_f, index).astype(np.float32)

    # 4) linear_new = linear + grad - (accum_new_power - accum_power) * var / lr
    acc_sub = (accum_new_power - accum_power).astype(np.float32)
    acc_s_mul_var = (acc_sub * var_f).astype(np.float32)
    acc_s_mul_var_div_lr = (acc_s_mul_var / lr_f).astype(np.float32)
    grad_sub = (grad_f - acc_s_mul_var_div_lr).astype(np.float32)
    linear_new = (linear_f + grad_sub).astype(np.float32)

    # 5) sign(linear_new) = (linear_new > 0) - (linear_new < 0)（0 处取 0）
    sign_pos = (linear_new > np.float32(0.0)).astype(np.float32)
    sign_neg = (linear_new < np.float32(0.0)).astype(np.float32)
    sign_linear = (sign_pos - sign_neg).astype(np.float32)

    # 6) quadratic = accum_new_power / lr + 2 * l2
    acc_new_power_div = (accum_new_power / lr_f).astype(np.float32)
    quadratic = (acc_new_power_div + np.float32(2.0) * l2_f).astype(np.float32)

    # 7) var_out = (|linear_new| > l1) ? (sign*l1 - linear_new) / quadratic : 0（严格 >）
    x = (sign_linear * l1_f - linear_new).astype(np.float32)
    var_select_true = (x / quadratic).astype(np.float32)
    mask = np.abs(linear_new) > l1_f
    var_out = np.where(mask, var_select_true, np.float32(0.0)).astype(np.float32)

    return [
        _cast_back(var_out, out_dtype),
        _cast_back(accum_new, out_dtype),
        _cast_back(linear_new, out_dtype),
    ]


# ============================================================================
# Golden 正确性自测（不依赖 NPU）
# ============================================================================


def test_golden_correctness() -> bool:
    """用手算/独立参考验证 golden 数学正确性（fp32），并验证空 tensor 早退。"""
    all_passed = True

    # 用例 1：lr_power=0 => index=0 => accum^0=accum_new^0=1，幂退化路径。
    # accum_new = accum + grad^2; linear_new = linear + grad - (1-1)*var/lr = linear + grad
    # quadratic = 1/lr + 2*l2; |linear_new|>l1 ? (sign*l1 - linear_new)/quad : 0
    var = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float32)
    accum = torch.tensor([2.0, 4.0, 1.0, 9.0], dtype=torch.float32)
    linear = torch.tensor([0.3, -0.7, 0.05, 2.0], dtype=torch.float32)
    grad = torch.tensor([0.5, 0.5, -0.2, 1.0], dtype=torch.float32)
    lr = torch.tensor(0.5, dtype=torch.float32)
    l1 = torch.tensor(0.1, dtype=torch.float32)
    l2 = torch.tensor(0.01, dtype=torch.float32)
    lr_power = torch.tensor(0.0, dtype=torch.float32)

    var_o, accum_o, linear_o = apply_ftrl_golden(
        var, accum, linear, grad, lr, l1, l2, lr_power
    )

    # 独立 numpy fp64 参考（lr_power=0 退化，闭式）
    a = accum.numpy().astype(np.float64)
    g = grad.numpy().astype(np.float64)
    lin = linear.numpy().astype(np.float64)
    v = var.numpy().astype(np.float64)
    accum_new_ref = a + g * g
    linear_new_ref = lin + g - (1.0 - 1.0) * v / 0.5
    quad_ref = 1.0 / 0.5 + 2.0 * 0.01
    sign_ref = np.sign(linear_new_ref)
    var_ref = np.where(
        np.abs(linear_new_ref) > 0.1, (sign_ref * 0.1 - linear_new_ref) / quad_ref, 0.0
    )

    c1 = np.allclose(var_o.numpy(), var_ref, rtol=1e-5, atol=1e-6)
    c2 = np.allclose(accum_o.numpy(), accum_new_ref, rtol=1e-5, atol=1e-6)
    c3 = np.allclose(linear_o.numpy(), linear_new_ref, rtol=1e-5, atol=1e-6)
    print(
        f"  golden case1 (lr_power=0 退化): var={'PASS' if c1 else 'FAIL'}, "
        f"accum={'PASS' if c2 else 'FAIL'}, linear={'PASS' if c3 else 'FAIL'}"
    )
    all_passed = all_passed and c1 and c2 and c3

    # 用例 2：阈值分支 |linear_new|<=l1 -> var_out=0
    var2 = torch.tensor([1.0], dtype=torch.float32)
    accum2 = torch.tensor([1.0], dtype=torch.float32)
    linear2 = torch.tensor([0.0], dtype=torch.float32)  # linear_new 会很小
    grad2 = torch.tensor(
        [0.0], dtype=torch.float32
    )  # grad=0 -> accum_new=accum, power 差=0 -> linear_new=0
    lr2 = torch.tensor(1.0, dtype=torch.float32)
    l1_2 = torch.tensor(0.5, dtype=torch.float32)
    l2_2 = torch.tensor(0.0, dtype=torch.float32)
    lrp2 = torch.tensor(0.5, dtype=torch.float32)
    var2_o, _, lin2_o = apply_ftrl_golden(
        var2, accum2, linear2, grad2, lr2, l1_2, l2_2, lrp2
    )
    c4 = (float(lin2_o[0]) == 0.0) and (float(var2_o[0]) == 0.0)
    print(
        f"  golden case2 (阈值取 0 分支): {'PASS' if c4 else 'FAIL'} "
        f"(linear_new={float(lin2_o[0])}, var_out={float(var2_o[0])})"
    )
    all_passed = all_passed and c4

    # 用例 3：空 tensor 早退
    ev = torch.zeros((0,), dtype=torch.float32)
    r = apply_ftrl_golden(
        ev,
        ev.clone(),
        ev.clone(),
        ev.clone(),
        torch.tensor(1.0),
        torch.tensor(0.1),
        torch.tensor(0.0),
        torch.tensor(0.5),
    )
    c5 = all(x.numel() == 0 for x in r)
    print(f"  golden case3 (空 tensor 早退): {'PASS' if c5 else 'FAIL'}")
    all_passed = all_passed and c5

    return all_passed


if __name__ == "__main__":
    ok = test_golden_correctness()
    print(f"\nGolden 自测: {'PASS' if ok else 'FAIL'}")
    import sys

    sys.exit(0 if ok else 1)
