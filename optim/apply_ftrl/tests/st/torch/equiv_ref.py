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
apply_ftrl —— 第二个「数学等价的 fp32 参考实现」（等价类基线，evidence reference）。

用途（对齐 iter1-acceptance-report.md §3 CP① 方案①的等价类论证方法学）：
    重点场景 fp32(index=+10) 及同族 fp32 灾难性抵消/半精度饱和边界，属 **fp32 数值病态的
    等价类固有离散** —— 任意两条数学等价的 fp32 实现在该域也会互比失配。为把这一判断
    **数据驱动、可举证**，本模块提供与 `golden.py` 数学等价、但**幂用 exp(idx·log(x)) 代替
    powf** 的第二实现。二者仅在病态域因 fp32 舍入路径不同而离散，well-conditioned 域完全一致。

    验收逻辑（compare/test 使用）：仅当 RegBase-NPU 落在「golden(powf) 与本实现(explog) 互比」
    所界定的等价类离散带内，才判 equivalent_pass(EQUIV)；NPU 若比等价类基线更差，则 FAIL。

约束（改写铁律）：本模块是**额外的独立参考**，不替换、不修改 `golden.py` 的主语义，
    不改任何容差数值；仅为等价类证据服务。
"""

import numpy as np
import torch


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).numpy().astype(np.float32)


def _s(t: torch.Tensor) -> np.float32:
    return np.float32(float(t.detach().cpu().to(torch.float32).reshape(-1)[0]))


def apply_ftrl_golden_equiv(var, accum, linear, grad, lr, l1, l2, lr_power):
    """
    与 golden.py 数学等价的第二 fp32 实现（powf -> exp(idx*log(x))）。
    计算顺序、内部 fp32 逐步 astype 与主 golden 一致，仅幂算子不同。
    accum/accum_new 在本算子数据域恒 > 0（accum>0 且 grad^2>=0），故 log 合法。
    返回 [var_out, accum_out, linear_out]（原 dtype）。
    """
    od = var.dtype
    if var.numel() == 0:
        return [
            var.detach().cpu().clone(),
            accum.detach().cpu().clone(),
            linear.detach().cpu().clone(),
        ]

    vf, af, lf, gf = _f32(var), _f32(accum), _f32(linear), _f32(grad)
    lr_f, l1_f, l2_f, lrp = _s(lr), _s(l1), _s(l2), _s(lr_power)

    accum_new = (af + (gf * gf).astype(np.float32)).astype(np.float32)
    index = (lrp * np.float32(-1.0)).astype(np.float32)

    def powe(x):
        # exp(index * log(x))，与 np.power(x, index) 数学等价，fp32 舍入路径不同
        return np.exp((index * np.log(x.astype(np.float32))).astype(np.float32)).astype(
            np.float32
        )

    anp = powe(accum_new)
    ap = powe(af)
    acc_sub = (anp - ap).astype(np.float32)
    acc_s_mul_var = (acc_sub * vf).astype(np.float32)
    acc_s_mul_var_div_lr = (acc_s_mul_var / lr_f).astype(np.float32)
    grad_sub = (gf - acc_s_mul_var_div_lr).astype(np.float32)
    linear_new = (lf + grad_sub).astype(np.float32)

    sign_pos = (linear_new > np.float32(0.0)).astype(np.float32)
    sign_neg = (linear_new < np.float32(0.0)).astype(np.float32)
    sign_linear = (sign_pos - sign_neg).astype(np.float32)

    acc_new_power_div = (anp / lr_f).astype(np.float32)
    quadratic = (acc_new_power_div + np.float32(2.0) * l2_f).astype(np.float32)

    x = (sign_linear * l1_f - linear_new).astype(np.float32)
    var_select_true = (x / quadratic).astype(np.float32)
    mask = np.abs(linear_new) > l1_f
    var_out = np.where(mask, var_select_true, np.float32(0.0)).astype(np.float32)

    def cast(a):
        return torch.from_numpy(np.ascontiguousarray(a.astype(np.float32))).to(od)

    return [cast(var_out), cast(accum_new), cast(linear_new)]


def _selftest() -> bool:
    """well-conditioned 域：第二实现应与主 golden 完全一致（证明其为合法等价实现）。"""
    from golden import apply_ftrl_golden

    torch.manual_seed(0)
    var = torch.rand(64) * 2 - 1
    accum = torch.rand(64) * 0.999 + 0.001
    linear = torch.rand(64) * 2 - 1
    grad = torch.rand(64) * 2 - 1
    lr = torch.tensor(0.5)
    l1 = torch.tensor(0.1)
    l2 = torch.tensor(0.1)
    lr_power = torch.tensor(-0.5)
    g1 = apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power)
    g2 = apply_ftrl_golden_equiv(var, accum, linear, grad, lr, l1, l2, lr_power)
    ok = True
    for a, b in zip(g1, g2):
        ok &= torch.isclose(a.float(), b.float(), rtol=1e-4, atol=1e-5).all().item()
    print(
        f"equiv_ref.py 自测 (well-conditioned 域两实现一致): {'PASS' if ok else 'FAIL'}"
    )
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if _selftest() else 1)
