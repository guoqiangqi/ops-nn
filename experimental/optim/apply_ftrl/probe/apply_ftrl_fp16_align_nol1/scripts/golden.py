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
# ApplyFtrl CPU golden（对标 canndev apply_ftrl_d.py / spec.yaml math_semantics）
#
# 逐元素（RHS 为更新前值；var 的更新用更新后的 linear=linear_t）：
#   accum_new = accum + grad*grad
#   accum_new_pow = accum_new ** (-lr_power)        # _pow = exp(-lr_power*ln(a))
#   accum_pow     = accum ** (-lr_power)
#   linear_t  = linear + grad - ((accum_new_pow - accum_pow)/lr)*var
#   quadratic = accum_new_pow/lr + 2*l2
#   x_res     = sign(linear_t)*l1 - linear_t
#   var       = where(|linear_t| > l1, x_res/quadratic, 0)
#   accum=accum_new ; linear=linear_t
#
# HAS_L1=0 快路化简（l1=0）：x_res=-linear_t、gate 恒真（linear_t=0 时 -0/q=0）
#   => var = -linear_t / quadratic 对全元素成立。
# ============================================================================

import numpy as np


def ftrl_general(var, accum, linear, grad, lr, l1, l2, lr_power):
    """通用路径（含 sign + 软阈值 + gate），用 fp64 计算。返回 (var, accum, linear)。"""
    var = var.astype(np.float64)
    accum = accum.astype(np.float64)
    linear = linear.astype(np.float64)
    grad = grad.astype(np.float64)
    lr = np.float64(lr)
    l1 = np.float64(l1)
    l2 = np.float64(l2)
    lr_power = np.float64(lr_power)

    accum_new = accum + grad * grad
    neg_p = -lr_power
    # _pow = exp(index*ln(data))，与 canndev / kernel 一致（base>0）。
    accum_new_pow = np.exp(neg_p * np.log(accum_new))
    accum_pow = np.exp(neg_p * np.log(accum))

    linear_t = linear + grad - ((accum_new_pow - accum_pow) / lr) * var
    quadratic = accum_new_pow / lr + 2.0 * l2

    x_res = np.sign(linear_t) * l1 - linear_t
    var_out = np.where(np.abs(linear_t) > l1, x_res / quadratic, np.zeros_like(linear_t))
    return var_out, accum_new, linear_t


def ftrl_fastpath(var, accum, linear, grad, lr, l1, l2, lr_power):
    """HAS_L1=0 快路（var=-linear_t/quadratic），用 fp64 计算。l1 仅占位（应为 0）。"""
    var = var.astype(np.float64)
    accum = accum.astype(np.float64)
    linear = linear.astype(np.float64)
    grad = grad.astype(np.float64)
    lr = np.float64(lr)
    l2 = np.float64(l2)
    lr_power = np.float64(lr_power)

    accum_new = accum + grad * grad
    neg_p = -lr_power
    accum_new_pow = np.exp(neg_p * np.log(accum_new))
    accum_pow = np.exp(neg_p * np.log(accum))

    linear_t = linear + grad - ((accum_new_pow - accum_pow) / lr) * var
    quadratic = accum_new_pow / lr + 2.0 * l2

    var_out = -linear_t / quadratic
    return var_out, accum_new, linear_t
