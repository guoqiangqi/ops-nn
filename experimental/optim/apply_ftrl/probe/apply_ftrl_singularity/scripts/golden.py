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
# FTRL 奇点 golden —— 精确复刻主线 kernel 的 fp32 算子链（IEEE 语义）。
#
# 关键点：主线 kernel 的幂用 _pow = exp(-lr_power * ln(x))（对标 canndev
# apply_ftrl_d.py 的 _pow=vexp(vmul(vlog,index))），不是 numpy 的 x**(-lr_power)。
# 在奇点处两者通常一致，但本 golden 用 exp/ln 形式以逐位匹配 kernel 的 Inf/NaN 流。
#
# 同时复刻 HAS_L1 路径的 sign-select + gate 分支语义（kernel 用 CompareScalar：
#   sign 选择: linear_t >= 0 ? posVal(l1-linear_t) : negVal(-l1-linear_t)
#   gate:      |linear_t| > l1 ? var_true : 0
# 对 NaN/Inf：IEEE/NPU 下所有比较返回 false，与 kernel CompareScalar 一致。
#
# host 侧标量 invLr = 1/lr（lr=0 -> +inf），与 kernel Init 的 invLr_ 一致。
# ============================================================================

import numpy as np


def compute_golden_fp32(var, accum, linear, grad, lr, l1, l2, lr_power):
    """复刻主线 kernel 的 fp32 内算链。所有输入按 fp32 读入，全程 fp32。

    Returns: (var_out, accum_out, linear_out) 均为 fp32 ndarray。
    """
    f32 = np.float32
    var = var.astype(np.float32)
    accum = accum.astype(np.float32)
    linear = linear.astype(np.float32)
    grad = grad.astype(np.float32)

    # host-like 标量派生量（与 kernel Init 完全一致）
    lr_s = f32(lr)
    l1_s = f32(l1)
    l2_s = f32(l2)
    lr_power_s = f32(lr_power)
    inv_lr = f32(1.0) / lr_s              # lr=0 -> +inf
    neg_lr_power = f32(-1.0) * lr_power_s
    two_l2 = f32(2.0) * l2_s

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # S1: accum_new = accum + grad*grad
        accum_new = accum + grad * grad

        # S2/S3: pow = exp(neg_lr_power * ln(x))
        pow_new = np.exp(np.log(accum_new) * neg_lr_power).astype(np.float32)
        pow_old = np.exp(np.log(accum) * neg_lr_power).astype(np.float32)

        # S4: d = (pow_new - pow_old) * inv_lr
        d = (pow_new - pow_old) * inv_lr

        # S5: linear_t = linear + grad - d*var
        linear_t = (linear + grad - d * var).astype(np.float32)

        # S6: quadratic = pow_new * inv_lr + 2*l2
        quadratic = (pow_new * inv_lr + two_l2).astype(np.float32)

        # S7-S9: HAS_L1 path (sign-select + gate), 复刻 kernel CompareScalar 语义
        pos_val = (l1_s - linear_t).astype(np.float32)        # l1 - linear_t
        neg_val = (pos_val - f32(2.0) * l1_s).astype(np.float32)  # -l1 - linear_t
        mask_ge = (linear_t >= f32(0.0))                       # NaN -> False
        x_res = np.where(mask_ge, pos_val, neg_val).astype(np.float32)
        var_true = (x_res / quadratic).astype(np.float32)
        gate = (np.abs(linear_t) > l1_s)                       # NaN -> False
        var_out = np.where(gate, var_true, f32(0.0)).astype(np.float32)

    return var_out, accum_new.astype(np.float32), linear_t.astype(np.float32)
