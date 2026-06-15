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
# FTRL CPU golden（fp64 高精度参考；对标 spec.yaml math_semantics.formula /
# canndev apply_ftrl_d.py）。三输出 var/accum/linear 全部返回。
#
# 输入按 bf16 原始位读入（与 kernel 读到的 GM 字节完全一致），cast 到 fp64 计算，
# 故 golden 的输入量化与 kernel 输入逐位一致；输出按 fp64 高精度参考保存（远高于 bf16），
# 比对时与 bf16 kernel 输出按 bf16 容差判定（kernel 末尾 Cast fp32->bf16 的量化误差应落入 bf16 容差）。
#
# 公式（逐元素；右侧 accum/linear/var 为更新前值；var 用更新后的 linear_t）：
#   accum_new   = accum + grad*grad
#   pow_new     = accum_new^(-lr_power)
#   pow_old     = accum^(-lr_power)
#   linear_t    = linear + grad - ((pow_new - pow_old)/lr) * var
#   quadratic   = pow_new/lr + 2*l2
#   x_res       = sign(linear_t)*l1 - linear_t
#   var_new     = x_res/quadratic  if |linear_t| > l1  else 0
#   accum_out   = accum_new ; linear_out = linear_t
# ============================================================================

import numpy as np


def compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    """所有输入按 bf16 原始位读入后 cast 到 fp64 计算（高精度参考）。

    Returns: (var_new, accum_new, linear_new) 均为 fp64 ndarray。
    """
    var = var.astype(np.float64)
    accum = accum.astype(np.float64)
    linear = linear.astype(np.float64)
    grad = grad.astype(np.float64)
    lr = np.float64(lr)
    l1 = np.float64(l1)
    l2 = np.float64(l2)
    lr_power = np.float64(lr_power)

    accum_new = accum + grad * grad
    pow_new = accum_new ** (-lr_power)
    pow_old = accum ** (-lr_power)
    linear_t = linear + grad - ((pow_new - pow_old) / lr) * var
    quadratic = pow_new / lr + 2.0 * l2
    x_res = np.sign(linear_t) * l1 - linear_t
    var_new = np.where(np.abs(linear_t) > l1, x_res / quadratic, np.zeros_like(linear_t))

    return var_new, accum_new, linear_t
