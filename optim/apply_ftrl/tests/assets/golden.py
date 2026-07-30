#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


__golden__ = {"kernel": {"apply_ftrl": "apply_ftrl_golden"}}


def apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
    input_dtype = var.dtype
    if input_dtype.name in ("float16", "bfloat16"):
        var = var.astype(np.float32)
        accum = accum.astype(np.float32)
        linear = linear.astype(np.float32)
        grad = grad.astype(np.float32)
        lr = lr.astype(np.float32)
        l1 = l1.astype(np.float32)
        l2 = l2.astype(np.float32)
        lr_power = lr_power.astype(np.float32)

    lr_val = lr[0]
    l1_val = l1[0]
    l2_val = l2[0]
    lr_power_val = lr_power[0]

    accum_new = accum + grad * grad
    linear_new = (
        linear
        + grad
        - (np.power(accum_new, -lr_power_val) - np.power(accum, -lr_power_val))
        / lr_val
        * var
    )
    quadratic = np.power(accum_new, -lr_power_val) / lr_val + 2 * l2_val

    linear_sign = np.sign(linear_new)
    linear_sign = np.where(np.abs(linear_new) == 0.0, 0.0, linear_sign)

    var_new = np.where(
        np.abs(linear_new) > l1_val,
        (linear_sign * l1_val - linear_new) / quadratic,
        0.0,
    )

    return (
        var_new.astype(input_dtype, copy=False),
        accum_new.astype(input_dtype, copy=False),
        linear_new.astype(input_dtype, copy=False),
    )
