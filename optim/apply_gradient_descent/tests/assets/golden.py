#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "apply_gradient_descent": "apply_gradient_descent_golden"
    }
}


def apply_gradient_descent_golden(var, alpha, delta, use_locking=False, **kwargs):
    input_dtype = var.dtype
    need_promote = input_dtype.name == "bfloat16" or input_dtype.name == "float16"
    if need_promote:
        var = var.astype("float32")
        alpha = alpha.astype("float32")
        delta = delta.astype("float32")
    alpha = np.broadcast_to(alpha, var.shape)
    var_change = np.multiply(delta, alpha)
    rst = np.subtract(var, var_change)
    if need_promote:
        rst = rst.astype(input_dtype, copy=False)
    return rst
