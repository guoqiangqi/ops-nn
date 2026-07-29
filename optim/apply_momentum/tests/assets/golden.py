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


__golden__ = {
    "kernel": {
        "apply_momentum": "apply_momentum_golden"
    }
}


def apply_momentum_golden(var, accum, lr, grad, momentum, # inputs
                          use_nesterov: bool=False, # attributes
                          **kwargs):
    '''
    Golden function for apply_momentum.
    All the parameters (names and order) follow @apply_momentum_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''

    input_dtype = var.dtype
    if input_dtype.name in ("bfloat16", "float16"):
        var = var.astype("float32")
        accum = accum.astype("float32")
        lr = lr.astype("float32")
        grad = grad.astype("float32")
        momentum = momentum.astype("float32")

    # scalars
    lr = lr[0] if lr.ndim > 0 else lr
    momentum = momentum[0] if momentum.ndim > 0 else momentum

    # update accum
    accum_new = momentum * accum + grad

    # calculate var
    if use_nesterov:
        # Nesterov version
        var_new = var - lr * (grad + momentum * accum_new)
    else:
        # standard version
        var_new = var - lr * accum_new

    var = var_new.astype(input_dtype, copy=False)
    return var
