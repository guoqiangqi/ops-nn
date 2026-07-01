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

__golden__ = {"kernel": {"softmax_grad": "softmax_grad_golden"}}


def softmax_grad_golden(softmax_data, grad_softmax_data, *, axes=-1, **kwargs):
    '''
    Golden function for softmax_grad.
    All the parameters (names and order) follow @softmax_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    axis = axes
    if isinstance(axis, list) and len(axis) == 1:
        axis = axis[0]

    if 'bfloat16' in str(softmax_data.dtype):
        s = softmax_data.astype(np.float32)
        g = grad_softmax_data.astype(np.float32)
    elif 'float16' in str(softmax_data.dtype):
        s = softmax_data.astype(np.float32)
        g = grad_softmax_data.astype(np.float32)
    else:
        s = softmax_data
        g = grad_softmax_data

    mul0 = g * s
    sum0 = np.sum(mul0, axis=axis, keepdims=True)
    res = s * (g - sum0)

    if 'bfloat16' in str(softmax_data.dtype) or 'float16' in str(softmax_data.dtype):
        res = res.astype(softmax_data.dtype, copy=False)

    return res
