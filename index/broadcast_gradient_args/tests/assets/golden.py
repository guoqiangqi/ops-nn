#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""broadcast_gradient_args golden and input plugins"""
import random

import numpy as np


__golden__ = {
    "kernel": {
        "broadcast_gradient_args": "broadcast_gradient_args_golden"
    }
}

__input__ = {
    "kernel": {
        "broadcast_gradient_args": "broadcast_gradient_args_input"
    }
}


def broadcast_gradient_args_golden(*input_tensors, **kwargs):
    x1 = np.asarray(input_tensors[0]).reshape(-1)
    x2 = np.asarray(input_tensors[1]).reshape(-1)
    dtype = x1.dtype
    len1 = int(x1.shape[0])
    len2 = int(x2.shape[0])
    max_len = max(len1, len2)

    x1_padded = np.ones(max_len, dtype=dtype)
    x2_padded = np.ones(max_len, dtype=dtype)
    if len1 > 0:
        x1_padded[max_len - len1:] = x1
    if len2 > 0:
        x2_padded[max_len - len2:] = x2

    if len1 == len2 and np.array_equal(x1, x2):
        return (np.array([], dtype=dtype), np.array([], dtype=dtype))

    y1 = np.where(x1_padded == 1)[0].astype(dtype)
    y2 = np.where(x2_padded == 1)[0].astype(dtype)
    return (y1, y2)


def _generate_broadcastable_shapes(ndim1, ndim2):
    max_dim_size = 5
    if ndim1 < ndim2:
        small_ndim, large_ndim = ndim1, ndim2
        swapped = False
    else:
        small_ndim, large_ndim = ndim2, ndim1
        swapped = True

    large_shape = tuple(random.randint(1, max_dim_size) for _ in range(large_ndim))
    small_shape = tuple(
        random.choice([1, large_shape[large_ndim - small_ndim + i]])
        for i in range(small_ndim)
    )

    if swapped:
        return large_shape, small_shape
    return small_shape, large_shape


def broadcast_gradient_args_input(*input_tensors, **kwargs):
    x1 = np.asarray(input_tensors[0]).reshape(-1)
    x2 = np.asarray(input_tensors[1]).reshape(-1)
    x1_dim = int(x1.shape[0])
    x2_dim = int(x2.shape[0])
    x1_tuple, x2_tuple = _generate_broadcastable_shapes(x1_dim, x2_dim)
    x1_array = np.array(x1_tuple).astype(x1.dtype)
    x2_array = np.array(x2_tuple).astype(x2.dtype)
    return (x1_array, x2_array)
