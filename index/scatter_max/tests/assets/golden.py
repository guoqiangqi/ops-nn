#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
    "kernel": {"scatter_max": "scatter_max_golden"},
}


def scatter_max_golden(var, indices, updates, *, use_locking=False, **kwargs):
    '''
    Golden function for scatter_max.
    All the parameters (names and order) follow ScatterMax REG_OP definition without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        var: numpy.ndarray - target tensor to be updated, shape (N, C, ..., K)
        indices: numpy.ndarray - index tensor, shape (M,), dtype int32/int64
        updates: numpy.ndarray - update values tensor, shape (M, C, ..., K), dtype same as var
        use_locking: bool - whether to use locking mechanism (does not affect computation logic)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor: numpy.ndarray, shape and dtype same as input var
    '''
    # Deep copy var to avoid in-place modification
    output = np.copy(var)

    # Iterate over indices, take max at each position
    for i in range(len(indices)):
        index = int(indices[i])
        # Index out-of-bounds check (consistent with TensorFlow)
        if index < 0 or index >= var.shape[0]:
            var_dim0 = var.shape[0]
            raise ValueError(f"Index {index} at offset {i} is out of range [0, {var_dim0})")
        # Element-wise max
        output[index] = np.maximum(output[index], updates[i])

    return output