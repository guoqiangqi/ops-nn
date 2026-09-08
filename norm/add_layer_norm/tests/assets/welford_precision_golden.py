#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP64 reference for the Ascend 950 Welford precision regression cases."""
import numpy as np


def add_layer_norm_golden(x1, x2, gamma, beta, bias=None, epsilon=1e-5, additional_output=False, **kwargs):
    x = x1.astype(np.float64) + x2.astype(np.float64)
    if bias is not None:
        x = x + bias.astype(np.float64)
    axes = tuple(range(x.ndim - gamma.ndim, x.ndim))
    mean = np.mean(x, axis=axes, keepdims=True)
    variance = np.mean((x - mean) ** 2, axis=axes, keepdims=True)
    rstd = 1.0 / np.sqrt(variance + np.float64(np.float32(epsilon)))
    y = (x - mean) * rstd * gamma.astype(np.float64) + beta.astype(np.float64)
    output_dtype = np.float32 if x1.dtype.name == 'float32' or x2.dtype.name == 'float32' else x1.dtype
    return (y.astype(output_dtype), mean.astype(np.float32), rstd.astype(np.float32),
            x.astype(output_dtype) if additional_output else None)


__golden__ = {'kernel': {'add_layer_norm': 'add_layer_norm_golden',
                         'inplace_add_layer_norm': 'add_layer_norm_golden'}}
