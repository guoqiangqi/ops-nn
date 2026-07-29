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
        "instance_norm": "instance_norm_golden"
    }
}


def instance_norm_golden(x, gamma, beta, # inputs
                         data_format: str="NDHWC", epsilon: float=1e-6, # attributes
                         **kwargs):
    '''
    Golden function for instance_norm.
    All the parameters (names and order) follow @instance_norm_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    output_dtypes = kwargs.get("output_dtypes", ["float32", "float32", "float32"])

    input_dtype = x.dtype
    if input_dtype.name in ("bfloat16", "float16"):
        x = x.astype("float32")

    x_fp32 = x.astype("float32")
    gamma_fp32 = gamma.astype("float32")
    beta_fp32 = beta.astype("float32")

    ndim = x_fp32.ndim
    fmt = data_format.upper()

    if fmt in ("NCHW", "NCDHW", "ND"):
        channel_axis = 1
        reduce_axes = tuple(i for i in range(ndim) if i not in (0, 1))
    elif fmt in ("NHWC", "NDHWC"):
        channel_axis = ndim - 1
        reduce_axes = tuple(i for i in range(ndim) if i not in (0, ndim - 1))
    else:
        channel_axis = ndim - 1
        reduce_axes = tuple(i for i in range(ndim) if i not in (0, ndim - 1))

    gamma_b_shape = [1] * ndim
    gamma_b_shape[channel_axis] = x_fp32.shape[channel_axis]
    beta_b_shape = gamma_b_shape

    mean = x_fp32.mean(axis=reduce_axes, keepdims=True)
    var = x_fp32.var(axis=reduce_axes, keepdims=True)

    rstd = 1.0 / np.sqrt(var + epsilon)
    x_norm = (x_fp32 - mean) * rstd

    gamma_b = gamma_fp32.reshape(gamma_b_shape)
    beta_b = beta_fp32.reshape(beta_b_shape)
    y = x_norm * gamma_b + beta_b

    y = y.astype(np.dtype(output_dtypes[0]))
    mean = mean.astype(np.dtype(output_dtypes[1]))
    var = var.astype(np.dtype(output_dtypes[2]))

    return y, mean, var
