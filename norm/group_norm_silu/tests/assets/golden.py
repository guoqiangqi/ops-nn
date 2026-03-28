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

__golden__ = {"kernel": {"group_norm_silu": "group_norm_silu_golden"}}


def group_norm_silu_golden(x, gamma, beta, *, num_groups=None, eps=1e-5, activate_silu=True,
                            input_ori_shape=None, short_soc_version=None, **kwargs):
    '''
    Golden function for group_norm_silu.
    All the parameters (names and order) follow @group_norm_silu_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch
    import torch.nn.functional as F

    data_x = x
    data_gamma = gamma
    data_beta = beta

    x_dtype = data_x.dtype
    if x_dtype.name not in ("float64", "float32"):
        data_x = data_x.astype("float32")
    tensor_x = torch.from_numpy(data_x)

    gamma_beta_type = x_dtype
    tensor_gamma = None
    tensor_beta = None
    if data_gamma is not None:
        gamma_beta_type = data_gamma.dtype
        if gamma_beta_type.name not in ("float64", "float32"):
            data_gamma = data_gamma.astype("float32")
        tensor_gamma = torch.from_numpy(data_gamma)

    if data_beta is not None:
        gamma_beta_type = data_beta.dtype
        if gamma_beta_type.name not in ("float64", "float32"):
            data_beta = data_beta.astype("float32")
        tensor_beta = torch.from_numpy(data_beta)

    shape_x = input_ori_shape if input_ori_shape is not None else data_x.shape
    hw = 1
    for i in range(2, len(shape_x)):
        hw = hw * shape_x[i]

    shape_N = shape_x[0]
    shape_C = shape_x[1]
    y, mean, rstd = torch.ops.aten.native_group_norm(input=tensor_x, weight=tensor_gamma, bias=tensor_beta,
                                                     N=shape_N, C=shape_C, HxW=hw, group=num_groups, eps=eps)

    if activate_silu:
        y = F.silu(y)

    if short_soc_version in ("Ascend950",):
        x_shape_size = shape_N * shape_C * hw
        if x_shape_size == 0:
            y = data_x
            mean_rstd_shape = (shape_N, num_groups)
            mean = np.full(mean_rstd_shape, np.nan)
            rstd = np.full(mean_rstd_shape, np.nan)
            return (y.astype(x_dtype, copy=False),
                    mean.reshape(-1).astype(gamma_beta_type, copy=False),
                    rstd.reshape(-1).astype(gamma_beta_type, copy=False))
        return (y.numpy().astype(x_dtype, copy=False),
                mean.numpy().reshape(-1).astype(gamma_beta_type, copy=False),
                rstd.numpy().reshape(-1).astype(gamma_beta_type, copy=False))
    else:
        return (y.numpy().astype(x_dtype, copy=False),
                mean.numpy().reshape(-1).astype(x_dtype, copy=False),
                rstd.numpy().reshape(-1).astype(x_dtype, copy=False))
