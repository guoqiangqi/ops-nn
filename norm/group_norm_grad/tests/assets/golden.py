#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Golden function for group_norm_grad kernel.

Based on group_norm_grad_def.cpp:
- Inputs: dy (REQUIRED), mean (REQUIRED), rstd (REQUIRED), x (REQUIRED), gamma (REQUIRED)
- Outputs: dx (REQUIRED), dgamma (REQUIRED), dbeta (REQUIRED)
- Attributes: num_groups (REQUIRED), data_format (OPTIONAL, default "NCHW"),
              dx_is_require (OPTIONAL, default True),
              dgamma_is_require (OPTIONAL, default True),
              dbeta_is_require (OPTIONAL, default True)
"""

import numpy as np
from functools import reduce

__golden__ = {"kernel": {"group_norm_grad": "group_norm_grad_golden"}}


def group_norm_grad_golden(dy, mean, rstd, x, gamma,
                           *,
                           num_groups: int,
                           data_format: str = "NCHW",
                           dx_is_require: bool = True,
                           dgamma_is_require: bool = True,
                           dbeta_is_require: bool = True,
                           **kwargs):
    import torch

    x_dtype = x.dtype
    mean_dtype = mean.dtype

    N = dy.shape[0]
    C = dy.shape[1]
    if len(dy.shape) > 2:
        HxW = reduce(lambda a, b: a * b, dy.shape[2:])
    else:
        HxW = 1

    if x_dtype.name == "bfloat16":
        dy = dy.astype("float32")
        mean = mean.astype("float32")
        rstd = rstd.astype("float32")
        x = x.astype("float32")
        gamma = gamma.astype("float32")

    def _to_torch(arr):
        if arr.dtype.name == 'bfloat16':
            return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(arr)

    dy_tensor = _to_torch(dy)
    mean_tensor = _to_torch(mean)
    rstd_tensor = _to_torch(rstd)
    x_tensor = _to_torch(x)
    gamma_tensor = _to_torch(gamma)

    if x.dtype.name not in ("float64", "float32"):
        dy_tensor = dy_tensor.to(torch.float32)
        x_tensor = x_tensor.to(torch.float32)
        mean_tensor = mean_tensor.to(torch.float32)
        rstd_tensor = rstd_tensor.to(torch.float32)
        gamma_tensor = gamma_tensor.to(torch.float32)

    grad_x, grad_gamma, grad_beta = torch.ops.aten.native_group_norm_backward(
        dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_tensor,
        N, C, HxW, num_groups,
        [dx_is_require, dgamma_is_require, dbeta_is_require])

    if dx_is_require:
        grad_x = grad_x.numpy().astype(x_dtype)
    else:
        grad_x = None
    if dgamma_is_require:
        grad_gamma = grad_gamma.numpy().astype(mean_dtype)
    else:
        grad_gamma = None
    if dbeta_is_require:
        grad_beta = grad_beta.numpy().astype(mean_dtype)
    else:
        grad_beta = None

    return grad_x, grad_gamma, grad_beta
