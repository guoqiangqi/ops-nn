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
Golden function for group_norm_silu kernel.

Based on group_norm_silu_def.cpp:
- Inputs: x (REQUIRED), gamma (OPTIONAL), beta (OPTIONAL)
- Outputs: y (REQUIRED), mean (REQUIRED), rstd (REQUIRED)
- Attributes: num_groups (REQUIRED), eps (OPTIONAL, default 1e-5),
              activate_silu (OPTIONAL, default True)
"""

import numpy as np

__golden__ = {"kernel": {"group_norm_silu": "group_norm_silu_golden"}}


def group_norm_silu_golden(
    x,
    gamma=None,
    beta=None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    activate_silu: bool = True,
    **kwargs,
):
    import torch
    import torch.nn.functional as F

    x_dtype = x.dtype
    if x_dtype.name not in ("float64", "float32"):
        x_calc = x.astype("float32")
    else:
        x_calc = x
    tensor_x = torch.from_numpy(x_calc)

    gamma_beta_type = x_dtype
    tensor_gamma = None
    tensor_beta = None
    if gamma is not None:
        gamma_beta_type = gamma.dtype
        if gamma_beta_type.name not in ("float64", "float32"):
            gamma_calc = gamma.astype("float32")
        else:
            gamma_calc = gamma
        tensor_gamma = torch.from_numpy(gamma_calc)

    if beta is not None:
        gamma_beta_type = beta.dtype
        if gamma_beta_type.name not in ("float64", "float32"):
            beta_calc = beta.astype("float32")
        else:
            beta_calc = beta
        tensor_beta = torch.from_numpy(beta_calc)

    hw = 1
    shape_x = x.shape
    for i in range(2, len(shape_x)):
        hw = hw * shape_x[i]

    shape_N = shape_x[0]
    shape_C = shape_x[1]
    y, mean, rstd = torch.ops.aten.native_group_norm(
        input=tensor_x,
        weight=tensor_gamma,
        bias=tensor_beta,
        N=shape_N,
        C=shape_C,
        HxW=hw,
        group=num_groups,
        eps=eps,
    )

    if activate_silu:
        y = F.silu(y)

    short_soc_version = kwargs.get("short_soc_version", "")
    if short_soc_version in ("Ascend950",):
        x_shape_size = shape_N * shape_C * hw
        if x_shape_size == 0:
            y_out = x
            mean_rstd_shape = (shape_N, num_groups)
            mean_out = np.full(mean_rstd_shape, np.nan)
            rstd_out = np.full(mean_rstd_shape, np.nan)
            return (
                y_out.astype(x_dtype, copy=False),
                mean_out.reshape(-1).astype(gamma_beta_type, copy=False),
                rstd_out.reshape(-1).astype(gamma_beta_type, copy=False),
            )
        return (
            y.numpy().astype(x_dtype, copy=False),
            mean.numpy().reshape(-1).astype(gamma_beta_type, copy=False),
            rstd.numpy().reshape(-1).astype(gamma_beta_type, copy=False),
        )
    else:
        return (
            y.numpy().astype(x_dtype, copy=False),
            mean.numpy().reshape(-1).astype(x_dtype, copy=False),
            rstd.numpy().reshape(-1).astype(x_dtype, copy=False),
        )
