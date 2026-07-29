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
import torch
from typing import Tuple


__golden__ = {
    "kernel": {
        "layer_norm_grad": "layer_norm_grad_golden"
    }
}


def _layernorm_grad_dx_dgamma_dbeta_given_stats(
    x: torch.Tensor,
    dy: torch.Tensor,
    gamma: torch.Tensor,
    mean: torch.Tensor,
    variance: torch.Tensor,
    eps,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rstd = 1 / torch.sqrt(variance + eps)

    hat_x = (x - mean) * rstd

    S1 = (dy * gamma).sum(dim=-1, keepdim=True)
    S2 = (dy * gamma * hat_x).sum(dim=-1, keepdim=True)

    N = x.size(-1)
    coef = 1 / N

    dx = rstd * (dy * gamma - coef * S1 - coef * hat_x * S2)

    dgamma = (dy * hat_x).sum(dim=0)
    dbeta = dy.sum(dim=0)

    return dx, dgamma, dbeta


def layer_norm_grad_golden(dy, x, variance, mean, gamma, # inputs
                           **kwargs):
    '''
    Golden function for layer_norm_grad.
    All the parameters (names and order) follow @layer_norm_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    output_dtypes = kwargs.get("output_dtypes", ["float32", "float32", "float32"])

    if x.dtype == np.float32:
        eps = 1e-12
    else:
        eps = 1e-5

    dtype = np.float32
    data_dy = dy.astype(dtype)
    data_x = x.astype(dtype)
    data_gamma = gamma.astype(dtype)
    data_mean = mean.astype(dtype)
    data_variance = variance.astype(dtype)

    tensor_dy = torch.from_numpy(data_dy).to(torch.float32)
    tensor_x = torch.from_numpy(data_x).to(torch.float32)
    tensor_gamma = torch.from_numpy(data_gamma).to(torch.float32)
    tensor_mean = torch.from_numpy(data_mean).to(torch.float32)
    tensor_variance = torch.from_numpy(data_variance).to(torch.float32)

    gamma_shape = tensor_gamma.shape
    N = tensor_gamma.numel()

    x_shape = tensor_x.shape
    match_len = len(gamma_shape)

    M = 1
    for dim in x_shape[:-match_len]:
        M *= dim

    x_reshaped = tensor_x.view(M, N)
    dy_reshaped = tensor_dy.view(M, N)
    mean_reshaped = tensor_mean.view(M, 1)
    variance_reshaped = tensor_variance.view(M, 1)
    gamma_flat = tensor_gamma.view(N)

    dx, dgamma, dbeta = _layernorm_grad_dx_dgamma_dbeta_given_stats(
        x=x_reshaped,
        dy=dy_reshaped,
        gamma=gamma_flat,
        mean=mean_reshaped,
        variance=variance_reshaped,
        eps=eps
    )

    dx = dx.view(tensor_x.shape).numpy().astype(np.dtype(output_dtypes[0]))
    dgamma = dgamma.view(tensor_gamma.shape).numpy().astype(np.dtype(output_dtypes[1]))
    dbeta = dbeta.view(tensor_gamma.shape).numpy().astype(np.dtype(output_dtypes[2]))

    return dx, dgamma, dbeta
