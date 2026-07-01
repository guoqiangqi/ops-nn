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
Golden function for group_norm_v2 kernel.

Based on group_norm_v2_def.cpp:
- Inputs: x (REQUIRED), gamma (OPTIONAL), beta (OPTIONAL)
- Outputs: y (REQUIRED), mean (REQUIRED), rstd (REQUIRED)
- Attributes: num_groups (REQUIRED), data_format (OPTIONAL, default "NHWC"),
              eps (OPTIONAL, default 1e-5), is_training (OPTIONAL, default True)
"""

import numpy as np

__golden__ = {"kernel": {"group_norm_v2": "group_norm_v2_golden"}}


def group_norm_v2_golden(x, gamma=None, beta=None,
                         *,
                         num_groups: int,
                         data_format: str = "NHWC",
                         eps: float = 1e-5,
                         is_training: bool = True,
                         **kwargs):
    import torch

    x_dtype = x.dtype
    if x_dtype.name == "bfloat16":
        x = x.astype("float32")
        if gamma is not None:
            gamma = gamma.astype("float32")
        if beta is not None:
            beta = beta.astype("float32")

    shape_x = x.shape
    tensor_x = torch.from_numpy(x)
    tensor_gamma = torch.from_numpy(gamma) if gamma is not None else None
    tensor_beta = torch.from_numpy(beta) if beta is not None else None
    if x.dtype.name not in ("float64", "float32"):
        tensor_x = tensor_x.to(torch.float32)
        if tensor_gamma is not None:
            tensor_gamma = tensor_gamma.to(torch.float32)
        if tensor_beta is not None:
            tensor_beta = tensor_beta.to(torch.float32)

    hw = 1
    for i in range(2, len(shape_x)):
        hw = hw * shape_x[i]

    aAixLength = shape_x[0] * num_groups
    nan_array = np.full((aAixLength, 1), np.nan, dtype=x_dtype)

    if hw == 0:
        return x.astype(x_dtype, copy=False), nan_array, nan_array
    else:
        res = torch.ops.aten.native_group_norm(
            input=tensor_x, weight=tensor_gamma, bias=tensor_beta,
            N=shape_x[0], C=shape_x[1], HxW=hw, group=num_groups, eps=eps)

        return (res[0].numpy().astype(x_dtype, copy=False),
                res[1].numpy().astype(x_dtype, copy=False),
                res[2].numpy().astype(x_dtype, copy=False))
