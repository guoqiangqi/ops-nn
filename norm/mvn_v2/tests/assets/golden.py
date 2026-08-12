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


def mvn_v2_golden(x, eps, axes):
    """MvnV2 golden: y = (x - mean) / (sqrt(var) + eps)

    Args:
        x: input tensor (numpy array or torch tensor), 4-D NCHW
        eps: numerical stability constant (float >= 0), added to std (not var)
        axes: reduction axes (list of int), default [0, 2, 3]

    Returns:
        y: output tensor, same shape and dtype as x
    """
    if isinstance(x, np.ndarray):
        x_torch = torch.from_numpy(x)
    else:
        x_torch = x

    orig_dtype = x_torch.dtype

    if axes is None:
        axes = [0, 2, 3]

    x_fp32 = x_torch.to(torch.float32)

    keepdim = True
    mean = x_fp32.mean(dim=axes, keepdim=keepdim)
    var = ((x_fp32 - mean) ** 2).mean(dim=axes, keepdim=keepdim)
    std = torch.sqrt(var)
    y_fp32 = (x_fp32 - mean) / (std + eps)

    y = y_fp32.to(orig_dtype)
    return y.numpy() if isinstance(x, np.ndarray) else y
