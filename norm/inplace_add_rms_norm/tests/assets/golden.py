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


__golden__ = {"kernel": {"inplace_add_rms_norm": "inplace_add_rms_norm_golden"}}


def inplace_add_rms_norm_golden(x1, x2, gamma, epsilon=1e-6, **kwargs):
    """Generate x1/rstd/x2 outputs for the Ascend 950 kernel ST."""
    import torch

    del kwargs
    input_dtype = x1.dtype
    if input_dtype.name == "bfloat16":
        x1_tensor = torch.from_numpy(x1.view(np.float16)).view(torch.bfloat16)
        x2_tensor = torch.from_numpy(x2.view(np.float16)).view(torch.bfloat16)
        gamma_tensor = torch.from_numpy(gamma.view(np.float16)).view(torch.bfloat16)
    else:
        x1_tensor = torch.from_numpy(x1)
        x2_tensor = torch.from_numpy(x2)
        gamma_tensor = torch.from_numpy(gamma)

    x_fp32 = x1_tensor.float() + x2_tensor.float()
    norm_axis_begin = x_fp32.dim() - gamma_tensor.dim()
    reduce_shape = (*x_fp32.shape[:norm_axis_begin], -1)
    rstd_shape = (*x_fp32.shape[:norm_axis_begin], *([1] * gamma_tensor.dim()))
    rstd = torch.rsqrt(
        x_fp32.reshape(reduce_shape).square().mean(-1, keepdim=True) + epsilon
    )
    rstd = rstd.reshape(rstd_shape)
    y = (x_fp32 * rstd * gamma_tensor.float()).to(x1_tensor.dtype)
    x = x_fp32.to(x1_tensor.dtype)

    if input_dtype.name == "bfloat16":
        y_output = y.view(torch.float16).numpy().view(input_dtype)
        x_output = x.view(torch.float16).numpy().view(input_dtype)
    else:
        y_output = y.numpy()
        x_output = x.numpy()
    return y_output, rstd.numpy(), x_output
