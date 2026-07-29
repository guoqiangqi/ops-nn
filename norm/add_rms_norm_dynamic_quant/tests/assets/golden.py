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
    "kernel": {"add_rms_norm_dynamic_quant": "add_rms_norm_dynamic_quant_golden"}
}


def goldenAddRmsNorm(x1, x2, gamma, eps):
    import torch

    ori_dtype = x1.dtype
    if ori_dtype != torch.float32:
        x1 = x1.type(torch.float32)
        x2 = x2.type(torch.float32)
        gamma = gamma.type(torch.float32)
    x = x1 + x2
    rstd = torch.rsqrt(x.pow(2).mean(axis=-1, keepdim=True) + eps)
    y = x * rstd * gamma
    if ori_dtype != torch.float32:
        return y, x.type(ori_dtype)
    else:
        return y, x


def goldenDynamicQuant(x, smooth):
    import torch

    x = x if x.dtype == torch.float32 else x.type(torch.float32)
    if smooth is not None:
        smooth = smooth if smooth.dtype == torch.float32 else smooth.type(torch.float32)
    else:
        smooth = None
    smooth_x = x if (smooth is None) else x * smooth
    x_max = torch.max(torch.abs(smooth_x), axis=-1, keepdim=True)[0]
    gs_rev = 127.0 / x_max
    gs = 1 / gs_rev
    sx = smooth_x * gs_rev
    gq = torch.round(sx).type(torch.int8)
    return gq, gs.squeeze(-1)


def add_rms_norm_dynamic_quant_golden(*input_tensors, **kwargs):
    import torch

    x1, x2, gamma, smooth1, smooth2 = input_tensors[:5]
    epsilon = kwargs.get("epsilon", 1e-06)

    smooth1Exist = smooth1 is not None
    smooth2Exist = smooth2 is not None

    dtype_real = x1.dtype

    if "bf16" in str(dtype_real) or "bfloat16" in str(dtype_real):
        tensor_x1 = torch.from_numpy(x1.view(np.int16)).view(torch.bfloat16)
        tensor_x2 = torch.from_numpy(x2.view(np.int16)).view(torch.bfloat16)
        tensor_gamma = torch.from_numpy(gamma.view(np.int16)).view(torch.bfloat16)
        tensor_smooth1 = (
            torch.from_numpy(smooth1.view(np.int16)).view(torch.bfloat16)
            if smooth1Exist
            else None
        )
        tensor_smooth2 = (
            torch.from_numpy(smooth2.view(np.int16)).view(torch.bfloat16)
            if smooth2Exist
            else None
        )
    else:
        tensor_x1 = torch.from_numpy(x1)
        tensor_x2 = torch.from_numpy(x2)
        tensor_gamma = torch.from_numpy(gamma)
        tensor_smooth1 = torch.from_numpy(smooth1) if smooth1Exist else None
        tensor_smooth2 = torch.from_numpy(smooth2) if smooth2Exist else None

    if x1.shape[-1] == 0:
        tensor_x1 = torch.from_numpy(x1.astype(np.float32)).to(torch.bfloat16)
        prod = int(torch.prod(torch.tensor(tensor_x1.shape[:-1])))
        gx = torch.empty(x1.shape, dtype=tensor_x1.dtype)
        gq1 = torch.empty(x1.shape, dtype=torch.float32)
        gq2 = torch.empty(x1.shape, dtype=torch.float32)
        gs1 = torch.full((prod,), -torch.inf, dtype=torch.float32)
        gs2 = torch.full((prod,), -torch.inf, dtype=torch.float32)
        return (
            gx.to(torch.float32).numpy(),
            gq1.numpy(),
            gq2.numpy(),
            gs1.numpy(),
            gs2.numpy(),
        )

    gyFp32, gx = goldenAddRmsNorm(tensor_x1, tensor_x2, tensor_gamma, epsilon)
    if smooth1Exist and smooth2Exist:
        gq1, gs1 = goldenDynamicQuant(gyFp32, tensor_smooth1)
        gq2, gs2 = goldenDynamicQuant(gyFp32, tensor_smooth2)
    elif smooth1Exist and (not smooth2Exist):
        gq1, gs1 = goldenDynamicQuant(gyFp32, tensor_smooth1)
        gq2 = None
        gs2 = None
    elif (not smooth1Exist) and smooth2Exist:
        gq1, gs1 = goldenDynamicQuant(gyFp32, None)
        gq2, gs2 = goldenDynamicQuant(gyFp32, tensor_smooth2)
    elif (not smooth1Exist) and (not smooth2Exist):
        gq1, gs1 = goldenDynamicQuant(gyFp32, None)
        gq2 = None
        gs2 = None

    gq1_np = gq1.numpy()
    gq2_np = None if gq2 is None else gq2.numpy()
    gs1_np = gs1.numpy()
    gs2_np = None if gs2 is None else gs2.numpy()

    if "bf16" in str(dtype_real) or "bfloat16" in str(dtype_real):
        x_np = gx.view(torch.int16).numpy().view(dtype_real)
    else:
        x_np = gx.numpy()

    return gq1_np, gq2_np, x_np, gs1_np, gs2_np
