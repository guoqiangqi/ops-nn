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

__golden__ = {"kernel": {"mse_loss_v2": "mse_loss_v2_golden"}}


def mse_loss_v2_golden(input, target, *, reduction="mean", **kwargs):
    '''
    Golden function for mse_loss_v2.
    All the parameters (names and order) follow @mse_loss_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        input: Input tensor (x)
        target: Target tensor (y), same shape as input
        reduction: "none" / "mean" / "sum", default "mean"
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    dtype = input.dtype
    
    # Convert bfloat16 to float32 for computation
    if "bfloat16" in str(input.dtype):
        input = input.astype("float32")
    if "bfloat16" in str(target.dtype):
        target = target.astype("float32")

    input_tensor = torch.from_numpy(input).to(torch.float32)
    target_tensor = torch.from_numpy(target).to(torch.float32)
    
    loss_fn = torch.nn.MSELoss(reduction=reduction)
    output = loss_fn(input_tensor, target_tensor)
    
    return output.numpy().astype(dtype, copy=False)
