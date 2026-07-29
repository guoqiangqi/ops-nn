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

__golden__ = {"kernel": {"batch_norm_grad": "batch_norm_grad_golden"}}


def batch_norm_grad_golden(y_backprop, x, scale, reserve_space_1, reserve_space_2,
                           reserve_space_3=None, *, epsilon=1e-4, data_format="NHWC",
                           is_training=True, output_mask=[True, False, False], **kwargs):
    '''
    Golden function for batch_norm_grad.
    All the parameters (names and order) follow @batch_norm_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensors: x_backprop, scale_backprop, offset_backprop
    '''
    import torch

    data_dy = y_backprop
    data_x = x
    data_weight = scale
    data_running_mean = reserve_space_1
    data_running_var = reserve_space_2

    ori_dtype = data_dy.dtype
    need_promote = ori_dtype.name in ("float16", "bfloat16")

    data_dy = data_dy.astype("float32")
    data_x = data_x.astype("float32")
    data_weight = data_weight.astype("float32")
    data_running_mean = data_running_mean.astype("float32")
    data_running_var = data_running_var.astype("float32")

    training = bool(is_training)
    eps = float(epsilon)
    output_mask = list(output_mask) if output_mask is not None else [True, False, False]
    if len(output_mask) != 3:
        raise RuntimeError("Length of BatchNormGrad output_mask must be 3!")
    if training:
        output_mask = [True, True, True]

    tensor_dy = torch.from_numpy(data_dy.copy())
    tensor_x = torch.from_numpy(data_x.copy())
    tensor_weight = torch.from_numpy(data_weight.copy())
    tensor_running_mean = torch.from_numpy(data_running_mean.copy())
    tensor_running_var = torch.from_numpy(data_running_var.copy())

    if data_format == "NHWC":
        tensor_dy = tensor_dy.permute(0, 3, 1, 2)
        tensor_x = tensor_x.permute(0, 3, 1, 2)
    elif data_format == "NDHWC":
        tensor_dy = tensor_dy.permute(0, 4, 1, 2, 3)
        tensor_x = tensor_x.permute(0, 4, 1, 2, 3)

    res = torch.ops.aten.native_batch_norm_backward(
        grad_out=tensor_dy, input=tensor_x, weight=tensor_weight,
        running_mean=tensor_running_mean, running_var=tensor_running_var,
        save_mean=tensor_running_mean, save_invstd=tensor_running_var,
        train=training, eps=eps, output_mask=output_mask
    )

    dx, dweight, dbias = res
    output_dtypes = kwargs.get("output_dtypes", ["float32"] * 3)

    if dx is not None:
        dx = dx.detach().cpu().numpy()
        if data_format == "NHWC":
            dx = np.transpose(dx, (0, 2, 3, 1))
        elif data_format == "NDHWC":
            dx = np.transpose(dx, (0, 2, 3, 4, 1))
        dx = dx.astype(output_dtypes[0], copy=False)
    if dweight is not None:
        dweight = dweight.detach().cpu().numpy().astype(output_dtypes[1], copy=False)
    if dbias is not None:
        dbias = dbias.detach().cpu().numpy().astype(output_dtypes[2], copy=False)

    return dx, dweight, dbias
