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


__golden__ = {"kernel": {"batch_norm_grad_v3": "batch_norm_grad_v3_golden"}}


def _batch_axes_and_broadcast(shape, data_format):
    if data_format == "NCHW":
        return (0, 2, 3), (1, shape[1], 1, 1)
    if data_format == "NCDHW":
        return (0, 2, 3, 4), (1, shape[1], 1, 1, 1)
    if data_format == "NHWC":
        return (0, 1, 2), (1, 1, 1, shape[3])
    if data_format == "NDHWC":
        return (0, 1, 2, 3), (1, 1, 1, 1, shape[4])
    raise ValueError(f"unsupported batch_norm_grad_v3 format: {data_format}")


def batch_norm_grad_v3_golden(
    dy,
    x,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_rstd,
    is_training=True,
    epsilon=1e-5,
    **kwargs,
):
    del running_mean, running_var, epsilon
    if not is_training:
        raise ValueError("batch_norm_grad_v3 golden currently covers training=True cases")

    data_format = kwargs.get("input_formats", ("NCHW",))[0]
    reduce_axes, broadcast_shape = _batch_axes_and_broadcast(dy.shape, data_format)
    reduce_count = np.float32(np.prod([dy.shape[idx] for idx in reduce_axes]))

    dy_fp32 = dy.astype(np.float32, copy=False)
    x_fp32 = x.astype(np.float32, copy=False)
    weight_fp32 = weight.astype(np.float32, copy=False).reshape(broadcast_shape)
    mean_fp32 = save_mean.astype(np.float32, copy=False).reshape(broadcast_shape)
    rstd_fp32 = save_rstd.astype(np.float32, copy=False).reshape(broadcast_shape)

    x_hat = (x_fp32 - mean_fp32) * rstd_fp32
    dbias = np.sum(dy_fp32, axis=reduce_axes)
    dweight = np.sum(dy_fp32 * x_hat, axis=reduce_axes)

    dbias_b = dbias.reshape(broadcast_shape)
    dweight_b = dweight.reshape(broadcast_shape)
    dx = (dy_fp32 - dbias_b / reduce_count - x_hat * dweight_b / reduce_count) * weight_fp32 * rstd_fp32

    return (
        dx.astype(dy.dtype, copy=False),
        dweight.astype(weight.dtype, copy=False),
        dbias.astype(weight.dtype, copy=False),
    )
