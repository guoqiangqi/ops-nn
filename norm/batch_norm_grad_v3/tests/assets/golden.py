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


def _reshape_per_channel(arr, x_ndim):
    shape = [1] + [arr.shape[0]] + [1] * (x_ndim - 2)
    return arr.reshape(shape)


def _prepare_for_batch_norm(x, data_format):
    is_5d = x.ndim == 5
    if data_format == "NHWC":
        x = np.transpose(x, (0, 3, 1, 2))
    elif data_format == "NDHWC":
        x = np.transpose(x, (0, 4, 1, 2, 3))
    original_shape = x.shape
    if x.ndim >= 5:
        N, C = x.shape[0], x.shape[1]
        spatial = int(np.prod(x.shape[2:]))
        x = x.reshape(N, C, spatial)
    return x, original_shape, is_5d


def _restore_from_batch_norm(output, original_shape, data_format, is_5d):
    if is_5d:
        output = output.reshape(original_shape)
    if data_format == "NHWC":
        output = np.transpose(output, (0, 2, 3, 1))
    elif data_format == "NDHWC":
        output = np.transpose(output, (0, 2, 3, 4, 1))
    return output


def _np_dtype_from_str(dtype_str):
    if dtype_str in ("float32", "fp32"):
        return np.float32
    elif dtype_str in ("float16", "fp16"):
        return np.float16
    elif dtype_str in ("bfloat16", "bf16"):
        return np.float32
    return np.float32


def batch_norm_grad_v3_golden(
    dy,
    x,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_rstd,
    *,
    epsilon=1e-5,
    is_training=True,
    **kwargs,
):
    ori_dtype_dy = dy.dtype
    ori_dtype_weight = weight.dtype
    output_dtypes = kwargs.get("output_dtypes", None)

    data_format = (
        kwargs.get("input_formats", ["ND"])[0] if "input_formats" in kwargs else "NCHW"
    )

    dy = dy.astype(np.float32)
    x = x.astype(np.float32)
    weight = weight.astype(np.float32)
    running_mean = running_mean.astype(np.float32)
    running_var = running_var.astype(np.float32)
    save_mean = save_mean.astype(np.float32)
    save_rstd = save_rstd.astype(np.float32)
    eps = np.float32(max(epsilon, 1e-5))

    dy, dy_orig_shape, dy_is_5d = _prepare_for_batch_norm(dy, data_format)
    x, _, _ = _prepare_for_batch_norm(x, data_format)

    M = np.float32(x.shape[0] * int(np.prod(x.shape[2:])))
    M_recip = np.float32(1.0 / M) if M > 0 else np.float32(0.0)

    reduce_axes = (0, 2) if x.ndim == 3 else (0,) + tuple(range(2, x.ndim))

    if is_training:
        mean_bc = _reshape_per_channel(save_mean, x.ndim)
        rstd_bc = _reshape_per_channel(save_rstd, x.ndim)
        weight_bc = _reshape_per_channel(weight, x.ndim)

        x_hat = np.float32(x - mean_bc)
        x_hat = np.float32(x_hat * rstd_bc)

        dy_xhat = np.float32(dy * x_hat)

        sum_dy = np.sum(dy, axis=reduce_axes)
        sum_dy_xhat = np.sum(dy_xhat, axis=reduce_axes)

        sum_dy_bc = _reshape_per_channel(sum_dy, x.ndim)
        sum_dy_xhat_bc = _reshape_per_channel(sum_dy_xhat, x.ndim)

        dx = np.float32(dy - np.float32(sum_dy_bc * M_recip))
        dx = np.float32(dx - np.float32(x_hat * np.float32(sum_dy_xhat_bc * M_recip)))
        dx = np.float32(dx * rstd_bc)
        dx = np.float32(dx * weight_bc)

        dweight = sum_dy_xhat.astype(np.float32)
        dbias = sum_dy.astype(np.float32)
    else:
        rstd = np.float32(1.0) / np.sqrt(np.float32(running_var + eps))
        rstd_bc = _reshape_per_channel(rstd, x.ndim)
        weight_bc = _reshape_per_channel(weight, x.ndim)

        dx = np.float32(dy * weight_bc)
        dx = np.float32(dx * rstd_bc)

        dweight = np.zeros(weight.shape, dtype=np.float32)
        dbias = np.zeros(weight.shape, dtype=np.float32)

    dx = _restore_from_batch_norm(dx, dy_orig_shape, data_format, dy_is_5d)

    dx_dtype = (
        _np_dtype_from_str(output_dtypes[0])
        if output_dtypes and len(output_dtypes) > 0
        else ori_dtype_dy
    )
    dweight_dtype = (
        _np_dtype_from_str(output_dtypes[1])
        if output_dtypes and len(output_dtypes) > 1
        else ori_dtype_weight
    )
    dbias_dtype = (
        _np_dtype_from_str(output_dtypes[2])
        if output_dtypes and len(output_dtypes) > 2
        else ori_dtype_weight
    )

    dx = dx.astype(dx_dtype, copy=False)
    dweight = dweight.astype(dweight_dtype, copy=False)
    dbias = dbias.astype(dbias_dtype, copy=False)

    return dx, dweight, dbias
