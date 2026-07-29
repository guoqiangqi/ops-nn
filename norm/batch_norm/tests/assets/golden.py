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

__golden__ = {"kernel": {"batch_norm": "batch_norm_golden"}}


def _to_nc_format(x, data_format):
    if data_format == "NHWC":
        return np.transpose(x, (0, 3, 1, 2))
    elif data_format == "NDHWC":
        return np.transpose(x, (0, 4, 1, 2, 3))
    return x


def _from_nc_format(y, data_format):
    if data_format == "NHWC":
        return np.transpose(y, (0, 2, 3, 1))
    elif data_format == "NDHWC":
        return np.transpose(y, (0, 2, 3, 4, 1))
    return y


def _flatten_spatial(x_nc):
    N, C = x_nc.shape[0], x_nc.shape[1]
    spatial = int(np.prod(x_nc.shape[2:]))
    return x_nc.reshape(N, C, spatial), N * spatial


def _unflatten_spatial(y_flat, target_shape):
    return y_flat.reshape(target_shape)


def batch_norm_golden(
    x,
    scale,
    offset,
    mean=None,
    variance=None,
    *,
    epsilon=1e-4,
    data_format="NHWC",
    is_training=True,
    exponential_avg_factor=1.0,
    **kwargs,
):
    ori_dtype = x.dtype

    x = x.astype("float32")
    scale = scale.astype("float32")
    offset = offset.astype("float32")

    if mean is not None:
        mean = mean.astype("float32")
    else:
        mean = np.zeros(scale.shape, dtype=np.float32)
    if variance is not None:
        variance = variance.astype("float32")
    else:
        variance = np.zeros(scale.shape, dtype=np.float32)

    x_nc = _to_nc_format(x, data_format)
    nc_shape = x_nc.shape

    x_flat, n_spatial = _flatten_spatial(x_nc)

    invstd = 1.0 / np.sqrt(variance + epsilon)

    if not bool(is_training):
        y_flat = (x_flat - mean.reshape(1, -1, 1)) * invstd.reshape(
            1, -1, 1
        ) * scale.reshape(1, -1, 1) + offset.reshape(1, -1, 1)

        y_nc = _unflatten_spatial(y_flat, nc_shape)
        output = _from_nc_format(y_nc, data_format)
        output = output.astype(ori_dtype, copy=False)
        return output, mean, variance, mean, variance, None

    mean_per_ch = x_flat.mean(axis=(0, 2))
    pop_var_per_ch = x_flat.var(axis=(0, 2))

    if n_spatial > 1:
        bessel_correction = float(n_spatial) / float(n_spatial - 1)
        batch_var_bessel = pop_var_per_ch * bessel_correction
    else:
        batch_var_bessel = np.full_like(pop_var_per_ch, np.nan)

    invstd_per_ch = 1.0 / np.sqrt(pop_var_per_ch + epsilon)

    if exponential_avg_factor != 1.0:
        batch_var_out = (
            exponential_avg_factor * batch_var_bessel
            + (1.0 - exponential_avg_factor) * variance
        )
        batch_mean_out = (
            exponential_avg_factor * mean_per_ch + (1.0 - exponential_avg_factor) * mean
        )
    else:
        batch_var_out = batch_var_bessel
        batch_mean_out = mean_per_ch

    y_flat = (x_flat - mean_per_ch.reshape(1, -1, 1)) * invstd_per_ch.reshape(
        1, -1, 1
    ) * scale.reshape(1, -1, 1) + offset.reshape(1, -1, 1)

    y_nc = _unflatten_spatial(y_flat, nc_shape)
    output = _from_nc_format(y_nc, data_format)
    output = output.astype(ori_dtype, copy=False)

    batch_mean_out = batch_mean_out.astype(np.float32, copy=False)
    batch_var_out = batch_var_out.astype(np.float32, copy=False)
    invstd_per_ch = invstd_per_ch.astype(np.float32, copy=False)

    reserve_space_1 = mean_per_ch.astype(np.float32, copy=False)
    reserve_space_2 = invstd_per_ch

    return output, batch_mean_out, batch_var_out, reserve_space_1, reserve_space_2, None
