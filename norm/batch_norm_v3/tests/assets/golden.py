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

__golden__ = {"kernel": {"batch_norm_v3": "batch_norm_v3_golden"}}


_POS_INF_F32 = np.float32(3.4028234663852886e38)


def _fma32(a, b, c):
    return np.float32(np.float64(a) + np.float64(b) * np.float64(c))


def _compute_rstd_nr(var, epsilon):
    var_adj = np.float32(var + epsilon)
    var_adj = np.maximum(var_adj, np.float32(-99.99))

    r = np.float32(np.float32(1.0) / var_adj)
    y = np.float32(np.sqrt(r))

    t = np.float32(np.float32(-0.5) * var_adj)
    t = np.float32(t * y)
    t1 = _fma32(np.float32(1.5), t, y)
    rstd = np.float32(y * t1)

    t3 = np.float32(np.float32(-1.0) * var_adj)
    s = _fma32(np.float32(1.0), t3, r)
    t4 = np.float32(np.float32(-1.0) * rstd)
    r = _fma32(r, t4, rstd)
    s = _fma32(s, var_adj, r)
    s = np.float32(s * rstd)
    rstd = _fma32(rstd, s, np.float32(0.5))

    rstd = np.where(var_adj == _POS_INF_F32, np.float32(0.0), rstd)
    rstd = np.where(var_adj == np.float32(0.0), _POS_INF_F32, rstd)

    return rstd


def _reshape_per_channel(arr, x_ndim):
    shape = [1] + [arr.shape[0]] + [1] * (x_ndim - 2)
    return arr.reshape(shape)


def _compute_infer_y(x, mean, gamma, beta, rstd):
    mean_bc = _reshape_per_channel(mean, x.ndim)
    gamma_bc = _reshape_per_channel(gamma, x.ndim)
    rstd_bc = _reshape_per_channel(rstd, x.ndim)
    beta_bc = _reshape_per_channel(beta, x.ndim)
    temp = np.float32(x - mean_bc)
    temp = np.float32(temp * gamma_bc)
    temp = np.float32(temp * rstd_bc)
    y = np.float32(temp + beta_bc)
    return y


def _prepare_for_batch_norm(x, data_format):
    is_5d = x.ndim == 5
    if data_format == "NHWC":
        x = np.transpose(x, (0, 3, 1, 2))
    elif data_format == "NDHWC":
        x = np.transpose(x, (0, 4, 1, 2, 3))
    elif data_format == "NCDHW":
        pass
    elif data_format == "NCHW":
        pass
    elif data_format == "ND":
        pass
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


def batch_norm_v3_golden(
    x,
    weight,
    bias,
    running_mean,
    running_var,
    *,
    epsilon=1e-5,
    momentum=0.1,
    is_training=True,
    **kwargs,
):
    """
    Golden function for batch_norm_v3.
    All the parameters (names and order) follow @batch_norm_v3_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensors: y, running_mean_out, running_var_out, save_mean, save_rstd
    """
    import torch

    ori_dtype = x.dtype
    data_format = (
        kwargs.get("input_formats", ["ND"])[0]
        if "input_formats" in kwargs
        else kwargs.get("data_format", "NCHW")
    )
    output_dtypes = kwargs.get("output_dtypes", None)

    x = x.astype("float32")
    weight = weight.astype("float32")
    bias = bias.astype("float32")
    running_mean = running_mean.astype("float32")
    running_var = running_var.astype("float32")

    x, original_shape, is_5d = _prepare_for_batch_norm(x, data_format)

    x_t = torch.from_numpy(x.copy())
    weight_t = torch.from_numpy(weight.copy())
    bias_t = torch.from_numpy(bias.copy())
    mean_t = torch.from_numpy(running_mean.copy())
    var_t = torch.from_numpy(running_var.copy())

    if is_training:
        output_t, save_mean_t, save_invstd_t = torch.ops.aten.native_batch_norm(
            x_t,
            weight_t,
            bias_t,
            mean_t,
            var_t,
            training=True,
            momentum=float(momentum),
            eps=float(epsilon),
        )
        save_mean = save_mean_t.detach().cpu().numpy().astype(np.float32, copy=False)
        save_rstd = save_invstd_t.detach().cpu().numpy().astype(np.float32, copy=False)
        running_mean_out = mean_t.detach().cpu().numpy()
        running_var_out = var_t.detach().cpu().numpy()
        output = output_t.detach().cpu().numpy()
        output = _restore_from_batch_norm(output, original_shape, data_format, is_5d)
    else:
        rstd = _compute_rstd_nr(running_var, np.float32(epsilon))
        output = _compute_infer_y(x, running_mean, weight, bias, rstd)
        output = _restore_from_batch_norm(output, original_shape, data_format, is_5d)
        save_mean = None
        save_rstd = None
        running_mean_out = running_mean.copy()
        running_var_out = running_var.copy()

    output = output.astype(ori_dtype, copy=False)

    running_mean_dtype = (
        _np_dtype_from_str(output_dtypes[1])
        if output_dtypes and len(output_dtypes) > 1
        else np.float32
    )
    running_var_dtype = (
        _np_dtype_from_str(output_dtypes[2])
        if output_dtypes and len(output_dtypes) > 2
        else np.float32
    )
    save_mean_dtype = (
        _np_dtype_from_str(output_dtypes[3])
        if output_dtypes and len(output_dtypes) > 3
        else np.float32
    )
    save_rstd_dtype = (
        _np_dtype_from_str(output_dtypes[4])
        if output_dtypes and len(output_dtypes) > 4
        else np.float32
    )

    running_mean_out = running_mean_out.astype(running_mean_dtype, copy=False)
    running_var_out = running_var_out.astype(running_var_dtype, copy=False)
    save_mean = (
        save_mean.astype(save_mean_dtype, copy=False) if save_mean is not None else None
    )
    save_rstd = (
        save_rstd.astype(save_rstd_dtype, copy=False) if save_rstd is not None else None
    )

    return output, running_mean_out, running_var_out, save_mean, save_rstd
