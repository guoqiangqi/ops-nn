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


__golden__ = {"kernel": {"add_layer_norm_quant": "add_layer_norm_quant_golden"}}


def fused_axis(x_shape, gamma_shape):
    dim_x = len(x_shape)
    dim_gamma = len(gamma_shape)
    if dim_x == dim_gamma:
        reduce_shape = [1]
    else:
        reduce_shape = x_shape[: (dim_x - dim_gamma)]
    N = 1
    D = 1
    for dn in reduce_shape:
        N *= dn
    for dd in gamma_shape:
        D *= dd
    fused_x_shape = [N, D]
    fused_last_shape = [
        D,
    ]
    return fused_x_shape, fused_last_shape, reduce_shape


def dynamic_quant_cpu(x, smooth):
    x = x.type(torch.float32)
    if smooth is None:
        smooth_x = x
    else:
        smooth_x = x * smooth.type(torch.float32)
    x_max = torch.max(torch.abs(smooth_x), axis=-1, keepdim=True)[0]
    local_scale = x_max / 127.0
    sx = smooth_x / local_scale
    gq = torch.round(sx).type(torch.int8)
    return gq, local_scale


def static_quant_cpu(x, scale, offset, div_mode):
    x = x.type(torch.float32)
    scale = scale.type(torch.float32)
    sx = x / scale if div_mode else x * scale
    if offset is not None:
        sx = sx + offset
    rx = torch.round(sx)
    cx = torch.clamp(rx, -128.0, 127.0)
    gq = cx.type(torch.int8)
    return gq


def quant_milan(output_y):
    max_y_0 = torch.max(torch.abs(output_y), axis=-1, keepdim=True)[0]
    out_scales = max_y_0 / 127.0
    x = output_y / out_scales
    y = torch.round(x).type(torch.int8)
    return y.numpy().astype(np.int8), out_scales.numpy().astype(np.float32)


def add_layer_norm_cpu(x1, x2, gamma, beta, bias, eps):
    ori_type = x1.dtype
    if ori_type != torch.float32:
        x1 = x1.type(torch.float32)
        x2 = x2.type(torch.float32)
        gamma = gamma.type(torch.float32)
        beta = beta.type(torch.float32)
        bias = bias.type(torch.float32)
    x = x1 + x2 + bias
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.mean(torch.pow((x - mean), 2), dim=-1, keepdim=True)
    rstd = 1 / torch.sqrt(var + eps)
    y = (x - mean) * rstd * gamma + beta
    if ori_type != torch.float32:
        return y, x.type(ori_type)
    else:
        return y, x


def npt2ptt(npt, dtype, shape):
    if npt is None:
        return None
    str2Type = {
        "bfloat16": torch.bfloat16,
        "int8": torch.int8,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return torch.tensor(npt.view(np.int8)).view(str2Type[dtype]).reshape(shape)


def _is_valid_input(arr):
    if arr is None:
        return False
    if isinstance(arr, np.ndarray) and (arr.size == 0 or arr.shape == ()):
        return False
    return True


def add_layer_norm_quant_golden(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scale1,
    scale2,
    zero_point1,
    zero_point2,
    epsilon: float = 1e-05,
    additional_output: bool = False,
    div_mode: bool = False,
    quant_mode: str = "static",
    **kwargs,
):
    """
    Golden function for add_layer_norm_quant.
    All the parameters (names and order) follow @add_layer_norm_quant_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensors
    """
    dtype_x = str(x1.dtype)

    short_soc_version = kwargs.get("short_soc_version", "")

    if short_soc_version in ["Ascend910B", "Ascend910_93"]:
        if "float16" in dtype_x or "bf16" in dtype_x:
            dtype_hp = np.float32
            dtype_hp_pt = torch.float32
        else:
            dtype_hp = np.float64
            dtype_hp_pt = torch.float64

        x1_tensor = torch.from_numpy(x1.astype(dtype_hp)).type(dtype_hp_pt)
        x2_tensor = torch.from_numpy(x2.astype(dtype_hp)).type(dtype_hp_pt)
        gamma_tensor = torch.from_numpy(gamma.astype(dtype_hp)).type(dtype_hp_pt)
        beta_tensor = torch.from_numpy(beta.astype(dtype_hp)).type(dtype_hp_pt)
        bias_tensor = torch.from_numpy(bias.astype(dtype_hp)).type(dtype_hp_pt)
        s1_tensor = torch.from_numpy(scale1.astype(dtype_hp)).type(dtype_hp_pt)
        s2_tensor = (
            torch.from_numpy(scale2.astype(dtype_hp)).type(dtype_hp_pt)
            if _is_valid_input(scale2)
            else s1_tensor
        )

        x = x1_tensor + x2_tensor + bias_tensor
        mean = torch.mean(x, dim=-1, keepdim=True)
        tensor_var = torch.mean(torch.pow((x - mean), 2), dim=-1, keepdim=True)
        rstd = 1 / torch.sqrt(tensor_var + epsilon)
        y = (x - mean) * rstd * gamma_tensor + beta_tensor

        y = y.type(torch.float32)
        output_y1 = y * s1_tensor.type(torch.float32)
        y1, out_scales1 = quant_milan(output_y1)

        output_y2 = y * s2_tensor.type(torch.float32)
        y2, out_scales2 = quant_milan(output_y2)

        return y1, y2, x.numpy().astype(dtype_x), out_scales1, out_scales2

    else:
        input_dtypes = kwargs.get("input_dtypes", ["float32"] * 9)
        dtype_scale = input_dtypes[5]

        fused_x_shape, fused_last_shape, reduce_shape = fused_axis(
            x1.shape, gamma.shape
        )
        x1_tensor = npt2ptt(x1, dtype_x, fused_x_shape)
        x2_tensor = npt2ptt(x2, dtype_x, fused_x_shape)
        gamma_tensor = npt2ptt(gamma, dtype_x, fused_last_shape)
        beta_tensor = npt2ptt(beta, dtype_x, fused_last_shape)
        if (bias is not None) and (bias.shape == x1.shape):
            bias_tensor = npt2ptt(bias, dtype_x, fused_x_shape)
        else:
            bias_tensor = npt2ptt(bias, dtype_x, fused_last_shape)
        s1_tensor = (
            npt2ptt(scale1, dtype_scale, fused_last_shape)
            if _is_valid_input(scale1)
            else None
        )
        s2_tensor = (
            npt2ptt(scale2, dtype_scale, fused_last_shape)
            if _is_valid_input(scale2)
            else None
        )
        o1_tensor = (
            npt2ptt(zero_point1, dtype_scale, fused_last_shape)
            if _is_valid_input(zero_point1)
            else None
        )
        o2_tensor = (
            npt2ptt(zero_point2, dtype_scale, fused_last_shape)
            if _is_valid_input(zero_point2)
            else None
        )

        yFp32_tensor, x_tensor = add_layer_norm_cpu(
            x1_tensor, x2_tensor, gamma_tensor, beta_tensor, bias_tensor, epsilon
        )

        if quant_mode == "dynamic":
            gq1_tensor, gs1_tensor = dynamic_quant_cpu(yFp32_tensor, s1_tensor)
            gq1 = gq1_tensor.numpy()
            gs1 = gs1_tensor.numpy()
            gx = x_tensor.view(torch.int8).numpy().view(x1.dtype).reshape(x1.shape)

            if s2_tensor is None:
                gq2 = np.ones(x1.shape, dtype=np.int8)
                gs2 = np.ones(gs1.shape, dtype=np.float32)
            else:
                gq2_tensor, gs2_tensor = dynamic_quant_cpu(yFp32_tensor, s2_tensor)
                gq2 = gq2_tensor.numpy()
                gs2 = gs2_tensor.numpy()

            if not additional_output:
                gx = np.ones(x1.shape, dtype=x1.dtype)
            return (
                gq1.reshape(x1.shape),
                gq2.reshape(x1.shape),
                gx.reshape(x1.shape),
                gs1.reshape(reduce_shape),
                gs2.reshape(reduce_shape),
            )
        else:
            gq1_tensor = static_quant_cpu(yFp32_tensor, s1_tensor, o1_tensor, div_mode)

            if s2_tensor is None:
                gq1 = gq1_tensor.numpy()
                gq2 = np.ones(x1.shape, dtype=np.int8)
                x = x_tensor.view(torch.int8).numpy().view(x1.dtype).reshape(x1.shape)
            else:
                gq2_tensor = static_quant_cpu(
                    yFp32_tensor, s2_tensor, o2_tensor, div_mode
                )
                gq1 = gq1_tensor.numpy()
                gq2 = gq2_tensor.numpy()
                x = x_tensor.view(torch.int8).numpy().view(x1.dtype).reshape(x1.shape)

            if additional_output:
                return gq1.reshape(x1.shape), gq2.reshape(x1.shape), x.reshape(x1.shape)
            else:
                return gq1.reshape(x1.shape), gq2.reshape(x1.shape)
