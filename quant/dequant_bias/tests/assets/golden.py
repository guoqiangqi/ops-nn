#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at:
# http://www.hiascend.com/en/dist/modelitems/models/b250425b55fe01c39b3502b55/modelitems/b250425b55fe01c39b3502b55/en/legal/CANN+Open+Software+License+Agreement+Version+2.0.html
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

try:
    import ml_dtypes
    BF16_NP = ml_dtypes.bfloat16
except ImportError:
    BF16_NP = None


def _f32_to_fp16(arr):
    return arr.astype(np.float16)


def _f32_to_bf16(arr):
    if BF16_NP is not None:
        return arr.astype(BF16_NP)
    u32 = arr.view(np.uint32)
    lsb = u32 & np.uint32(0xFFFF)
    msb = (u32 >> np.uint32(16)) & np.uint32(0xFFFF)
    round_bit = lsb >> np.uint32(15)
    tie = (lsb & np.uint32(0x7FFF)) == np.uint32(0)
    msb = msb + np.where(tie, msb & np.uint32(1), round_bit).astype(np.uint32)
    result = (msb << np.uint32(16)).view(np.float32)
    return result


def dequant_bias(x, weight_scale, activate_scale, bias, output_dtype=1, **kwargs):
    """
    DequantBias golden implementation.

    Computation formula (matches kernel VF MicroAPI):
        x_f32   = float32(x)                          # int32 -> f32
        ws_f32  = float32(weight_scale)               # bf16/fp32 -> f32
        calc    = x_f32 * ws_f32                      # element-wise mul
        if has_activate:
            calc = calc * float32(activate_scale)     # as is fp32, broadcast [M] -> [M,N]
        if has_bias:
            bias_f32 = float32(bias)                  # same dtype as ws
            calc = calc + bias_f32                    # broadcast [N] -> [M,N]
        y = cast_to_output(calc, output_dtype)        # f32 -> fp16 or bf16

    Inputs:
        x:              int32,  shape [M, N]
        weight_scale:   bf16/fp32, shape [N]
        activate_scale: fp32, shape [M]  (optional, empty tuple if absent)
        bias:           bf16/fp32, shape [N]  (optional, same dtype as weight_scale)
        output_dtype:   1=fp16, 27=bf16
    """
    M, N = x.shape

    has_as = False
    if activate_scale is not None:
        as_arr = np.asarray(activate_scale)
        if as_arr.size > 0 and as_arr.shape == (M,):
            has_as = True

    has_bias = False
    bias_is_int32 = False
    if bias is not None:
        bias_arr = np.asarray(bias)
        if bias_arr.size > 0 and bias_arr.shape == (N,):
            has_bias = True
            bias_is_int32 = (bias_arr.dtype == np.int32)

    if has_bias and bias_is_int32:
        x = x + bias_arr

    x_f32 = x.astype(np.float32, copy=False)
    ws_f32 = weight_scale.astype(np.float32, copy=False)

    calc = x_f32 * ws_f32

    if has_as:
        as_f32 = np.asarray(activate_scale, dtype=np.float32)
        calc = calc * as_f32[:, np.newaxis]

    if has_bias and not bias_is_int32:
        bias_f32 = bias_arr.astype(np.float32, copy=False)
        calc = calc + bias_f32

    if output_dtype == 1:
        return _f32_to_fp16(calc)
    elif output_dtype == 27:
        return _f32_to_bf16(calc)
    else:
        raise ValueError(f"Unsupported output_dtype: {output_dtype}")


__golden__ = {
    "kernel": {
        "dequant_bias": "dequant_bias",
    },
}
