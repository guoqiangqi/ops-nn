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
    "kernel": {
        "dequantize": "dequantize_golden"
    }
}


def dequantize_golden(x, min_range, max_range, mode, *, dtype=None, **kwargs):
    '''
    Kernel golden for dequantize.
    All the parameters follow dequantize_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    ori_dtype = kwargs.get("input_dtypes", ["int8"])[0]
    ori_dtype_str = str(ori_dtype).lower()

    is_unsigned = "uint" in ori_dtype_str
    if "int32" in ori_dtype_str:
        num_bits = 32
    elif "int16" in ori_dtype_str:
        num_bits = 16
    else:
        num_bits = 8

    x_float = x.astype(np.float64)
    min_range = np.broadcast_to(min_range.astype(np.float64), x.shape)
    max_range = np.broadcast_to(max_range.astype(np.float64), x.shape)

    mode_str = str(mode).strip()

    if mode_str == "MIN_COMBINED" or mode_str == "0":
        if is_unsigned:
            in_float = x_float
        else:
            in_float = x_float + (1 << (num_bits - 1))
        range_diff = max_range - min_range
        inv_const = 1.0 / ((1 << num_bits) - 1)
        result = min_range + in_float * range_diff * inv_const

    elif mode_str == "MIN_FIRST" or mode_str == "1":
        if is_unsigned:
            in_float = x_float
        else:
            in_float = x_float + (1 << (num_bits - 1))
        range_diff = max_range - min_range
        inv_const = 1.0 / ((1 << num_bits) - 1)
        result = min_range + in_float * range_diff * inv_const

        if num_bits == 8:
            safe_diff = np.where(range_diff == 0, 1.0, range_diff)
            least_quantize = -np.round(min_range * ((1 << num_bits) - 1) / safe_diff)
            offset = min_range + least_quantize * range_diff * inv_const
            result = result - offset

    elif mode_str == "SCALED" or mode_str == "2":
        if is_unsigned:
            max_fixed = (1 << num_bits) - 1
            min_fixed = 0
            val_scalar = 1.0 / (max_fixed - min_fixed)
        else:
            max_fixed = (1 << (num_bits - 1)) - 1
            min_fixed = -(1 << (num_bits - 1)) + 1
            val_scalar = 2.0 / (max_fixed - min_fixed)
        scale = max_range * val_scalar
        result = x_float * scale

    else:
        raise ValueError(f"Unknown mode: {mode_str}")

    return result.astype(np.float32)
