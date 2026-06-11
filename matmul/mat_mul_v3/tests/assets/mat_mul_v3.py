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
from ml_dtypes import bfloat16

_FRACTAL_DIMS = {
    "float16":   (16, 16),
    "bfloat16":  (16, 16),
    "float32":   (16, 8),
    "int8":      (16, 32),
}


class MatMulV3Assets:
    """mat_mul_v3 算子的全部资产（每个都是可选的）"""

    def golden(x1, x2, bias=None, offset_w=None, *, transpose_x1=False,
               transpose_x2=False, offset_x=0, impl_mode=0, **kwargs):
        x1_dtype = x1.dtype
        x2_dtype = x2.dtype

        if impl_mode == 64 and x1_dtype == np.float32:
            x1 = _hf32_truncate(x1)
            x2 = _hf32_truncate(x2)

        if x1_dtype in (np.float16, bfloat16):
            x1 = x1.astype(np.float32)
            x2 = x2.astype(np.float32)
            bias_comp_dtype = np.float32
        elif x1_dtype == np.float32:
            x1 = x1.astype(np.float64)
            x2 = x2.astype(np.float64)
            bias_comp_dtype = np.float64
        else:
            x1 = x1.astype(np.float64)
            x2 = x2.astype(np.float64)
            bias_comp_dtype = np.float64

        if transpose_x1:
            x1 = np.swapaxes(x1, -2, -1)
        if transpose_x2:
            x2 = np.swapaxes(x2, -2, -1)

        out = np.matmul(x1, x2)

        if bias is not None:
            bias = bias.astype(bias_comp_dtype)
            out = out + bias

        output_dtypes = kwargs.get("output_dtypes", None)
        if output_dtypes is not None:
            out = _cast_output_dtype(out, output_dtypes[0])

        return [out]

    class ThirdPartyImpl:
        def __init__(self, *, transpose_x1=False, transpose_x2=False,
                     offset_x=0, impl_mode=0, **kwargs):
            self.transpose_x1 = transpose_x1
            self.transpose_x2 = transpose_x2
            self.impl_mode = impl_mode

        def __call__(self, x1, x2, bias=None, offset_w=None, **kwargs):
            import torch

            low_prec = (torch.float16, torch.bfloat16)

            if self.impl_mode == 64 and x1.dtype == torch.float32:
                x1 = _hf32_truncate_torch(x1)
                x2 = _hf32_truncate_torch(x2)

            if x1.dtype in low_prec or x2.dtype in low_prec:
                x1 = x1.to(torch.float32) if x1.dtype in low_prec else x1
                x2 = x2.to(torch.float32) if x2.dtype in low_prec else x2
                bias_comp_dtype = torch.float32
            else:
                x1 = x1.to(torch.float64)
                x2 = x2.to(torch.float64)
                bias_comp_dtype = torch.float64

            if self.transpose_x1:
                x1 = x1.transpose(-2, -1)
            if self.transpose_x2:
                x2 = x2.transpose(-2, -1)

            out = torch.matmul(x1, x2)

            if bias is not None:
                bias = bias.to(bias_comp_dtype)
                out = out + bias

            output_dtypes = kwargs.get("output_dtypes", None)
            if output_dtypes is not None:
                dtype_map = {
                    "float16": torch.float16,
                    "float32": torch.float32,
                    "bfloat16": torch.bfloat16,
                }
                target = dtype_map.get(output_dtypes[0])
                if target is not None:
                    out = out.to(target)

            return [out]

    third_party = {"torch": ThirdPartyImpl}

    def customize_inputs(x1, x2, bias=None, offset_w=None, *, transpose_x1=False,
                         transpose_x2=False, offset_x=0, impl_mode=0, **kwargs):
        if kwargs.get("x2_format") == "FRACTAL_NZ":
            x2_dtype_str = _dtype_to_str(x2.dtype)
            ori_shape = kwargs.get("x2_ori_shape", None)
            x2 = _nz_to_nd(x2, x2_dtype_str, ori_shape)
        return x1, x2, bias, offset_w

    def pre_compare(*outputs, **kwargs):
        y_dtype_str = kwargs.get("y_dtype_str", None)
        if kwargs.get("y_format") == "FRACTAL_NZ" and y_dtype_str is not None:
            converted = []
            for out in outputs:
                if out is not None:
                    converted.append(_nd_to_fractal_nz(out, y_dtype_str))
                else:
                    converted.append(out)
            return converted
        if kwargs.get("npu_y_format") == "FRACTAL_NZ" and y_dtype_str is not None:
            converted = []
            for out in outputs:
                if out is not None:
                    converted.append(_nz_to_nd(out, y_dtype_str))
                else:
                    converted.append(out)
            return converted
        return list(outputs)

    tolerance = {
        "float32": {"standard": "IsClose", "rtol": 1e-4, "atol": 1e-4},
        "hf32": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 1.0,
            "max_re_rtol": 5.0,
            "rmse_rtol": 1.0,
            "small_value": 0.001,
            "small_value_atol": 1e-4,
        },
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
    }


def _hf32_truncate(arr):
    int_view = arr.view(np.int32)
    truncated = (((int_view >> 11) + 1) >> 1) << 12
    return truncated.view(np.float32)


def _hf32_truncate_torch(tensor):
    int_view = tensor.contiguous().view(torch.int32)
    truncated = (((int_view >> 11) + 1) >> 1) << 12
    return truncated.view(torch.float32)


def _nz_to_nd(data, dtype_str, ori_shape=None):
    m0, n0 = _FRACTAL_DIMS.get(dtype_str, (16, 16))
    shape = data.shape
    batch_dims = len(shape) - 4
    perm = list(range(batch_dims)) + [batch_dims + 1, batch_dims + 2, batch_dims + 0, batch_dims + 3]
    data = np.transpose(data, perm)
    m1 = shape[batch_dims + 1]
    m0_actual = shape[batch_dims + 2]
    n1 = shape[batch_dims + 0]
    n0_actual = shape[batch_dims + 3]
    data = data.reshape(*shape[:batch_dims], m1 * m0_actual, n1 * n0_actual)
    if ori_shape is not None:
        target_M = ori_shape[-2]
        target_N = ori_shape[-1]
        data = data[..., :target_M, :target_N]
    return data


def _nd_to_fractal_nz(data, dtype_str):
    m0, n0 = _FRACTAL_DIMS.get(dtype_str, (16, 16))
    M, N = data.shape[-2], data.shape[-1]
    m1 = (M + m0 - 1) // m0
    n1 = (N + n0 - 1) // n0
    padded_M = m1 * m0
    padded_N = n1 * n0
    pad_width = [(0, 0)] * (len(data.shape) - 2) + [(0, padded_M - M), (0, padded_N - N)]
    data = np.pad(data, pad_width, mode="constant")
    data = data.reshape(*data.shape[:-2], m1, m0, n1, n0)
    batch_dims = len(data.shape) - 4
    perm = list(range(batch_dims)) + [batch_dims + 2, batch_dims + 0, batch_dims + 1, batch_dims + 3]
    data = np.transpose(data, perm)
    return data


def _dtype_to_str(dtype):
    dtype_map = {
        np.float16: "float16",
        np.float32: "float32",
        np.float64: "float64",
        np.int8: "int8",
        np.int32: "int32",
        bfloat16: "bfloat16",
    }
    return dtype_map.get(dtype, str(dtype))


def _cast_output_dtype(arr, dtype_name):
    dtype_map = {"float16": np.float16, "float32": np.float32, "bfloat16": bfloat16}
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)