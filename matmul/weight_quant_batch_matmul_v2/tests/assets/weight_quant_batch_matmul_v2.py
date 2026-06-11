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
import os
import en_dtypes
import ml_dtypes
np_fp4_e2m1 = getattr(en_dtypes, 'float4_e2m1', None) or getattr(ml_dtypes, 'float4_e2m1', np.float32)
np_fp4_e1m2 = getattr(en_dtypes, 'float4_e1m2', None) or getattr(ml_dtypes, 'float4_e1m2', np.float32)
np_hif8 = getattr(en_dtypes, 'hifloat8', None) or getattr(ml_dtypes, 'hifloat8', np.float32)
np_mx_scale = getattr(en_dtypes, 'float8_e8m0', None) or getattr(ml_dtypes, 'float8_e8m0', np.float32)
np_bfloat16 = getattr(en_dtypes, 'bfloat16', None) or ml_dtypes.bfloat16
np_fp8_e4m3 = getattr(en_dtypes, 'float8_e4m3fn', None) or ml_dtypes.float8_e4m3fn
np_fp8_e5m2 = getattr(en_dtypes, 'float8_e5m2', None) or ml_dtypes.float8_e5m2
np_int4 = getattr(en_dtypes, 'int4', None) or ml_dtypes.int4

_FRACTAL_DIMS = {
    "float16":   (16, 16),
    "bfloat16":  (16, 16),
    "float32":   (16, 8),
    "int8":      (16, 32),
    "int4":      (16, 32),
    "float4_e2m1": (16, 32),
}


class WeightQuantBatchMatmulV2Assets:
    """weight_quant_batch_matmul_v2 算子的全部资产（每个都是可选的）"""

    def golden(x, weight, antiquant_scale, antiquant_offset=None, quant_scale=None,
               quant_offset=None, bias=None, *, transpose_x: bool = False,
               transpose_weight: bool = False, antiquant_group_size: int = 0,
               dtype: int = -1, **kwargs):
        testcase_name = kwargs.get('testcase_name', '')
        output_dtypes = kwargs.get('output_dtypes', ['float16'])
        out_dtype_str = output_dtypes[0]

        x_dtype = kwargs.get('x_dtype', x.dtype.name)
        weight_dtype = kwargs.get('weight_dtype', weight.dtype.name)
        antiquant_scale_dtype = kwargs.get('antiquant_scale_dtype', antiquant_scale.dtype.name)
        antiquant_offset_dtype = antiquant_offset.dtype.name if antiquant_offset is not None else None
        bias_dtype = bias.dtype.name if bias is not None else None

        antiquant_mode = _determine_antiquant_mode(
            antiquant_scale_dtype, antiquant_scale, weight_dtype, antiquant_group_size)

        trans_w = transpose_weight

        x = _upcast_x(x, x_dtype)
        weight = _upcast_weight(weight, weight_dtype)
        weight = weight.astype(np.float32)

        antiquant_scale_f = antiquant_scale.astype(np.float32)

        if antiquant_mode == "MX":
            antiquant_scale_mx = antiquant_scale.astype(np.float32)
            antiquant_scale_br = np.repeat(antiquant_scale_mx, 32, axis=-2)
            k_dim = weight.shape[-2]
            if _ceil_div(k_dim, 32) % 2 != 0:
                antiquant_scale_br = antiquant_scale_br[:-1, :]
            weight_dims = len(weight.shape)
            weight_pad_len = antiquant_scale_br.shape[-2] - weight.shape[-2]
            if weight_pad_len > 0:
                weight = np.pad(weight,
                                [(0, 0)] * (weight_dims - 2) + [(0, weight_pad_len)] + [(0, 0)],
                                mode='constant', constant_values=0)
            weight = weight * antiquant_scale_br

        elif antiquant_mode == "G":
            antiquant_offset_f = None
            if antiquant_offset is not None:
                antiquant_offset_f = antiquant_offset.astype(np.float32)
            k_size = weight.shape[-2]
            num_groups = _ceil_div(k_size, antiquant_group_size)
            for g_idx in range(num_groups):
                k_start = g_idx * antiquant_group_size
                k_end = min((g_idx + 1) * antiquant_group_size, k_size)
                if antiquant_offset_f is not None:
                    weight[..., k_start:k_end, :] = \
                        (weight[..., k_start:k_end, :] + antiquant_offset_f[g_idx:g_idx+1, :]) \
                        * antiquant_scale_f[g_idx:g_idx+1, :]
                else:
                    weight[..., k_start:k_end, :] = \
                        weight[..., k_start:k_end, :] * antiquant_scale_f[g_idx:g_idx+1, :]

        else:
            if antiquant_offset is not None:
                antiquant_offset_f = antiquant_offset.astype(np.float32)
                weight = (weight + antiquant_offset_f) * antiquant_scale_f
            else:
                weight = weight * antiquant_scale_f

        if trans_w:
            axes = _gen_axes_for_transpose(len(weight.shape) - 2, [1, 0])
            weight = np.transpose(weight, axes)

        out = np.matmul(x, weight)

        if bias is not None:
            out = out + bias.astype(np.float32)

        out = _cast_output_dtype(out, out_dtype_str)

        return [out]

    class ThirdPartyImpl:
        def __init__(self, *, transpose_x: bool = False, transpose_weight: bool = False,
                     antiquant_group_size: int = 0, dtype: int = -1, **kwargs):
            self.transpose_x = transpose_x
            self.transpose_weight = transpose_weight
            self.antiquant_group_size = antiquant_group_size
            self.dtype_attr = dtype

        def __call__(self, x, weight, antiquant_scale, antiquant_offset=None,
                     quant_scale=None, quant_offset=None, bias=None, **kwargs):
            import torch

            output_dtypes = kwargs.get('output_dtypes', ['float16'])
            out_dtype_str = output_dtypes[0]

            x_dtype_str = kwargs.get('x_dtype', 'float16')
            weight_dtype_str = kwargs.get('weight_dtype', 'int8')
            antiquant_scale_dtype_str = kwargs.get('antiquant_scale_dtype', 'float16')

            dtype_map = {
                'float32': torch.float32, 'float16': torch.float16,
                'bfloat16': torch.bfloat16,
            }
            out_torch_dtype = dtype_map.get(out_dtype_str, torch.float32)

            antiquant_mode = _determine_antiquant_mode(
                antiquant_scale_dtype_str, antiquant_scale, weight_dtype_str, self.antiquant_group_size)

            x = x.to(torch.float32)

            if weight_dtype_str in ('float8_e4m3fn', 'float8_e5m2', 'hifloat8',
                                    'float4_e2m1', 'float4_e1m2'):
                weight = weight.to(torch.float32)
            elif weight_dtype_str == 'int4':
                weight = weight.to(torch.int32)
            else:
                weight = weight.to(torch.int32)

            antiquant_scale_f = antiquant_scale.to(torch.float32)

            if antiquant_mode == "MX":
                antiquant_scale_mx = antiquant_scale.to(torch.float32)
                antiquant_scale_br = antiquant_scale_mx.repeat_interleave(32, dim=-2)
                k_dim = weight.shape[-2]
                if _ceil_div(k_dim, 32) % 2 != 0:
                    antiquant_scale_br = antiquant_scale_br[:-1, :]
                weight_pad_len = antiquant_scale_br.shape[-2] - weight.shape[-2]
                if weight_pad_len > 0:
                    weight = torch.nn.functional.pad(weight, (0, 0, 0, weight_pad_len),
                                                      mode='constant', value=0)
                weight = weight * antiquant_scale_br

            elif antiquant_mode == "G":
                antiquant_offset_f = None
                if antiquant_offset is not None:
                    antiquant_offset_f = antiquant_offset.to(torch.float32)
                k_size = weight.shape[-2]
                num_groups = _ceil_div(k_size, self.antiquant_group_size)
                for g_idx in range(num_groups):
                    k_start = g_idx * self.antiquant_group_size
                    k_end = min((g_idx + 1) * self.antiquant_group_size, k_size)
                    if antiquant_offset_f is not None:
                        weight[..., k_start:k_end, :] = \
                            (weight[..., k_start:k_end, :] + antiquant_offset_f[g_idx:g_idx+1, :]) \
                            * antiquant_scale_f[g_idx:g_idx+1, :]
                    else:
                        weight[..., k_start:k_end, :] = \
                            weight[..., k_start:k_end, :] * antiquant_scale_f[g_idx:g_idx+1, :]

            else:
                if antiquant_offset is not None:
                    antiquant_offset_f = antiquant_offset.to(torch.float32)
                    weight = (weight + antiquant_offset_f) * antiquant_scale_f
                else:
                    weight = weight * antiquant_scale_f

            if self.transpose_weight:
                weight = weight.permute(*_gen_axes_for_transpose(len(weight.shape) - 2, [1, 0]))

            out = torch.matmul(x, weight)

            if bias is not None:
                out = out + bias.to(torch.float32)

            out = out.to(out_torch_dtype)

            return [out]

    third_party = {"torch": ThirdPartyImpl}

    def customize_inputs(x, weight, antiquant_scale, antiquant_offset=None, quant_scale=None,
                         quant_offset=None, bias=None, *, transpose_x: bool = False,
                         transpose_weight: bool = False, antiquant_group_size: int = 0,
                         dtype: int = -1, **kwargs):
        if kwargs.get("weight_format") == "FRACTAL_NZ":
            weight_dtype_str = _dtype_to_str(weight.dtype)
            ori_shape = kwargs.get("weight_ori_shape", None)
            weight = _nz_to_nd(weight, weight_dtype_str, ori_shape)
        if antiquant_offset is not None and weight.dtype.name in ("int8", "int4"):
            antiquant_offset = _adjust_antiquant_offset_range(antiquant_offset, weight.dtype.name)
        return x, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias

    def pre_compare(*outputs, **kwargs):
        return list(outputs)

    tolerance = {
        "float32": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 5.0, "rmse_rtol": 2.0,
            "small_value": 1e-6, "small_value_atol": 1e-9,
        },
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 10.0, "rmse_rtol": 2.0,
            "small_value": 0.001, "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 10.0, "rmse_rtol": 2.0,
            "small_value": 0.001, "small_value_atol": 1e-5,
        },
    }


def _unpack_4bits(src, dst_dtype):
    shift = np.array([0, 4], dtype=np.uint8)
    return np.bitwise_and(src.reshape([-1, 1]) >> shift, 0b00001111).view(dst_dtype).reshape([-1])


def _upcast_x(arr, dtype_name):
    if dtype_name in ("float16", "bfloat16"):
        return arr.astype(np.float32)
    return arr.astype(np.float32)


def _upcast_weight(arr, dtype_name):
    if dtype_name == "float4_e2m1":
        if arr.dtype == np.uint8:
            logical_shape = list(arr.shape[:-1]) + [arr.shape[-1] * 2]
            arr = _unpack_4bits(arr, np_fp4_e2m1).reshape(logical_shape)
        return arr.astype(np.float32)
    elif dtype_name == "float4_e1m2":
        if arr.dtype == np.uint8:
            logical_shape = list(arr.shape[:-1]) + [arr.shape[-1] * 2]
            arr = _unpack_4bits(arr, np_fp4_e1m2).reshape(logical_shape)
        return arr.astype(np.float32)
    elif dtype_name in ("float8_e4m3fn", "float8_e5m2", "hifloat8", "float8_e8m0"):
        return arr.astype(np.float32)
    elif dtype_name == "int4":
        if arr.dtype == np.uint8:
            logical_shape = list(arr.shape[:-1]) + [arr.shape[-1] * 2]
            arr = _unpack_4bits(arr, np_int4).reshape(logical_shape)
        return arr.astype(np.int32)
    elif dtype_name == "int8":
        return arr.astype(np.int32)
    elif dtype_name in ("bfloat16", "float16"):
        return arr.astype(np.float32)
    elif dtype_name in ("float32", "float"):
        return arr.astype(np.float32)
    return arr.astype(np.float32)


def _determine_antiquant_mode(antiquant_scale_dtype, antiquant_scale, weight_dtype, antiquant_group_size):
    # 量化模式命名遵循量化介绍.md:
    #   T = PerTensor, C = PerChannel, G = PerGroup, MX = mxFP微缩放(float8_e8m0)
    #
    # 优先级从高到低, 互斥:
    #   1. MX   ── antiquantScale==float8_e8m0
    #   2. G    ── antiquantScale.shape[0]>1 (pergroup, group_size∈[32,k-1]且32倍数)
    #   3. C    ── antiquantScale.shape==(1,n) or (n,)
    #   4. T    ── antiquantScale.shape==(1,) or (1,1)
    if antiquant_scale_dtype == "float8_e8m0":
        return "MX"

    shape = antiquant_scale.shape if hasattr(antiquant_scale, 'shape') else ()

    if len(shape) >= 2 and shape[0] > 1:
        return "G"

    if len(shape) == 1 and shape[0] > 1:
        return "C"
    if len(shape) == 2 and shape[0] == 1 and shape[1] > 1:
        return "C"

    return "T"


def _adjust_antiquant_offset_range(offset, weight_dtype_name):
    if weight_dtype_name == "int8":
        offset = np.clip(np.round(offset), -128, 127).astype(offset.dtype)
    elif weight_dtype_name == "int4":
        offset = np.clip(np.round(offset), -8, 7).astype(offset.dtype)
    return offset


def _ceil_div(a, b):
    return (a + b - 1) // b


def _gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]


def _cast_output_dtype(arr, dtype_name):
    dtype_map = {
        "float16": np.float16, "float32": np.float32, "int32": np.int32,
        "int8": np.int8, "bfloat16": np_bfloat16,
        "hifloat8": np_hif8, "float8_e4m3fn": np_fp8_e4m3,
    }
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def _dtype_to_str(dtype):
    dtype_map = {
        np.float16: "float16", np.float32: "float32", np.float64: "float64",
        np.int8: "int8", np.int32: "int32",
        np_bfloat16: "bfloat16", np_int4: "int4",
        np_fp8_e4m3: "float8_e4m3fn", np_fp8_e5m2: "float8_e5m2",
        np_hif8: "hifloat8", np_mx_scale: "float8_e8m0",
        np_fp4_e2m1: "float4_e2m1", np_fp4_e1m2: "float4_e1m2",
    }
    return dtype_map.get(dtype, str(dtype))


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