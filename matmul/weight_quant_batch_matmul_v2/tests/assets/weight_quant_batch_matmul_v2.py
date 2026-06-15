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
import en_dtypes
import ml_dtypes
np_fp4_e2m1 = en_dtypes.float4_e2m1
np_fp4_e1m2 = en_dtypes.float4_e1m2
np_hif8 = en_dtypes.hifloat8
np_mx_scale = en_dtypes.float8_e8m0
np_bfloat16 = ml_dtypes.bfloat16
np_fp8_e4m3 = ml_dtypes.float8_e4m3fn
np_fp8_e5m2 = ml_dtypes.float8_e5m2
np_int4 = ml_dtypes.int4

__golden__ = {
    "kernel": {
        "weight_quant_batch_matmul_v2": "weight_quant_batch_matmul_v2_golden"
    }
}

_FRACTAL_DIMS = {
    "float16":   (16, 16),
    "bfloat16":  (16, 16),
    "float32":   (16, 8),
    "int8":      (16, 32),
    "int4":      (16, 32),
    "float4_e2m1": (16, 32),
}


def weight_quant_batch_matmul_v2_golden(x, weight, antiquant_scale, antiquant_offset=None,
                                        quant_scale=None, quant_offset=None, bias=None, *,
                                        transpose_x: bool = False, transpose_weight: bool = False,
                                        antiquant_group_size: int = 0, dtype: int = -1, **kwargs):
    output_dtypes = kwargs.get('output_dtypes', ['float16'])
    out_dtype_str = output_dtypes[0]

    weight_dtype = kwargs.get('weight_dtype', weight.dtype.name)
    antiquant_scale_dtype = kwargs.get('antiquant_scale_dtype', antiquant_scale.dtype.name)
    x_dtype_str = _dtype_to_str(x.dtype)

    inter_dtype = _get_intermediate_dtype(x_dtype_str)
    is_f8_weight = weight_dtype in ("hifloat8", "float8_e5m2", "float8_e4m3fn")
    is_uint64_scale = antiquant_scale_dtype == "uint64"

    antiquant_mode = _determine_antiquant_mode(
        antiquant_scale_dtype, antiquant_scale, weight_dtype, antiquant_group_size)

    x = x.astype(np.float32)
    weight = weight.astype(np.float32)

    if inter_dtype == np.float16:
        weight = weight.astype(np.float16).astype(np.float32)
    elif inter_dtype == np_bfloat16 and is_f8_weight:
        weight = weight.astype(np_bfloat16).astype(np.float32)

    if transpose_weight:
        axes = _gen_axes_for_transpose(len(weight.shape) - 2, [1, 0])
        weight = np.transpose(weight, axes)

    antiquant_scale_f = antiquant_scale.astype(np.float32)

    if antiquant_mode == "MX" and inter_dtype == np.float16:
        antiquant_scale_f = antiquant_scale_f.astype(np.float16).astype(np.float32)
    elif is_f8_weight and inter_dtype == np_bfloat16:
        antiquant_scale_f = antiquant_scale_f.astype(np_bfloat16).astype(np.float32)

    if is_uint64_scale:
        if antiquant_offset is not None:
            antiquant_offset_f = antiquant_offset.astype(np.float32)
            weight = _truncate(weight + antiquant_offset_f, np.float16)
        else:
            weight = _truncate(weight, np.float16)
    elif antiquant_mode == "MX":
        antiquant_scale_br = np.repeat(antiquant_scale_f, 32, axis=-2)
        k_dim = weight.shape[-2]
        if _ceil_div(k_dim, 32) % 2 != 0:
            antiquant_scale_br = antiquant_scale_br[..., :-1, :]
        weight_dims = len(weight.shape)
        weight_pad_len = antiquant_scale_br.shape[-2] - weight.shape[-2]
        if weight_pad_len > 0:
            weight = np.pad(weight,
                            [(0, 0)] * (weight_dims - 2) + [(0, weight_pad_len)] + [(0, 0)],
                            mode='constant', constant_values=0)
        weight = _truncate(weight * antiquant_scale_br, inter_dtype)

    elif antiquant_mode == "G":
        if antiquant_group_size <= 0:
            raise ValueError(f"antiquant_group_size must be > 0 in G mode, got {antiquant_group_size}")
        weight = weight.copy()
        antiquant_offset_f = None
        if antiquant_offset is not None:
            antiquant_offset_f = antiquant_offset.astype(np.float32)
            antiquant_offset_f = _truncate(antiquant_offset_f, inter_dtype)
        k_size = weight.shape[-2]
        num_groups = _ceil_div(k_size, antiquant_group_size)
        for g_idx in range(num_groups):
            k_start = g_idx * antiquant_group_size
            k_end = min((g_idx + 1) * antiquant_group_size, k_size)
            if antiquant_offset_f is not None:
                add_result = _truncate(
                    weight[..., k_start:k_end, :] + antiquant_offset_f[g_idx:g_idx+1, :], inter_dtype)
                weight[..., k_start:k_end, :] = \
                    _truncate(add_result * antiquant_scale_f[g_idx:g_idx+1, :], inter_dtype)
            else:
                weight[..., k_start:k_end, :] = \
                    _truncate(
                        weight[..., k_start:k_end, :] * antiquant_scale_f[g_idx:g_idx+1, :], inter_dtype)

    else:
        if antiquant_offset is not None:
            antiquant_offset_f = antiquant_offset.astype(np.float32)
            antiquant_offset_f = _truncate(antiquant_offset_f, inter_dtype)
            add_result = _truncate(weight + antiquant_offset_f, inter_dtype)
            weight = _truncate(add_result * antiquant_scale_f, inter_dtype)
        else:
            weight = _truncate(weight * antiquant_scale_f, inter_dtype)

    if transpose_x:
        axes = _gen_axes_for_transpose(len(x.shape) - 2, [1, 0])
        x = np.transpose(x, axes)

    x = _truncate(x, inter_dtype)
    weight = _truncate(weight, inter_dtype)

    out = np.matmul(x, weight)

    if is_uint64_scale:
        deq_scale_f = _u64_to_deq_scale(antiquant_scale)
        deq_scale_f = deq_scale_f.astype(np.float16).astype(np.float32)
        deq_scale_br = deq_scale_f.reshape(1, -1)[:, :out.shape[-1]]
        out = out * deq_scale_br

    if bias is not None:
        out = out + bias.astype(np.float32)

    if x_dtype_str == "bfloat16" and out_dtype_str != "int8":
        out = out.astype(np_bfloat16).astype(np.float32)

    out = _cast_output_dtype(out, out_dtype_str)

    return [out]


class WeightQuantBatchMatmulV2Assets:

    golden = weight_quant_batch_matmul_v2_golden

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


def _get_intermediate_dtype(x_dtype_str):
    if x_dtype_str == "bfloat16":
        return np_bfloat16
    elif x_dtype_str == "float16":
        return np.float16
    return None


def _truncate(arr, inter_dtype):
    if inter_dtype is None:
        return arr
    return arr.astype(inter_dtype).astype(np.float32)


def _u64_to_deq_scale(u64_scale):
    shape = u64_scale.shape
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(shape)


def _ceil_div(a, b):
    if b == 0:
        return 0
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