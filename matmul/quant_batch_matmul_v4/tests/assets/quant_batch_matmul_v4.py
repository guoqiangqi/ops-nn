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
        "quant_batch_matmul_v4": "quant_batch_matmul_v4_golden"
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


def quant_batch_matmul_v4_golden(x1, x2, bias=None, x1_scale=None, x2_scale=None,
                                  y_scale=None, x1_offset=None, x2_offset=None,
                                  y_offset=None, x2_table=None, *,
                                  transpose_x1: bool = False, transpose_x2: bool = False,
                                  dtype: int = -1, compute_type: int = -1,
                                  group_size: int = -1, **kwargs):
    output_dtypes = kwargs.get('output_dtypes', ['float16'])
    out_dtype_str = output_dtypes[0]

    x1_dtype_str = _dtype_to_str(x1.dtype)
    x2_dtype_str = _dtype_to_str(x2.dtype)

    quant_mode = _determine_quant_mode(x1, x2, x1_scale, x2_scale, y_scale)

    if quant_mode == "MX":
        x1_f = x1.astype(np.float32)
        x2_f = x2.astype(np.float32)
        x1_scale_f = x1_scale.astype(np.float32)
        x2_scale_f = x2_scale.astype(np.float32)

        gs = _get_effective_group_size(group_size)

        x1_scale_br = np.repeat(x1_scale_f, gs, axis=-1)
        k_dim_x1 = x1_f.shape[-1]
        if x1_scale_br.shape[-1] > k_dim_x1:
            x1_scale_br = x1_scale_br[..., :k_dim_x1]

        x2_scale_br = np.repeat(x2_scale_f, gs, axis=-2)
        k_dim_x2 = x2_f.shape[-2]
        if x2_scale_br.shape[-2] > k_dim_x2:
            x2_scale_br = x2_scale_br[..., :k_dim_x2, :]

        x1_f = x1_f * x1_scale_br
        x2_f = x2_f * x2_scale_br

        if transpose_x1:
            axes = _gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
            x1_f = np.transpose(x1_f, axes)
        if transpose_x2:
            axes = _gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
            x2_f = np.transpose(x2_f, axes)

        out = np.matmul(x1_f, x2_f)

        if bias is not None:
            out = out + bias.astype(np.float32)

        out = _cast_output_dtype(out, out_dtype_str)

    elif quant_mode == "T_CG":
        x1_f = x1.astype(np.float32)
        x2_f = x2.astype(np.float32)
        x2_scale_f = x2_scale.astype(np.float32)

        gs = _get_effective_group_size(group_size)

        x2_scale_br = np.repeat(x2_scale_f, gs, axis=-2)
        k_dim = x2_f.shape[-2]
        if x2_scale_br.shape[-2] > k_dim:
            x2_scale_br = x2_scale_br[..., :k_dim, :]

        x2_deq = x2_f * x2_scale_br

        x2_deq = x2_deq.astype(np_bfloat16).astype(np.float32).astype(np_fp8_e4m3).astype(np.float32)

        if transpose_x1:
            axes = _gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
            x1_f = np.transpose(x1_f, axes)
        if transpose_x2:
            axes = _gen_axes_for_transpose(len(x2_deq.shape) - 2, [1, 0])
            x2_deq = np.transpose(x2_deq, axes)

        out = np.matmul(x1_f, x2_deq)

        if y_scale is not None:
            deq_scale = _u64_to_deq_scale(y_scale)
            deq_scale_br = deq_scale.reshape(1, -1)[:, :out.shape[-1]]
            out = out * deq_scale_br

        if bias is not None:
            out = out + bias.astype(np.float32)

        out = _cast_output_dtype(out, out_dtype_str)

    elif quant_mode == "K_C":
        is_int8 = (x1_dtype_str == "int8")

        x1_f = x1.astype(np.int32)
        x2_f = x2.astype(np.int32)

        if transpose_x1:
            axes = _gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
            x1_f = np.transpose(x1_f, axes)
        if transpose_x2:
            axes = _gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
            x2_f = np.transpose(x2_f, axes)

        out = np.matmul(x1_f, x2_f)
        out_f = out.astype(np.float32)

        x1_scale_f = x1_scale.astype(np.float32)
        x2_scale_f = x2_scale.astype(np.float32)

        batch_dims = len(out_f.shape) - 2
        if len(x2_scale_f.shape) == 1:
            x2_scale_f = x2_scale_f.reshape(*([1] * batch_dims), 1, -1)
        if len(x1_scale_f.shape) == 1:
            x1_scale_f = x1_scale_f.reshape(*([1] * batch_dims), -1, 1)

        if is_int8:
            if bias is not None:
                out_f = out_f + bias.astype(np.float32)
            out_f = out_f * x2_scale_f * x1_scale_f
        else:
            out_f = out_f * x2_scale_f * x1_scale_f
            if bias is not None:
                out_f = out_f + bias.astype(np.float32)

        out = _cast_output_dtype(out_f, out_dtype_str)

    else:
        raise ValueError(f"Unsupported quant mode: {quant_mode}")

    return [out]


class QuantBatchMatmulV4Assets:

    golden = quant_batch_matmul_v4_golden

    def customize_inputs(x1, x2, bias=None, x1_scale=None, x2_scale=None,
                         y_scale=None, x1_offset=None, x2_offset=None,
                         y_offset=None, x2_table=None, *,
                         transpose_x1: bool = False, transpose_x2: bool = False,
                         dtype: int = -1, compute_type: int = -1,
                         group_size: int = -1, **kwargs):
        testcase_name = kwargs.get('testcase_name', '')

        input_formats = kwargs.get('input_formats', [])
        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            x2_dtype_str = _dtype_to_str(x2.dtype)
            ori_shape = kwargs.get('x2_ori_shape', None)
            x2 = _nz_to_nd(x2, x2_dtype_str, ori_shape)

        if transpose_x2 and x2_scale is not None:
            if len(x2_scale.shape) == 3:
                x2_scale = x2_scale.reshape(x2_scale.shape[0], -1)
            axes = _gen_axes_for_transpose(len(x2_scale.shape) - 2, [1, 0])
            x2_scale = np.transpose(x2_scale, axes)

        if y_scale is not None and y_scale.dtype == np.uint64:
            y_scale = _generate_u64_deq_scale(y_scale.shape, testcase_name)

        if x2_scale is not None and x2_scale.dtype == np.uint64:
            x2_scale = _generate_u64_deq_scale(x2_scale.shape, testcase_name + "_x2_scale")

        return x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table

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


def _determine_quant_mode(x1, x2, x1_scale, x2_scale, y_scale):
    x1_dtype = _dtype_to_str(x1.dtype)
    x2_dtype = _dtype_to_str(x2.dtype)

    if x1_scale is not None and x2_scale is not None:
        if _dtype_to_str(x1_scale.dtype) == "float8_e8m0" and _dtype_to_str(x2_scale.dtype) == "float8_e8m0":
            return "MX"

    if x1_dtype == "float8_e4m3fn" and x2_dtype == "float4_e2m1":
        if y_scale is not None and _dtype_to_str(y_scale.dtype) == "uint64":
            return "T_CG"

    if x1_dtype in ("int8", "int4") and x2_dtype in ("int8", "int4"):
        if x1_scale is not None and x2_scale is not None:
            return "K_C"

    raise ValueError(f"Cannot determine quant mode: x1={x1_dtype}, x2={x2_dtype}")


def _get_effective_group_size(group_size):
    if group_size < 0:
        return 32
    gsK = group_size & 0xFFFF
    if gsK > 0:
        return gsK
    return 32


def _scale_generate(fp32_array):
    u32 = fp32_array.view(np.uint32).copy()
    u32 &= np.uint32(0xFFFFE000)
    return u32.view(np.float32)


def _u64_to_deq_scale(u64_scale):
    shape = u64_scale.shape
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(shape)


def _generate_u64_deq_scale(shape, testcase_name):
    fp32_vals = np.random.uniform(low=-5, high=5, size=shape).astype(np.float32)
    fp32_deq = _scale_generate(fp32_vals)
    np.save(testcase_name + "_deq_scale.npy", fp32_deq)
    u32_view = fp32_deq.view(np.uint32).copy()
    u64_deq_scale = np.zeros(shape, dtype=np.uint64)
    u64_deq_scale |= u32_view.astype(np.uint64)
    return u64_deq_scale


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
