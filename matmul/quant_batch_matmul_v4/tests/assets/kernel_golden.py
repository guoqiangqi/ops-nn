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
"""
quant_batch_matmul_v4 kernel golden implementation.

This module contains V4 kernel compute functions and TestSpec class.
"""

import os
import sys
import numpy as np

# Import common utilities
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st"
    ),
)
from matmul_golden_util import (
    nz_to_nd,
    dtype_to_str,
    cast_output_dtype,
    gen_axes_for_transpose,
    get_effective_group_size,
    u64_to_deq_scale,
    transpose_last_two_dims,
    np_bfloat16,
    sanitize_e8m0_scale,
    generate_u64_scale,
)


# ============================================================================
# V4-specific quantization mode determination
# ============================================================================


def determine_quant_mode(x1, x2, x1_scale, x2_scale, y_scale, x2_offset, group_size):
    """根据输入参数的 dtype 和 shape 判断量化模式。

    返回: "MX", "T_CG", "PER_GROUP", "TC_FP8FP4", "PACKED_TC", "K_C", "BLOCK_QUANT", "K_G_NONSYM"
    """
    x1_dt = dtype_to_str(x1.dtype)
    x2_dt = dtype_to_str(x2.dtype)
    x1s_dt = dtype_to_str(x1_scale.dtype) if x1_scale is not None else None
    x2s_dt = dtype_to_str(x2_scale.dtype) if x2_scale is not None else None

    # 1. MX: E8M0 scale
    if x1s_dt == "float8_e8m0" or x2s_dt == "float8_e8m0":
        return "MX"

    # 2. K-G non-symmetric: INT4×INT4 + x2Offset
    if x1_dt == "int4" and x2_dt == "int4" and x2_offset is not None:
        return "K_G_NONSYM"

    # 3. Block quant: scale ndim == x ndim (both FLOAT32, FP8/HIF8 inputs)
    if (
        x1_scale is not None
        and x2_scale is not None
        and x1s_dt == "float32"
        and x2s_dt == "float32"
        and x1_scale.ndim == x1.ndim
        and x2_scale.ndim == x2.ndim
        and x1_dt in ("float8_e4m3fn", "float8_e5m2", "hifloat8")
    ):
        return "BLOCK_QUANT"

    # 4. T-CG: FP8×FP4 + yScale
    if (
        y_scale is not None
        and x1_dt in ("float8_e4m3fn", "float8_e5m2")
        and x2_dt == "float4_e2m1"
    ):
        return "T_CG"

    # 5. PER_GROUP: FP8×FP4 + groupSize > 0
    if (
        group_size > 0
        and x1_dt in ("float8_e4m3fn", "float8_e5m2")
        and x2_dt == "float4_e2m1"
    ):
        return "PER_GROUP"

    # 6. Packed TC: UINT64/INT64 x2Scale
    if x2s_dt in ("uint64", "int64"):
        return "PACKED_TC"

    # 7. K-C: INT×INT + FLOAT32 x1Scale
    if x1_dt in ("int8", "int4") and x2_dt in ("int8", "int4") and x1s_dt == "float32":
        return "K_C"

    # 8. TC_FP8FP4: FP8×FP4 + BF16/FP16 x2Scale (no group, no yScale)
    if x1_dt in ("float8_e4m3fn", "float8_e5m2") and x2_dt == "float4_e2m1":
        return "TC_FP8FP4"

    # 9. Fallback: treat as PACKED_TC (V3 T-C dynamic with FLOAT x2Scale)
    return "PACKED_TC"


# ============================================================================
# V4 compute functions
# ============================================================================


def compute_mx(
    x1,
    x2,
    x1_scale,
    x2_scale,
    bias,
    transpose_x1,
    transpose_x2,
    group_size,
    out_dtype_str,
):
    """MX (Microscaling FP) 量化模式计算。

    量化模式：
    - MX: 使用 float8_e8m0 格式的 scale，每 32 个元素共享一个 scale

    计算流程：
    1. x1/x2/x1_scale/x2_scale 转 fp32
    2. 3D scale reshape 为 2D
    3. 转置 (若 transpose_x1/transpose_x2)，scale 同步转置
    4. scale 沿 K 轴 repeat×group_size，预乘到 x1/x2
    5. matmul(x1, x2)
    6. + bias (FP32 opt)
    7. cast 到 out_dtype
    """
    x1_f = x1.astype(np.float32)
    x2_f = x2.astype(np.float32)
    x1_scale_f = x1_scale.astype(np.float32)
    x2_scale_f = x2_scale.astype(np.float32)

    gs = get_effective_group_size(group_size)

    if x1_scale_f.ndim == 3:
        x1_scale_f = x1_scale_f.reshape(x1_scale_f.shape[0], -1)
    if x2_scale_f.ndim == 3:
        x2_scale_f = x2_scale_f.reshape(x2_scale_f.shape[0], -1)

    if transpose_x1:
        axes = gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
        x1_f = np.transpose(x1_f, axes)
        axes_s = gen_axes_for_transpose(len(x1_scale_f.shape) - 2, [1, 0])
        x1_scale_f = np.transpose(x1_scale_f, axes_s)
    if transpose_x2:
        axes = gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
        x2_f = np.transpose(x2_f, axes)
        axes_s = gen_axes_for_transpose(len(x2_scale_f.shape) - 2, [1, 0])
        x2_scale_f = np.transpose(x2_scale_f, axes_s)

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

    out = np.matmul(x1_f, x2_f)

    if bias is not None:
        out = out + bias.astype(np.float32)

    return cast_output_dtype(out, out_dtype_str)


def compute_t_cg(
    x1,
    x2,
    x2_scale,
    y_scale,
    bias,
    transpose_x1,
    transpose_x2,
    group_size,
    out_dtype_str,
):
    """T_CG / PER_GROUP (FP8×FP4) 量化模式计算。

    量化模式：
    - T_CG: x1Scale=null, x2Scale=BF16/FP16, yScale=UINT64
    - PER_GROUP: x1Scale=null, x2Scale=BF16/FP16, groupSize>0

    计算流程：
    1. x2(float4_e2m1) 转 fp32, x2_scale 转 fp32
    2. 转置 x2 和 x2_scale (若 transpose_x2)
    3. x2_scale 沿 K 轴 repeat×group_size, 预乘到 x2
    4. vcvt 模拟: x2_deq → bfloat16 → fp32 → x1_dtype → fp32
    5. 转置 x1 (若 transpose_x1)
    6. matmul(x1, x2_deq)
    7. y_scale 后乘 (fixpipe): u64_to_deq_scale 解码 uint64→float32
    8. + bias (FP32 opt)
    9. cast 到 out_dtype
    """
    x1_f = x1.astype(np.float32)
    x2_f = x2.astype(np.float32)
    x2_scale_f = x2_scale.astype(np.float32)

    gs = get_effective_group_size(group_size)

    if transpose_x2:
        axes = gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
        x2_f = np.transpose(x2_f, axes)
        axes_s = gen_axes_for_transpose(len(x2_scale_f.shape) - 2, [1, 0])
        x2_scale_f = np.transpose(x2_scale_f, axes_s)

    x2_scale_br = np.repeat(x2_scale_f, gs, axis=-2)
    k_dim = x2_f.shape[-2]
    if x2_scale_br.shape[-2] > k_dim:
        x2_scale_br = x2_scale_br[..., :k_dim, :]

    x2_deq = x2_f * x2_scale_br
    x2_deq = (
        x2_deq.astype(np_bfloat16)
        .astype(np.float32)
        .astype(x1.dtype)
        .astype(np.float32)
    )

    if transpose_x1:
        axes = gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
        x1_f = np.transpose(x1_f, axes)

    out = np.matmul(x1_f, x2_deq)

    if y_scale is not None:
        deq_scale = u64_to_deq_scale(y_scale)
        deq_scale_br = deq_scale.reshape(1, -1)[:, : out.shape[-1]]
        out = out * deq_scale_br

    if bias is not None:
        out = out + bias.astype(np.float32)

    return cast_output_dtype(out, out_dtype_str)


def compute_tc_fp8fp4(
    x1, x2, x2_scale, y_scale, bias, transpose_x1, transpose_x2, out_dtype_str
):
    """PerTensor/PerChannel (FP8×FP4) 量化模式计算。

    量化模式：
    - PER_TENSOR: x2Scale.size == 1
    - PER_CHANNEL: x2Scale.size == N

    计算流程：
    1. x2(float4_e2m1) 转 fp32, x2_scale(bf16/fp16/fp32) 转 fp32
    2. 转置 x2 (若 transpose_x2)
    3. 反量化: x2_deq = x2 * x2_scale (标量广播 或 per-N-channel)
    4. vcvt 模拟: x2_deq → bfloat16 → fp32 → x1_dtype → fp32
    5. 转置 x1 (若 transpose_x1)
    6. matmul(x1, x2_deq)
    7. y_scale 后乘 (fixpipe)
    8. + bias (FP32 opt)
    9. cast 到 out_dtype
    """
    x1_f = x1.astype(np.float32)
    x2_f = x2.astype(np.float32)
    x2_scale_f = x2_scale.astype(np.float32)

    if transpose_x2:
        axes = gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
        x2_f = np.transpose(x2_f, axes)

    if x2_scale_f.size > 1:
        x2_deq = x2_f * x2_scale_f.reshape(1, -1)
    else:
        x2_deq = x2_f * x2_scale_f.reshape(-1)[0]

    x2_deq = (
        x2_deq.astype(np_bfloat16)
        .astype(np.float32)
        .astype(x1.dtype)
        .astype(np.float32)
    )

    if transpose_x1:
        axes = gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
        x1_f = np.transpose(x1_f, axes)

    out = np.matmul(x1_f, x2_deq)

    if y_scale is not None:
        deq_scale = u64_to_deq_scale(y_scale)
        deq_scale_br = deq_scale.reshape(1, -1)[:, : out.shape[-1]]
        out = out * deq_scale_br

    if bias is not None:
        out = out + bias.astype(np.float32)

    return cast_output_dtype(out, out_dtype_str)


def compute_k_c(
    x1, x2, x1_scale, x2_scale, bias, transpose_x1, transpose_x2, out_dtype_str
):
    """K_C (INT×INT per-token) 量化模式计算。

    量化模式：
    - K_C: x1=INT8/INT4, x2=INT8/INT4, x1Scale=FLOAT32 [M], x2Scale=FLOAT32 [N]

    计算流程：
    1. x1/x2 转 int32, matmul (int32 累加)
    2. 转置 (若 transpose_x1/transpose_x2)
    3. matmul → int32 结果转 float32
    4. x2_scale/x1_scale reshape 对齐, out = matmul * x2_scale * x1_scale
    5. bias 位置: int8 时 bias 在 scale 前加, int4 时 bias 在 scale 后加
    6. cast 到 out_dtype
    """
    x1_dtype_str = dtype_to_str(x1.dtype)
    is_int8 = x1_dtype_str == "int8"

    x1_f = x1.astype(np.int32)
    x2_f = x2.astype(np.int32)

    if transpose_x1:
        axes = gen_axes_for_transpose(len(x1_f.shape) - 2, [1, 0])
        x1_f = np.transpose(x1_f, axes)
    if transpose_x2:
        axes = gen_axes_for_transpose(len(x2_f.shape) - 2, [1, 0])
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

    return cast_output_dtype(out_f, out_dtype_str)


def compute_kg_nonsym(
    x1, x2, x1_scale, x2_scale, x2_offset, transpose_x1, transpose_x2, out_dtype_str
):
    """K_G_NONSYM (INT4×INT4 per-group non-symmetric) 量化模式计算。

    量化模式：
    - K-G: x1=INT4, x2=INT4, x1Scale=FLOAT32 [m,1], x2Scale=FLOAT32 [ceil(k/256),n],
           x2Offset=FLOAT16 [ceil(k/256),n]

    计算流程：
    1. x1/x2 转 int32
    2. 转置 x2 (transpose_x2=true)
    3. matmul: mm = x1 @ x2 (int32)
    4. x2_offset 扩展: offset_br = repeat(x2_offset, 256, axis=K)[:K, :N]
    5. offset_mm = x1 @ offset_br (int32 → float32)
    6. out = float32(mm - offset_mm)
    7. out *= float32(x2_scale) * float32(x1_scale)
    8. cast 到 out_dtype (BF16/FP16)
    """
    x1_f = x1.astype(np.int32)
    x2_f = x2.astype(np.int32)

    if transpose_x1:
        x1_f = transpose_last_two_dims(x1_f)
    if transpose_x2:
        x2_f = transpose_last_two_dims(x2_f)

    mm = np.matmul(x1_f, x2_f)

    # Expand x2_offset along K axis
    K = x1_f.shape[-1]
    offset_br = np.repeat(x2_offset.astype(np.float32), 256, axis=-2)
    if offset_br.shape[-2] > K:
        offset_br = offset_br[..., :K, :]

    # Compute x1 @ offset_br
    x1_float = x1_f.astype(np.float32)
    offset_mm = np.matmul(x1_float, offset_br)

    out = mm.astype(np.float32) - offset_mm

    # Apply scales
    x1_scale_f = x1_scale.astype(np.float32)
    x2_scale_f = x2_scale.astype(np.float32)

    # x1_scale: [m, 1] → [m, 1] for broadcasting
    # x2_scale: [ceil(k/256), n] → [1, n] for broadcasting (per-channel on N)
    if x1_scale_f.ndim == 2:
        x1_scale_f = x1_scale_f.reshape(1, -1, 1)  # [1, M, 1]
    if x2_scale_f.ndim == 2:
        x2_scale_f = x2_scale_f.reshape(1, 1, -1)  # [1, 1, N]

    out = out * x2_scale_f * x1_scale_f

    return cast_output_dtype(out, out_dtype_str)


def qbmmv4_kernel_compute(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    y_scale=None,
    x1_offset=None,
    x2_offset=None,
    y_offset=None,
    x2_table=None,
    *,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    dtype: int = -1,
    compute_type: int = -1,
    group_size: int = -1,
    **kwargs,
):
    """quant_batch_matmul_v4 的 kernel 级别 numpy 模拟计算。

    根据量化模式分发到对应的计算函数：
    - MX: compute_mx (E8M0 scale 预乘)
    - T_CG / PER_GROUP: compute_t_cg (FP8×FP4 per-group + yScale 后乘)
    - TC_FP8FP4: compute_tc_fp8fp4 (FP8×FP4 vcvt 模拟)
    - K_C: compute_k_c (INT×INT float32 scale)
    """
    output_dtypes = kwargs.get("output_dtypes", ["float16"])
    out_dtype_str = output_dtypes[0]

    quant_mode = determine_quant_mode(
        x1, x2, x1_scale, x2_scale, y_scale, x2_offset, group_size
    )

    if quant_mode == "MX":
        out = compute_mx(
            x1,
            x2,
            x1_scale,
            x2_scale,
            bias,
            transpose_x1,
            transpose_x2,
            group_size,
            out_dtype_str,
        )
    elif quant_mode in ("T_CG", "PER_GROUP"):
        out = compute_t_cg(
            x1,
            x2,
            x2_scale,
            y_scale,
            bias,
            transpose_x1,
            transpose_x2,
            group_size,
            out_dtype_str,
        )
    elif quant_mode == "TC_FP8FP4":
        out = compute_tc_fp8fp4(
            x1,
            x2,
            x2_scale,
            y_scale,
            bias,
            transpose_x1,
            transpose_x2,
            out_dtype_str,
        )
    elif quant_mode == "K_C":
        out = compute_k_c(
            x1,
            x2,
            x1_scale,
            x2_scale,
            bias,
            transpose_x1,
            transpose_x2,
            out_dtype_str,
        )
    else:
        raise ValueError(f"Unsupported quant mode for kernel: {quant_mode}")

    return [out]


class QuantBatchMatmulV4TestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        y_scale=None,
        x1_offset=None,
        x2_offset=None,
        y_offset=None,
        x2_table=None,
        *,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        dtype: int = -1,
        compute_type: int = -1,
        group_size: int = -1,
        **kwargs,
    ):
        """Kernel golden: NZ→ND 转换 x2 + 调用 kernel 计算。"""
        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())
        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            x2 = nz_to_nd(x2, ori_shape)

        return qbmmv4_kernel_compute(
            x1,
            x2,
            bias,
            x1_scale,
            x2_scale,
            y_scale,
            x1_offset,
            x2_offset,
            y_offset,
            x2_table,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            dtype=dtype,
            compute_type=compute_type,
            group_size=group_size,
            **kwargs,
        )

    def customize_inputs(
        x1,
        x2,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        y_scale=None,
        x1_offset=None,
        x2_offset=None,
        y_offset=None,
        x2_table=None,
        *,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        dtype: int = -1,
        compute_type: int = -1,
        group_size: int = -1,
        **kwargs,
    ):
        testcase_name = kwargs.get("testcase_name", "unknown")
        input_ranges = kwargs.get("input_ranges", None)

        x1_scale = sanitize_e8m0_scale(x1_scale, 3, input_ranges, testcase_name)
        x2_scale = sanitize_e8m0_scale(x2_scale, 4, input_ranges, testcase_name)

        if y_scale is not None and y_scale.dtype.name == "uint64":
            y_scale = generate_u64_scale(y_scale.shape)

        if x2_scale is not None and x2_scale.dtype.name == "uint64":
            x2_scale = generate_u64_scale(x2_scale.shape)

        return (
            x1,
            x2,
            bias,
            x1_scale,
            x2_scale,
            y_scale,
            x1_offset,
            x2_offset,
            y_offset,
            x2_table,
        )

    def pre_compare(*outputs, **kwargs):
        return list(outputs)

    tolerance = {
        "float32": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 5.0,
            "rmse_rtol": 2.0,
            "small_value": 1e-6,
            "small_value_atol": 1e-9,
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
        "int32": {"standard": "BinaryMatch"},
        "int8": {"standard": "IsClose", "rtol": 0, "atol": 1},
    }


__spec__ = {
    "quant_batch_matmul_v4": QuantBatchMatmulV4TestSpec,
}
