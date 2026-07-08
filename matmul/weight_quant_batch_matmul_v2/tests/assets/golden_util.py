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
import warnings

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


# ============================================================================
# torch <-> numpy 转换工具
# ============================================================================


def torch_to_numpy(tensor):
    import torch

    if tensor is None:
        return None
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return tensor.numpy()


def numpy_to_torch(arr, dtype=None):
    import torch

    if arr is None:
        return None
    if arr.dtype == ml_dtypes.bfloat16:
        t = torch.from_numpy(arr.view(np.int16).copy()).view(torch.bfloat16)
    else:
        t = torch.from_numpy(arr.copy())
    if dtype is not None:
        t = t.to(dtype)
    return t


def torch_dtype_to_str(dtype):
    import torch

    dtype_map = {
        torch.float16: "float16",
        torch.float32: "float32",
        torch.bfloat16: "bfloat16",
        torch.int8: "int8",
        torch.int32: "int32",
    }
    return dtype_map.get(dtype, str(dtype).replace("torch.", ""))


# ============================================================================
# NZ -> ND 转换（自实现，不依赖测试框架）
# ============================================================================


def nz_to_nd(data, target_shape):
    """Convert FRACTAL_NZ format to ND format.

    NZ layout: (A0, A1, ..., An, N1, M1, M0, N0)
    ND layout: (A0, A1, ..., An, M, N)

    where M = (M1-1)*M0 + pad_m, N = (N1-1)*N0 + pad_n
    """
    if len(data.shape) == 4:
        data = np.reshape(data, (1,) + data.shape)
    nd_shape = (1,) + tuple(target_shape)
    data_shape = data.shape
    m, n = nd_shape[-2:]
    N1, M1 = data_shape[-4:-2]
    M0, N0 = data_shape[-2:]
    pad_m = 1 + (m - 1) % M0
    pad_n = 1 + (n - 1) % N0
    # (A, N1, M1, M0, N0) -> (A, M1, M0, N1, N0)
    data = np.reshape(data, (np.prod(data_shape[:-4]),) + data_shape[-4:]).transpose(
        (0, 2, 3, 1, 4)
    )
    main_block = data[:, : M1 - 1, :, : N1 - 1, :]
    part_1 = data[:, M1 - 1, :pad_m, : N1 - 1, :]
    part_2 = data[:, : M1 - 1, :, N1 - 1, :pad_n]
    tail_block = data[:, M1 - 1, :pad_m, N1 - 1, :pad_n]
    # Reshape
    A = data.shape[0]
    main_block = np.reshape(main_block, (A, (M1 - 1) * M0, (N1 - 1) * N0))
    part_1 = np.reshape(part_1, (A, pad_m, (N1 - 1) * N0))
    part_2 = np.reshape(part_2, (A, (M1 - 1) * M0, pad_n))
    tail_block = np.reshape(tail_block, (A, pad_m, pad_n))
    # Concatenate
    main_concat_part1 = np.concatenate((main_block, part_1), axis=1)
    part_2_concat_tail = np.concatenate((part_2, tail_block), axis=1)
    nd = np.concatenate((main_concat_part1, part_2_concat_tail), axis=-1)
    # Reshape
    nd = np.reshape(nd, data_shape[:-4] + (m, n))
    nd = np.reshape(nd, target_shape)
    return nd


# ============================================================================
# 核心 numpy golden 计算
# ============================================================================


def core_golden(
    x,
    weight,
    antiquant_scale,
    antiquant_offset=None,
    quant_scale=None,
    quant_offset=None,
    bias=None,
    *,
    transpose_x: bool = False,
    transpose_weight: bool = False,
    antiquant_group_size: int = 0,
    dtype: int = -1,
    **kwargs,
):
    out_dtype_str = kwargs.get("output_dtypes", ["float16"])[0]
    weight_dtype = dtype_to_str(weight.dtype)
    antiquant_scale_dtype = dtype_to_str(antiquant_scale.dtype)
    x_dtype_str = dtype_to_str(x.dtype)

    inter_dtype = get_intermediate_dtype(x_dtype_str)
    is_f8_weight = weight_dtype in ("hifloat8", "float8_e5m2", "float8_e4m3fn")
    is_packed_scale = antiquant_scale_dtype in ("uint64", "int64")

    antiquant_mode = determine_antiquant_mode(
        antiquant_scale_dtype, antiquant_scale, weight_dtype, antiquant_group_size
    )

    if is_packed_scale:
        y = compute_packed_scale(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            bias,
            inter_dtype,
            transpose_x,
            transpose_weight,
            x_dtype_str,
            out_dtype_str,
        )
    elif antiquant_mode == "MX":
        y = compute_mx(
            x,
            weight,
            antiquant_scale,
            bias,
            inter_dtype,
            transpose_x,
            transpose_weight,
            x_dtype_str,
            out_dtype_str,
        )
    elif antiquant_mode == "G":
        y = compute_pergroup(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            bias,
            inter_dtype,
            is_f8_weight,
            transpose_x,
            transpose_weight,
            antiquant_group_size,
            x_dtype_str,
            out_dtype_str,
        )
    else:
        y = compute_tc(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            bias,
            inter_dtype,
            is_f8_weight,
            transpose_x,
            transpose_weight,
            x_dtype_str,
            out_dtype_str,
        )
    return [y]


def compute_tc(
    x,
    weight,
    antiquant_scale,
    antiquant_offset,
    bias,
    inter_dtype,
    is_f8_weight,
    transpose_x,
    transpose_weight,
    x_dtype_str,
    out_dtype_str,
):
    x_f = x.astype(np.float32)
    weight_f = prepare_weight(weight, inter_dtype, is_f8_weight, transpose_weight)

    antiquant_scale_f = antiquant_scale.astype(np.float32)
    if is_f8_weight and inter_dtype == np_bfloat16:
        antiquant_scale_f = antiquant_scale_f.astype(np_bfloat16).astype(np.float32)
    if transpose_weight and antiquant_scale_f.ndim >= 2:
        antiquant_scale_f = np.transpose(
            antiquant_scale_f,
            gen_axes_for_transpose(len(antiquant_scale_f.shape) - 2, [1, 0]),
        )

    if antiquant_offset is not None:
        offset_f = truncate(antiquant_offset.astype(np.float32), inter_dtype)
        if transpose_weight and offset_f.ndim >= 2:
            offset_f = np.transpose(
                offset_f, gen_axes_for_transpose(len(offset_f.shape) - 2, [1, 0])
            )
        weight_f = truncate(weight_f + offset_f, inter_dtype)
        weight_f = truncate(weight_f * antiquant_scale_f, inter_dtype)
    else:
        weight_f = truncate(weight_f * antiquant_scale_f, inter_dtype)

    if transpose_x:
        x_f = np.transpose(x_f, gen_axes_for_transpose(len(x_f.shape) - 2, [1, 0]))
    x_f = truncate(x_f, inter_dtype)
    weight_f = truncate(weight_f, inter_dtype)

    out = np.matmul(x_f, weight_f)
    return finalize(out, bias, x_dtype_str, out_dtype_str)


def compute_pergroup(
    x,
    weight,
    antiquant_scale,
    antiquant_offset,
    bias,
    inter_dtype,
    is_f8_weight,
    transpose_x,
    transpose_weight,
    antiquant_group_size,
    x_dtype_str,
    out_dtype_str,
):
    x_f = x.astype(np.float32)
    weight_f = prepare_weight(weight, inter_dtype, is_f8_weight, transpose_weight)

    antiquant_scale_f = antiquant_scale.astype(np.float32)
    if is_f8_weight and inter_dtype == np_bfloat16:
        antiquant_scale_f = antiquant_scale_f.astype(np_bfloat16).astype(np.float32)
    if transpose_weight and antiquant_scale_f.ndim >= 2:
        antiquant_scale_f = np.transpose(
            antiquant_scale_f,
            gen_axes_for_transpose(len(antiquant_scale_f.shape) - 2, [1, 0]),
        )

    weight_f = weight_f.copy()
    antiquant_offset_f = None
    if antiquant_offset is not None:
        antiquant_offset_f = truncate(antiquant_offset.astype(np.float32), inter_dtype)
        if transpose_weight and antiquant_offset_f.ndim >= 2:
            antiquant_offset_f = np.transpose(
                antiquant_offset_f,
                gen_axes_for_transpose(len(antiquant_offset_f.shape) - 2, [1, 0]),
            )
    k_size = weight_f.shape[-2]
    num_groups = ceil_div(k_size, antiquant_group_size)
    for g_idx in range(num_groups):
        k_start = g_idx * antiquant_group_size
        k_end = min((g_idx + 1) * antiquant_group_size, k_size)
        if antiquant_offset_f is not None:
            add_result = truncate(
                weight_f[..., k_start:k_end, :]
                + antiquant_offset_f[g_idx : g_idx + 1, :],
                inter_dtype,
            )
            weight_f[..., k_start:k_end, :] = truncate(
                add_result * antiquant_scale_f[g_idx : g_idx + 1, :], inter_dtype
            )
        else:
            weight_f[..., k_start:k_end, :] = truncate(
                weight_f[..., k_start:k_end, :]
                * antiquant_scale_f[g_idx : g_idx + 1, :],
                inter_dtype,
            )

    if transpose_x:
        x_f = np.transpose(x_f, gen_axes_for_transpose(len(x_f.shape) - 2, [1, 0]))
    x_f = truncate(x_f, inter_dtype)
    weight_f = truncate(weight_f, inter_dtype)

    out = np.matmul(x_f, weight_f)
    return finalize(out, bias, x_dtype_str, out_dtype_str)


def compute_mx(
    x,
    weight,
    antiquant_scale,
    bias,
    inter_dtype,
    transpose_x,
    transpose_weight,
    x_dtype_str,
    out_dtype_str,
):
    x_f = x.astype(np.float32)
    weight_f = prepare_weight(weight, inter_dtype, False, transpose_weight)

    antiquant_scale_f = antiquant_scale.astype(np.float32)
    if inter_dtype == np.float16:
        antiquant_scale_f = antiquant_scale_f.astype(np.float16).astype(np.float32)
    if transpose_weight and antiquant_scale_f.ndim >= 2:
        antiquant_scale_f = np.transpose(
            antiquant_scale_f,
            gen_axes_for_transpose(len(antiquant_scale_f.shape) - 2, [1, 0]),
        )

    antiquant_scale_br = np.repeat(antiquant_scale_f, 32, axis=-2)
    k_dim = weight_f.shape[-2]
    scale_k = antiquant_scale_br.shape[-2]

    if scale_k > k_dim:
        if ceil_div(k_dim, 32) % 2 != 0:
            antiquant_scale_br = antiquant_scale_br[..., :-1, :]
        weight_dims = len(weight_f.shape)
        weight_pad_len = antiquant_scale_br.shape[-2] - weight_f.shape[-2]
        if weight_pad_len > 0:
            weight_f = np.pad(
                weight_f,
                [(0, 0)] * (weight_dims - 2) + [(0, weight_pad_len)] + [(0, 0)],
                mode="constant",
                constant_values=0,
            )
    weight_f = truncate(weight_f * antiquant_scale_br, inter_dtype)

    if transpose_x:
        x_f = np.transpose(x_f, gen_axes_for_transpose(len(x_f.shape) - 2, [1, 0]))
    x_f = truncate(x_f, inter_dtype)
    weight_f = truncate(weight_f, inter_dtype)

    out = np.matmul(x_f, weight_f)
    return finalize(out, bias, x_dtype_str, out_dtype_str)


def compute_packed_scale(
    x,
    weight,
    antiquant_scale,
    antiquant_offset,
    bias,
    inter_dtype,
    transpose_x,
    transpose_weight,
    x_dtype_str,
    out_dtype_str,
):
    x_f = x.astype(np.float32)
    weight_f = prepare_weight(weight, inter_dtype, False, transpose_weight)

    if antiquant_offset is not None:
        offset_f = antiquant_offset.astype(np.float32)
        weight_f = truncate(weight_f + offset_f, np.float16)
    else:
        weight_f = truncate(weight_f, np.float16)

    if transpose_x:
        x_f = np.transpose(x_f, gen_axes_for_transpose(len(x_f.shape) - 2, [1, 0]))
    x_f = truncate(x_f, inter_dtype)
    weight_f = truncate(weight_f, inter_dtype)

    out = np.matmul(x_f, weight_f)

    deq_scale_f = u64_to_deq_scale(antiquant_scale)
    deq_scale_f = deq_scale_f.astype(np.float16).astype(np.float32)
    deq_scale_br = deq_scale_f.reshape(1, -1)[:, : out.shape[-1]]
    out = out * deq_scale_br

    return finalize(out, bias, x_dtype_str, out_dtype_str)


# ============================================================================
# 共享辅助函数
# ============================================================================


def prepare_weight(weight, inter_dtype, is_f8_weight, transpose_weight):
    weight_f = weight.astype(np.float32)
    if inter_dtype == np.float16:
        weight_f = weight_f.astype(np.float16).astype(np.float32)
    elif inter_dtype == np_bfloat16 and is_f8_weight:
        weight_f = weight_f.astype(np_bfloat16).astype(np.float32)
    if transpose_weight:
        weight_f = np.transpose(
            weight_f, gen_axes_for_transpose(len(weight_f.shape) - 2, [1, 0])
        )
    return weight_f


def finalize(out, bias, x_dtype_str, out_dtype_str):
    if bias is not None:
        out = out + bias.astype(np.float32)
    if x_dtype_str == "bfloat16" and out_dtype_str != "int8":
        out = out.astype(np_bfloat16).astype(np.float32)
    return cast_output_dtype(out, out_dtype_str)


def determine_antiquant_mode(
    antiquant_scale_dtype, antiquant_scale, weight_dtype, antiquant_group_size
):
    if antiquant_scale_dtype == "float8_e8m0":
        return "MX"
    shape = antiquant_scale.shape if hasattr(antiquant_scale, "shape") else ()
    shape_size = int(np.prod(shape)) if shape else 0
    if shape_size <= 1:
        return "T"
    if antiquant_group_size > 0:
        return "G"
    return "C"


def get_intermediate_dtype(x_dtype_str):
    if x_dtype_str == "bfloat16":
        return np_bfloat16
    elif x_dtype_str == "float16":
        return np.float16
    return None


def truncate(arr, inter_dtype):
    if inter_dtype is None:
        return arr
    return arr.astype(inter_dtype).astype(np.float32)


def u64_to_deq_scale(u64_scale):
    shape = u64_scale.shape
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(shape)


def ceil_div(a, b):
    if b == 0:
        return 0
    return (a + b - 1) // b


def gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]


def cast_output_dtype(arr, dtype_name):
    dtype_map = {
        "float16": np.float16,
        "float32": np.float32,
        "int32": np.int32,
        "int8": np.int8,
        "bfloat16": np_bfloat16,
        "hifloat8": np_hif8,
        "float8_e4m3fn": np_fp8_e4m3,
        "float8_e5m2": np_fp8_e5m2,
    }
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def dtype_to_str(dtype):
    dtype_map = {
        np.float16: "float16",
        np.float32: "float32",
        np.float64: "float64",
        np.int8: "int8",
        np.int32: "int32",
        np.uint64: "uint64",
        np_bfloat16: "bfloat16",
        np_int4: "int4",
        np_fp8_e4m3: "float8_e4m3fn",
        np_fp8_e5m2: "float8_e5m2",
        np_hif8: "hifloat8",
        np_mx_scale: "float8_e8m0",
        np_fp4_e2m1: "float4_e2m1",
        np_fp4_e1m2: "float4_e1m2",
    }
    return dtype_map.get(dtype, str(dtype))


# ============================================================================
# 输入预处理辅助函数
# ============================================================================

_UNSIGNED_ONLY_DTYPES = ("float8_e8m0",)


def check_and_fix_unsigned_dtype_nan(tensor, input_index, input_ranges, testcase_name):
    if tensor is None:
        return tensor
    dtype_str = str(tensor.dtype)
    if not any(d in dtype_str for d in _UNSIGNED_ONLY_DTYPES):
        return tensor
    fp32_check = tensor.astype(np.float32)
    nan_count = int(np.isnan(fp32_check).sum())
    if nan_count == 0:
        return tensor
    orig_range = None
    if input_ranges is not None:
        try:
            orig_range = (
                input_ranges[input_index] if input_index < len(input_ranges) else None
            )
        except (TypeError, IndexError):
            pass
    orig_low, orig_high = -10, 10
    if orig_range is not None and len(orig_range) >= 2:
        orig_low = orig_range[0] if orig_range[0] is not None else -10
        orig_high = orig_range[1] if orig_range[1] is not None else 10
    new_high = max(abs(float(orig_low)), abs(float(orig_high)), 1.0)
    new_low = max(new_high * 0.001, 1e-6)
    warnings.warn(
        f"[{testcase_name}] Input {input_index} dtype={dtype_str} contains {nan_count} NaN "
        f"values (original range ({orig_low}, {orig_high}) includes negatives). "
        f"Regenerating with positive range ({new_low}, {new_high})."
    )
    new_data = np.random.uniform(new_low, new_high, tensor.shape).astype(np.float32)
    return new_data.astype(tensor.dtype)


def get_input_range(input_ranges, index):
    if input_ranges is None:
        return None
    try:
        if index < len(input_ranges):
            rng = input_ranges[index]
            if rng is not None and len(rng) >= 2:
                return rng[0], rng[1]
    except (TypeError, IndexError):
        pass
    return None


def change_antiquant_dtype(antiquant_offset, x_dtype, input_data_range=None):
    if antiquant_offset.dtype == x_dtype:
        return antiquant_offset
    input_range_left, input_range_right = -128, 127
    if input_data_range is not None:
        input_range_left = int(np.ceil(input_data_range[0]))
        input_range_right = int(np.ceil(input_data_range[1]))
    if input_range_right > 127:
        input_range_right = 127
    if input_range_left < -128:
        input_range_left = -128
    if input_range_left == input_range_right:
        if x_dtype.name in ("float16", "bfloat16"):
            antiquant_offset = np.full(
                antiquant_offset.shape, input_range_left, dtype=x_dtype
            )
    else:
        if x_dtype.name in ("float16", "bfloat16"):
            antiquant_offset = np.random.randint(
                input_range_left, input_range_right, size=antiquant_offset.shape
            ).astype(x_dtype)
    return antiquant_offset


def antiquant_scale_generate(antiquant_scale, input_ranges, testcase_name):
    scale_shape = antiquant_scale.shape
    input_range_left, input_range_right = -65504, 65504
    if input_ranges is not None:
        try:
            if len(input_ranges) >= 3:
                rng = input_ranges[2]
            elif len(input_ranges) >= 2:
                rng = input_ranges[1]
            else:
                rng = input_ranges[0]
            input_range_left, input_range_right = rng[0], rng[1]
        except (TypeError, IndexError):
            pass
    input_range_left, input_range_right = process_quant_inf_nan(
        input_range_left, input_range_right, -65504, 65504
    )
    fp32_scale = (
        np.random.uniform(
            low=input_range_left, high=input_range_right, size=scale_shape
        )
        .astype(np.float16)
        .astype(np.float32)
    )
    return pack_u64_scale(fp32_scale, None)


def quant_scale_generate(scale_shape):
    fp32_scale = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    fp32_offset = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    return pack_u64_scale(fp32_scale, fp32_offset)


def pack_u64_scale(fp32_scale, fp32_offset=None):
    u32_scale = np.ascontiguousarray(fp32_scale).view(np.uint32).copy()
    u64 = u32_scale.astype(np.uint64)
    u64 |= np.uint64(1 << 46)
    if fp32_offset is not None:
        s9 = np.clip(np.round(fp32_offset), -256, 255).astype(np.int64)
        s9 = s9.astype(np.uint64) & np.uint64(0x1FF)
        u64 |= s9 << np.uint64(37)
    return u64


def process_quant_inf_nan(input_range_left, input_range_right, low, high):
    if "-inf" in str(input_range_left):
        input_range_left = low
    elif "inf" in str(input_range_left):
        input_range_left = high
    elif "nan" in str(input_range_left):
        input_range_left = 0
    if "-inf" in str(input_range_right):
        input_range_right = low
    elif "inf" in str(input_range_right):
        input_range_right = high
    elif "nan" in str(input_range_right):
        input_range_right = 0
    return input_range_left, input_range_right


# ============================================================================
# ACLNN/E2E 桥接函数
# ============================================================================


def aclnn_e2e_run_kernel_golden(
    x,
    weight,
    antiquant_scale,
    antiquant_offset,
    quant_scale,
    quant_offset,
    bias,
    antiquant_group_size,
    out_dtype_str,
    **kwargs,
):
    import torch

    np_args = [
        torch_to_numpy(t)
        for t in (
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
        )
    ]
    input_ori_shapes = tuple(a.shape if a is not None else None for a in np_args)
    result = core_golden(
        *np_args,
        antiquant_group_size=antiquant_group_size,
        output_dtypes=[out_dtype_str],
        input_formats=("ND",) * 7,
        input_ori_shapes=input_ori_shapes,
        **kwargs,
    )
    torch_dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "int8": torch.int8,
    }
    return numpy_to_torch(result[0], torch_dtype_map.get(out_dtype_str))
