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

_DTYPE_TO_STR = {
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

_STR_TO_DTYPE = {
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "int8": np.int8,
    "bfloat16": np_bfloat16,
    "hifloat8": np_hif8,
    "float8_e4m3fn": np_fp8_e4m3,
    "float8_e5m2": np_fp8_e5m2,
}

TORCH_DTYPE_MAP = None


def _get_torch_dtype_map():
    """Lazily build torch dtype mapping to avoid import torch at module level."""
    global TORCH_DTYPE_MAP
    if TORCH_DTYPE_MAP is None:
        import torch

        TORCH_DTYPE_MAP = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "int8": torch.int8,
        }
    return TORCH_DTYPE_MAP


# ============================================================================
# torch <-> numpy 转换工具
# ============================================================================


def torch_to_numpy(tensor):
    """将 PyTorch tensor 转换为 numpy array，处理 bfloat16 等特殊类型。"""
    import torch

    if tensor is None:
        return None
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return tensor.numpy()


def numpy_to_torch(arr, dtype=None):
    """将 numpy array 转换为 PyTorch tensor，支持指定目标 dtype。"""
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
    """将 PyTorch dtype 转换为字符串表示（如 torch.float16 → "float16"）。"""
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
# 共享辅助函数
# ============================================================================


def dtype_to_str(dtype):
    """将 numpy dtype 对象转换为字符串名称。"""
    return _DTYPE_TO_STR.get(dtype, str(dtype))


def cast_output_dtype(arr, dtype_name):
    """将数组转换为目标 dtype，支持字符串或 dtype 对象。"""
    target = _STR_TO_DTYPE.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def truncate(arr, inter_dtype):
    """将数组截断到指定中间精度（模拟硬件精度损失）。"""
    if inter_dtype is None:
        return arr
    return arr.astype(inter_dtype).astype(np.float32)


def transpose_last_two_dims(arr):
    """交换数组的最后两个维度（等价于矩阵转置）。"""
    return np.swapaxes(arr, -2, -1)


def ceil_div(a, b):
    """向上取整除法，返回 ceil(a/b)。"""
    if b == 0:
        return 0
    return (a + b - 1) // b


def get_intermediate_dtype(x_dtype_str):
    """根据输入 dtype 字符串返回对应的中间计算精度（fp16→float16, bf16→bfloat16）。"""
    if x_dtype_str == "bfloat16":
        return np_bfloat16
    elif x_dtype_str == "float16":
        return np.float16
    return None


def u64_to_deq_scale(u64_scale):
    """从 uint64 打包格式解码出 float32 dequantization scale。"""
    shape = u64_scale.shape
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(shape)


def determine_antiquant_mode(
    antiquant_scale_dtype, antiquant_scale, antiquant_group_size
):
    """根据 scale dtype 和 shape 判断反量化模式（MX/T/G/C）。"""
    if antiquant_scale_dtype == "float8_e8m0":
        return "MX"
    shape = antiquant_scale.shape if hasattr(antiquant_scale, "shape") else ()
    shape_size = int(np.prod(shape)) if shape else 0
    if shape_size <= 1:
        return "T"
    if antiquant_group_size > 0:
        return "G"
    return "C"


def prepare_weight(weight, inter_dtype, is_f8_weight, transpose_weight):
    """准备 weight：转换为 fp32，按需截断到中间精度，可选转置。"""
    weight_f = weight.astype(np.float32)
    if inter_dtype == np.float16:
        weight_f = weight_f.astype(np.float16).astype(np.float32)
    elif inter_dtype == np_bfloat16 and is_f8_weight:
        weight_f = weight_f.astype(np_bfloat16).astype(np.float32)
    if transpose_weight:
        weight_f = transpose_last_two_dims(weight_f)
    return weight_f


def prepare_scale(antiquant_scale, inter_dtype, is_f8_weight, transpose_weight):
    """准备 antiquant scale：转为 fp32，f8+bf16 时额外截断，可选转置。"""
    scale_f = antiquant_scale.astype(np.float32)
    if is_f8_weight and inter_dtype == np_bfloat16:
        scale_f = scale_f.astype(np_bfloat16).astype(np.float32)
    if transpose_weight and scale_f.ndim >= 2:
        scale_f = transpose_last_two_dims(scale_f)
    return scale_f


def prepare_offset(antiquant_offset, inter_dtype, transpose_weight):
    """准备 antiquant offset：截断到中间精度，可选转置。"""
    offset_f = truncate(antiquant_offset.astype(np.float32), inter_dtype)
    if transpose_weight and offset_f.ndim >= 2:
        offset_f = transpose_last_two_dims(offset_f)
    return offset_f


def matmul_and_finalize(
    x_f, weight_f, bias, inter_dtype, transpose_x, x_dtype_str, out_dtype_str
):
    """公共尾部：转置 x，截断 x/weight，矩阵乘法，后处理。"""
    if transpose_x:
        x_f = transpose_last_two_dims(x_f)
    x_f = truncate(x_f, inter_dtype)
    weight_f = truncate(weight_f, inter_dtype)
    out = np.matmul(x_f, weight_f)
    return finalize(out, bias, x_dtype_str, out_dtype_str)


def finalize(out, bias, x_dtype_str, out_dtype_str):
    """后处理：加 bias，bf16 往返截断，转换为输出 dtype。"""
    if bias is not None:
        out = out + bias.astype(np.float32)
    if x_dtype_str == "bfloat16" and out_dtype_str != "int8":
        out = out.astype(np_bfloat16).astype(np.float32)
    return cast_output_dtype(out, out_dtype_str)


# ============================================================================
# 输入预处理辅助函数
# ============================================================================


def sanitize_e8m0_scale(tensor, input_index, input_ranges, testcase_name):
    """Ensure float8_e8m0 scale tensor has no NaN values.

    float8_e8m0 is unsigned (8 exponent bits, no sign bit), so negative values
    and zero become NaN. This function regenerates with a positive range if
    NaN is detected.
    """
    if tensor is None or "float8_e8m0" not in str(tensor.dtype):
        return tensor
    nan_count = int(np.isnan(tensor.astype(np.float32)).sum())
    if nan_count == 0:
        return tensor
    orig_low, orig_high = -10, 10
    if input_ranges is not None:
        try:
            rng = input_ranges[input_index] if input_index < len(input_ranges) else None
            if rng is not None and len(rng) >= 2:
                orig_low = rng[0] if rng[0] is not None else -10
                orig_high = rng[1] if rng[1] is not None else 10
        except (TypeError, IndexError):
            pass
    new_high = max(abs(float(orig_low)), abs(float(orig_high)), 1.0)
    new_low = max(new_high * 0.001, 1e-6)
    warnings.warn(
        f"[{testcase_name}] Input {input_index} dtype=float8_e8m0 contains {nan_count} NaN "
        f"values (original range ({orig_low}, {orig_high}) includes negatives). "
        f"Regenerating with positive range ({new_low}, {new_high})."
    )
    return (
        np.random.uniform(new_low, new_high, tensor.shape)
        .astype(np.float32)
        .astype(tensor.dtype)
    )


def get_input_range(input_ranges, index):
    """从 input_ranges 列表中提取指定索引的 (low, high) 范围。"""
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
    """将 antiquant_offset 转换为与 x 相同的 dtype，按范围重新生成整数值。"""
    if antiquant_offset.dtype == x_dtype:
        return antiquant_offset
    if x_dtype.name not in ("float16", "bfloat16"):
        return antiquant_offset
    left, right = -128, 127
    if input_data_range is not None:
        left = max(int(np.ceil(input_data_range[0])), -128)
        right = min(int(np.ceil(input_data_range[1])), 127)
    if left == right:
        return np.full(antiquant_offset.shape, left, dtype=x_dtype)
    return np.random.randint(left, right, size=antiquant_offset.shape).astype(x_dtype)


def antiquant_scale_generate(antiquant_scale, input_ranges, testcase_name):
    """为 uint64/int64 scale 生成随机 fp16 值并打包为 uint64 格式。

    生成后检测 NaN/Inf，有问题则警告并用安全范围重新生成。
    """
    scale_shape = antiquant_scale.shape
    left, right = -65504, 65504
    if input_ranges is not None:
        try:
            if len(input_ranges) >= 3:
                rng = input_ranges[2]
            elif len(input_ranges) >= 2:
                rng = input_ranges[1]
            else:
                rng = input_ranges[0]
            left, right = rng[0], rng[1]
        except (TypeError, IndexError):
            pass
    fp32_scale = (
        np.random.uniform(low=left, high=right, size=scale_shape)
        .astype(np.float16)
        .astype(np.float32)
    )
    if np.any(np.isnan(fp32_scale)) or np.any(np.isinf(fp32_scale)):
        warnings.warn(
            f"[{testcase_name}] uint64 scale contains NaN/Inf "
            f"(original range ({left}, {right})). "
            f"Regenerating with safe range (-5, 5)."
        )
        fp32_scale = (
            np.random.uniform(low=-5, high=5, size=scale_shape)
            .astype(np.float16)
            .astype(np.float32)
        )
    return pack_u64_scale(fp32_scale, None)


def quant_scale_generate(scale_shape):
    """为 int8 输出量化生成随机 scale 和 offset 并打包为 uint64 格式。"""
    fp32_scale = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    fp32_offset = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    return pack_u64_scale(fp32_scale, fp32_offset)


def pack_u64_scale(fp32_scale, fp32_offset=None):
    """将 fp32 scale（和可选 offset）打包为 uint64 格式。"""
    u32_scale = np.ascontiguousarray(fp32_scale).view(np.uint32).copy()
    u64 = u32_scale.astype(np.uint64)
    u64 |= np.uint64(1 << 46)
    if fp32_offset is not None:
        s9 = np.clip(np.round(fp32_offset), -256, 255).astype(np.int64)
        s9 = s9.astype(np.uint64) & np.uint64(0x1FF)
        u64 |= s9 << np.uint64(37)
    return u64
