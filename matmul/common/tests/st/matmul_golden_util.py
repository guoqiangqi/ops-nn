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
Common utilities for matmul golden implementations.

This module contains shared utilities used across different matmul operators:
- dtype definitions and conversions
- NZ format conversions
- torch↔numpy conversions
- Basic utilities (ceil_div, transpose, etc.)
- Common scale/offset utilities
"""

import warnings
import numpy as np
import en_dtypes
import ml_dtypes

# ============================================================================
# dtype definitions
# ============================================================================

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
            "int32": torch.int32,
        }
    return TORCH_DTYPE_MAP


# ============================================================================
# dtype conversion functions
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


# ============================================================================
# NZ format conversion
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
# torch↔numpy conversions
# ============================================================================


def torch_to_numpy(tensor):
    """将 PyTorch tensor 转换为 numpy array，处理 bfloat16 和 float8 等特殊类型。"""
    import torch

    if tensor is None:
        return None

    # If already a numpy array, return as-is
    if isinstance(tensor, np.ndarray):
        return tensor

    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    # Handle float8 types by converting to float32 first
    dtype_str = str(tensor.dtype)
    if "float8" in dtype_str or "Float8" in dtype_str:
        return tensor.to(torch.float32).numpy()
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
# Basic utilities
# ============================================================================


def ceil_div(a, b):
    """向上取整除法，返回 ceil(a/b)。"""
    if b == 0:
        return 0
    return (a + b - 1) // b


def transpose_last_two_dims(arr):
    """交换数组的最后两个维度（等价于矩阵转置）。"""
    return np.swapaxes(arr, -2, -1)


def gen_axes_for_transpose(offset, base):
    """生成多维转置的轴序列，保留前 offset 个维度，交换最后两个维度。"""
    return [x for x in range(offset)] + [x + offset for x in base]


def get_intermediate_dtype(x_dtype_str):
    """根据输入 dtype 字符串返回对应的中间计算精度（fp16→float16, bf16→bfloat16）。"""
    if x_dtype_str == "bfloat16":
        return np_bfloat16
    elif x_dtype_str == "float16":
        return np.float16
    return None


def truncate(arr, inter_dtype):
    """将数组截断到指定中间精度（模拟硬件精度损失）。"""
    if inter_dtype is None:
        return arr
    return arr.astype(inter_dtype).astype(np.float32)


# ============================================================================
# Common scale/offset utilities
# ============================================================================


def u64_to_deq_scale(u64_scale):
    """从 uint64 打包格式解码出 float32 dequantization scale。"""
    shape = u64_scale.shape
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(shape)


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


# ============================================================================
# V4-specific utilities (shared across operators if needed)
# ============================================================================


def get_effective_group_size(group_size):
    """从编码的 groupSize 中提取 K 方向的分组大小。

    groupSize 编码格式: (groupSizeM << 32) | (groupSizeN << 16) | groupSizeK
    每个字段占 16 位，共占用 int64 的低 48 位。
    """
    if group_size < 0:
        return 32
    gsK = group_size & 0xFFFF
    if gsK > 0:
        return gsK
    return 32


def decode_group_size(group_size):
    """从编码的 groupSize 中提取 (gsM, gsN, gsK) 三元组。"""
    if group_size <= 0:
        return 128, 128, 128
    gsK = group_size & 0xFFFF
    gsN = (group_size >> 16) & 0xFFFF
    gsM = (group_size >> 32) & 0xFFFF
    if gsM == 0:
        gsM = 128
    if gsN == 0:
        gsN = 128
    if gsK == 0:
        gsK = 128
    return gsM, gsN, gsK


def generate_u64_scale(shape):
    """生成随机 uint64 scale，模拟硬件 fixpipe 精度。"""
    fp32_scale = np.random.uniform(low=-5, high=5, size=shape).astype(np.float32)
    u32 = np.ascontiguousarray(fp32_scale).view(np.uint32).copy()
    u32 &= np.uint32(0xFFFFE000)
    u64 = u32.astype(np.uint64)
    return u64


# ============================================================================
# V3-specific utilities (shared across operators if needed)
# ============================================================================


def unpack_groupsize(group_size):
    """解包 group_size 为 (gs_m, gs_n, gs_k)。"""
    gs_m = (group_size >> 32) & 0xFFFF
    gs_n = (group_size >> 16) & 0xFFFF
    gs_k = group_size & 0xFFFF
    if gs_m == 0:
        gs_m = 1
    if gs_n == 0:
        gs_n = 1
    if gs_k == 0:
        gs_k = 1
    return gs_m, gs_n, gs_k


def u64_to_offset(u64_scale):
    """从 uint64 scale 中提取 offset（bits 37-45）。"""
    raw = (u64_scale.astype(np.uint64) >> np.uint64(37)) & np.uint64(0x1FF)
    raw = raw.astype(np.int64)
    sign_mask = np.int64(0x100)
    raw = np.where(raw & sign_mask, raw - np.int64(0x200), raw)
    return raw.astype(np.float32).reshape(u64_scale.shape)


def scale_generate(fp32_array):
    """生成 scale（高 19 位截断）。"""
    u32 = fp32_array.view(np.uint32).copy()
    u32 &= np.uint32(0xFFFFE000)
    return u32.view(np.float32)


def f32_2_s9(array):
    """将 float32 转换为 s9 格式（9-bit signed integer）。"""
    return np.clip(np.round(array), -256, 255)


def needs_scale_generate(x1_dtype, x2_scale, bias_dtype, scale_dtype):
    """判断是否需要生成 scale（高 19 位截断）。"""
    if x1_dtype not in ("int8", "int4"):
        return False
    if scale_dtype in ("uint64", "int64"):
        return False
    if x2_scale.shape[0] != 1:
        return False
    if bias_dtype in ("bfloat16", "float32"):
        return False
    return True
