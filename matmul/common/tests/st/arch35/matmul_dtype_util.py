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
dtype 常量、名称解析与转换。

matmul golden 公共 util 的 dtype 分类模块，包含：
  - numpy dtype 别名（ml_dtypes / en_dtypes 扩展类型）
  - dtype 与名称字符串的映射与转换（dtype_to_str（唯一名字入口，支持
    tensor/dtype/字符串） / cast_output_dtype）
  - dtype 相关的 cast 与精度截断动作（get_intermediate_dtype / truncate /
    hf32_truncate_np）

golden 资产请统一从总入口 ``matmul_golden_util`` 引用。
"""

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


# ============================================================================
# dtype name / cast
# ============================================================================


# numpy dtype 名称规范口径：同一数据类型的不同拼写统一到 canonical 名
_NAME_CANON = {
    "float8_e8m0fnu": "float8_e8m0",
}

# torch dtype -> 规范名（惰性构建，避免模块级 import torch）
_TORCH_DTYPE_TO_STR = None


def _get_torch_dtype_to_str():
    global _TORCH_DTYPE_TO_STR
    if _TORCH_DTYPE_TO_STR is None:
        import torch

        table = {
            torch.float16: "float16",
            torch.float32: "float32",
            torch.float64: "float64",
            torch.bfloat16: "bfloat16",
            torch.int8: "int8",
            torch.int16: "int16",
            torch.int32: "int32",
            torch.int64: "int64",
            torch.uint8: "uint8",
            torch.bool: "bool",
            torch.float8_e4m3fn: "float8_e4m3fn",
            torch.float8_e5m2: "float8_e5m2",
        }
        if hasattr(torch, "hifloat8"):
            table[torch.hifloat8] = "hifloat8"
        if hasattr(torch, "float8_e8m0"):
            table[torch.float8_e8m0] = "float8_e8m0"
        if hasattr(torch, "float8_e8m0fnu"):
            table[torch.float8_e8m0fnu] = "float8_e8m0"
        _TORCH_DTYPE_TO_STR = table
    return _TORCH_DTYPE_TO_STR


def dtype_to_str(x):
    """任意对象 -> 规范 dtype 名（None -> None）。

    支持 torch.Tensor / numpy.ndarray / torch.dtype / numpy dtype（类或实例）
    / 名称字符串；跨框架口径统一（如 torch.float8_e8m0fnu 与 en_dtypes 的
    float8_e8m0 均归一为 "float8_e8m0"），映射表驱动，不做字符剥离。
    """
    if x is None:
        return None

    # 名称字符串：numpy 可解析则取规范名，否则原样透传
    if isinstance(x, str):
        try:
            name = np.dtype(x).name
        except TypeError:
            return x
        return _NAME_CANON.get(name, name)

    try:
        import torch
    except ModuleNotFoundError:  # pragma: no cover - 纯 numpy 环境
        torch = None

    # torch dtype -> 规范名
    if torch is not None and isinstance(x, torch.dtype):
        name = _get_torch_dtype_to_str().get(x)
        if name is None:
            raise ValueError(f"Unsupported torch dtype: {x}")
        return name

    # 张量/数组 -> 取其 dtype 递归
    if isinstance(x, np.ndarray) or (torch is not None and isinstance(x, torch.Tensor)):
        return dtype_to_str(x.dtype)

    # numpy dtype 类/实例（含字节序变体，经 .type 归一）
    try:
        d = np.dtype(x)
    except TypeError:
        raise TypeError(f"Cannot resolve dtype from {x!r}") from None
    return _DTYPE_TO_STR.get(d.type, d.name)


def cast_output_dtype(arr, dtype_name):
    """将数组转换为目标 dtype，支持字符串或 dtype 对象。"""
    target = _STR_TO_DTYPE.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def e8m0_to_float(arr):
    """将 float8_e8m0（或等宽原始字节数组）解码为 float32：2^(raw-127)，255→NaN。

    与 en_dtypes float8_e8m0 的 astype(np.float32) 数值一致；
    fp32/fp64 输入直接透传（对齐上游平台归一新增的 scale 直传路径）。
    """
    dt = arr.dtype
    if dt == np.float32 or dt == np.float64:
        return arr.astype(np.float32)
    raw = np.ascontiguousarray(arr).view(np.uint8).astype(np.float32)
    result = np.power(2.0, raw - 127.0)
    result[raw == 255.0] = np.nan
    return result


# ============================================================================
# intermediate precision simulation
# ============================================================================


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


def hf32_truncate_np(arr):
    """Truncate a float32 numpy array to HF32 (19-bit mantissa).

    Simulates the NPU cube HF32 execution: each fp32 value's mantissa is rounded
    so that the low 12 bits of the 23-bit mantissa become 0 (round-half-up of
    the top surviving bit), keeping 11 mantissa bits.
    """
    int_view = arr.view(np.uint32)
    truncated = (((int_view >> 11) + 1) >> 1) << 12
    return truncated.view(np.float32)
