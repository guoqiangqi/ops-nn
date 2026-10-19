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
  - dtype 身份表（DTypeInfo：规范名 / numpy 实体 / torch 实体元组 / 字符串
    别名）与懒构建三向索引（by_name / by_np / by_torch）
  - dtype 与名称字符串的转换（dtype_to_str（唯一名字入口，支持
    tensor/dtype/字符串） / dtype_to_np / cast_output_dtype）
  - dtype 相关的 cast 与精度截断动作（get_intermediate_dtype / truncate /
    hf32_truncate_np）

golden 资产请统一从总入口 ``matmul_golden_util`` 引用。
"""

from typing import NamedTuple

import numpy as np
import en_dtypes
import ml_dtypes

# ============================================================================
# dtype definitions
# ============================================================================

np_fp4_e2m1 = en_dtypes.float4_e2m1
np_fp4_e1m2 = en_dtypes.float4_e1m2
np_hif8 = en_dtypes.hifloat8
np_fp8_e8m0 = en_dtypes.float8_e8m0
np_bfloat16 = ml_dtypes.bfloat16
np_fp8_e4m3 = ml_dtypes.float8_e4m3fn
np_fp8_e5m2 = ml_dtypes.float8_e5m2
np_int4 = ml_dtypes.int4


# ============================================================================
# dtype identity table / registry
# ============================================================================


class DTypeInfo(NamedTuple):
    """一个 dtype 的跨框架身份。"""

    name: str
    np_dtype: object = None  # numpy 实体；None 表示暂无（torch 独有类型）
    torch_dtypes: tuple = ()  # torch 实体元组；() 表示无该实体/版本缺省
    aliases: tuple = ()  # 字符串等价拼写（仅名字解析使用）


def _dtype_table(torch):
    """构建 dtype 身份表（torch 侧静态直引；新类型引入时补一行）。"""
    return (
        DTypeInfo("float16", np.float16, (torch.float16,)),
        DTypeInfo("float32", np.float32, (torch.float32,)),
        DTypeInfo("float64", np.float64, (torch.float64,)),
        DTypeInfo("bfloat16", np_bfloat16, (torch.bfloat16,)),
        DTypeInfo("int8", np.int8, (torch.int8,)),
        DTypeInfo("int16", np.int16, (torch.int16,)),
        DTypeInfo("int32", np.int32, (torch.int32,)),
        DTypeInfo("int64", np.int64, (torch.int64,)),
        DTypeInfo("uint8", np.uint8, (torch.uint8,)),
        DTypeInfo("uint64", np.uint64, (torch.uint64,)),
        DTypeInfo("bool", np.bool_, (torch.bool,)),
        DTypeInfo("float8_e4m3fn", np_fp8_e4m3, (torch.float8_e4m3fn,)),
        DTypeInfo("float8_e5m2", np_fp8_e5m2, (torch.float8_e5m2,)),
        DTypeInfo(
            "float8_e8m0",
            np_fp8_e8m0,
            (torch.float8_e8m0fnu,),
            ("float8_e8m0fnu",),
        ),
        DTypeInfo("hifloat8", np_hif8),
        DTypeInfo("int4", np_int4),
        DTypeInfo("float4_e2m1", np_fp4_e2m1),
        DTypeInfo("float4_e1m2", np_fp4_e1m2),
    )


class _Registry(NamedTuple):
    """身份表的三向索引：by_name（规范名 + 别名）/ by_np / by_torch。"""

    by_name: dict
    by_np: dict
    by_torch: dict


def _build_registry(rows):
    by_name = {}
    for row in rows:
        if row.name in by_name:
            raise ValueError(f"Duplicate dtype name: {row.name}")
        by_name[row.name] = row
    for row in rows:
        for alias in row.aliases:
            if alias in by_name:
                raise ValueError(f"Duplicate dtype alias: {alias}")
            by_name[alias] = row
    by_np = {}
    by_torch = {}
    for row in rows:
        if row.np_dtype is not None:
            key = np.dtype(row.np_dtype).type
            if key in by_np:
                raise ValueError(f"Duplicate numpy dtype: {key}")
            by_np[key] = row
        for torch_dtype in row.torch_dtypes:
            if torch_dtype in by_torch:
                raise ValueError(f"Duplicate torch dtype: {torch_dtype}")
            by_torch[torch_dtype] = row
    return _Registry(by_name, by_np, by_torch)


_REGISTRY = None


def _registry():
    """返回懒构建的 registry（首次 dtype 查询时 import torch）。"""
    global _REGISTRY
    if _REGISTRY is None:
        import torch

        _REGISTRY = _build_registry(_dtype_table(torch))
    return _REGISTRY


# ============================================================================
# dtype name / cast
# ============================================================================


def dtype_to_str(x):
    """任意对象 -> 规范 dtype 名（None -> None）。

    支持 torch.Tensor / numpy.ndarray / torch.dtype / numpy dtype（类或实例）
    / 名称字符串；跨框架口径统一（如 torch.float8_e8m0fnu 与 en_dtypes 的
    float8_e8m0 均归一为 "float8_e8m0"），映射表驱动，不做字符剥离。
    """
    if x is None:
        return None

    # 名称字符串：规范名/别名直接命中，否则按 numpy 可解析名兜底
    if isinstance(x, str):
        registry = _registry()
        row = registry.by_name.get(x)
        if row is not None:
            return row.name
        try:
            name = np.dtype(x).name
        except TypeError:
            return x
        row = registry.by_name.get(name)
        return row.name if row is not None else name

    import torch

    registry = _registry()

    # torch dtype -> 规范名
    if isinstance(x, torch.dtype):
        row = registry.by_torch.get(x)
        if row is None:
            raise ValueError(f"Unsupported torch dtype: {x}")
        return row.name

    # 张量/数组 -> 取其 dtype 递归
    if isinstance(x, np.ndarray) or isinstance(x, torch.Tensor):
        return dtype_to_str(x.dtype)

    # numpy dtype 类/实例（含字节序变体，经 .type 归一）
    try:
        d = np.dtype(x)
    except TypeError:
        raise TypeError(f"Cannot resolve dtype from {x!r}") from None
    row = registry.by_np.get(d.type)
    return row.name if row is not None else d.name


def dtype_to_np(x):
    """任意对象 -> numpy dtype 实体（None / 无法解析 / 未登记 -> None）。

    torch 实体经身份表映射（如 float8_e8m0fnu -> en_dtypes.float8_e8m0）；
    无 numpy 实体的 torch 独有类型与表外输入返回 None，由调用方决定兜底
    （如 torch_to_numpy 在未命中时保留 torch 原始报错）。
    """
    if x is None:
        return None

    registry = _registry()

    if isinstance(x, str):
        row = registry.by_name.get(x)
        if row is not None:
            return row.np_dtype
        try:
            d = np.dtype(x)
        except TypeError:
            return None
        row = registry.by_np.get(d.type)
        return row.np_dtype if row is not None else d.type

    import torch

    if isinstance(x, torch.dtype):
        row = registry.by_torch.get(x)
        return row.np_dtype if row is not None else None

    if isinstance(x, np.ndarray) or isinstance(x, torch.Tensor):
        return dtype_to_np(x.dtype)

    try:
        d = np.dtype(x)
    except TypeError:
        return None
    row = registry.by_np.get(d.type)
    return row.np_dtype if row is not None else d.type


def cast_output_dtype(arr, dtype_name):
    """将数组转换为目标 dtype，支持字符串或 dtype 对象。"""
    target = dtype_to_np(dtype_name)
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
