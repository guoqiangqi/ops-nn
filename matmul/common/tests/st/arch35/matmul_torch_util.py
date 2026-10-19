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
torch <-> numpy 桥接。

matmul golden 公共 util 的 torch 桥接叶子模块，包含：
  - torch_to_numpy：torch.Tensor → numpy（bf16 / fp8 / e8m0 等特殊 dtype 处理）
  - to_numpy：多个输入批量转换（None 与 ndarray 原样返回）
  - write_back：customize_inputs 场景的 in-place 回写
  - out_dtype_name：输出 dtype 名称解析（out 优先，fallback 兜底）

本模块是叶子模块（只依赖 matmul_dtype_util 的名称转换），可被任意 util
模块在模块级导入；torch 库按需在函数内导入，不做模块级依赖。

golden 资产请统一从总入口 ``matmul_golden_util`` 引用。
"""

import numpy as np
import ml_dtypes

from matmul_dtype_util import (
    np_hif8,
    np_mx_scale,
    dtype_to_str,
    torch_dtype_to_str,
)


# ============================================================================
# torch<->numpy conversions
# ============================================================================


def torch_to_numpy(tensor):
    """将 PyTorch tensor 转换为 numpy array，处理 bfloat16 和 float8 等特殊类型。"""
    import torch

    if tensor is None:
        return None

    # If already a numpy array, return as-is
    if isinstance(tensor, np.ndarray):
        return tensor

    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)

    _TORCH_FP8_TO_NP = {
        torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn,
        torch.float8_e5m2: ml_dtypes.float8_e5m2,
    }
    if hasattr(torch, "hifloat8"):
        _TORCH_FP8_TO_NP[torch.hifloat8] = np_hif8
    if hasattr(torch, "float8_e8m0"):
        _TORCH_FP8_TO_NP[torch.float8_e8m0] = np_mx_scale
    if hasattr(torch, "float8_e8m0fnu"):
        _TORCH_FP8_TO_NP[torch.float8_e8m0fnu] = np_mx_scale

    np_dt = _TORCH_FP8_TO_NP.get(tensor.dtype)
    if np_dt is not None:
        return tensor.view(torch.uint8).numpy().view(np_dt)
    return tensor.numpy()


# ============================================================================
# Input write-back
# ============================================================================


def write_back(dst, src):
    """将 src 数据 in-place 写回 dst（torch.Tensor 用 copy_，numpy 用 copyto）。

    用于 customize_inputs 场景：框架不捕获返回值时，需要将新生成的数据
    写回原始 tensor/array，使修改对后续 NPU 执行可见。
    """
    import torch

    if isinstance(dst, torch.Tensor):
        if isinstance(src, torch.Tensor):
            dst.copy_(src.to(dst.dtype))
        else:
            dst.copy_(torch.from_numpy(src).to(dst.dtype))
    else:
        if isinstance(src, torch.Tensor):
            src = src.detach().cpu().numpy()
        np.copyto(dst, src.astype(dst.dtype))


def to_numpy(*tensors):
    """将多个输入统一转为 numpy（None 与 ndarray 原样返回）。

    等价于对每个元素调用 torch_to_numpy，便于一次转换多输入。
    """
    return tuple(torch_to_numpy(t) for t in tensors)


def out_dtype_name(out, fallback):
    """返回输出 dtype 名：优先取 out，其次按 fallback 类型解析。

    out 可为 torch.Tensor / numpy.ndarray / None；fallback 为
    numpy.ndarray 或 torch.Tensor。
    """
    if out is not None:
        out_np = torch_to_numpy(out)
        if out_np is not None:
            return dtype_to_str(out_np.dtype)
    if isinstance(fallback, np.ndarray):
        return dtype_to_str(fallback.dtype)
    return torch_dtype_to_str(fallback.dtype)
