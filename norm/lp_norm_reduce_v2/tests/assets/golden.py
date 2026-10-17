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
"""LpNormReduceV2 golden（thirdparty 格式，兼容 TTK kernel/aclnn 双接口）.

y = sum(|x|^p) reduced along axes (empty axes = all dims, negative axes fold
by +rank, keepdim only affects output shape). p=0 counts non-zero elements,
p=+-inf (encoded as 2147483647.0/-2147483648.0) takes max/min|x|, other p
(including negative) computes the power sum. No 1/p root, no epsilon.

核心类 LpNormReduceV2 遵循 thirdparty golden 规范：
- __spec__ 注册，tolerance 声明（浮点 -> cross_check）
- __init__ 前置输入转换（fp16/bf16 -> fp32）
- __call__ 纯计算（无 .to()/.astype() 等属性转换；return 中的 cast 放行）

TTK 兼容层（lp_norm_reduce_v2_golden / aclnn_lp_norm_reduce_v2_golden）
通过 __golden__ 注册，处理 numpy <-> torch 转换（含 ml_dtypes bf16）。
"""

import math

import numpy as np

import torch

# ---------------------------------------------------------------------------
# ±inf 编码（Float 属性无法稳定序列化 ±inf，全链路统一编码）
# ---------------------------------------------------------------------------
INF_POS_SENTINEL = 2147483647.0
INF_NEG_SENTINEL = -2147483648.0
INF_SENTINEL_TOL = 1.0


def _normalize_axes(axes, rank):
    """空 axes -> 全轴；负轴 +rank 折算；去重（首次出现）；升序。"""
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    axes_list = list(axes) if axes else []
    if not axes_list:
        axes_list = list(range(rank))
    seen = set()
    for a in axes_list:
        if not -rank <= a < rank:
            raise ValueError(f"axis {a} out of range for rank {rank}")
        seen.add(a + rank if a < 0 else a)
    return sorted(seen)


# ===========================================================================
# Thirdparty golden class（核心计算，供 SIMT/第三方框架调用）
# ===========================================================================
class LpNormReduceV2:
    """LpNormReduceV2 golden: y = sum(|x|^p) along axes.

    The framework calls __init__ and __call__ with the same named parameters.
    Input dtype conversion (fp16/bf16 -> fp32) is done in __init__; __call__
    performs pure computation. The final result cast is in the return
    statement (per framework convention, return-statement casts are allowed).
    """

    # 浮点输出 -> cross_check；整型输出 -> binary_equal（本算子全浮点）
    tolerance = {
        "float16": {"standard": "cross_check"},
        "float32": {"standard": "cross_check"},
        "bfloat16": {"standard": "cross_check"},
    }

    def __init__(self, x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
        """Receive raw inputs; pre-convert low-precision tensors to fp32."""
        self._orig_dtype = x.dtype
        # 输入转换前置：fp16/bf16 -> fp32（__call__ 内不再做转换）
        self._x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        self._p = float(p)
        self._keepdim = bool(keepdim)
        # epsilon 不参与计算（家族签名对齐保留）
        self._rank = x.dim()
        self._axes = _normalize_axes(axes, self._rank)

    def __call__(self, x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
        """Pure computation on pre-converted data (no dtype conversion here)."""
        dims = tuple(self._axes)
        p = self._p

        if math.isclose(p, INF_POS_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
            result = self._x.abs().amax(dim=dims, keepdim=self._keepdim)
        elif math.isclose(p, INF_NEG_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
            result = self._x.abs().amin(dim=dims, keepdim=self._keepdim)
        elif p == 0.0:
            # NaN != 0 -> counts as non-zero; ±0 counts as zero.
            # torch.sum(dtype=...) avoids .float() attribute conversion in __call__
            result = torch.sum(
                self._x != 0, dim=dims, keepdim=self._keepdim, dtype=torch.float32
            )
        else:
            # General p (including negative): sum(|x|^p)
            # x=0 with p<0 gives inf (matches PyTorch vector_norm(ord<0))
            result = self._x.abs().pow(p).sum(dim=dims, keepdim=self._keepdim)

        # Result cast is in the return statement (framework allows this)
        return result.to(self._orig_dtype)


# ---------------------------------------------------------------------------
# __spec__ registration: framework uses this to discover the golden class
# ---------------------------------------------------------------------------
__spec__ = {
    "LpNormReduceV2": "LpNormReduceV2",
}


# ===========================================================================
# TTK 兼容层（numpy <-> torch 转换 + __golden__ 注册）
# ===========================================================================
def _is_bf16_numpy(arr):
    """ml_dtypes bfloat16 numpy 数组识别（torch.from_numpy 不支持该 dtype）。"""
    return isinstance(arr, np.ndarray) and arr.dtype.name == "bfloat16"


def _bf16_numpy_to_torch(arr):
    """ml_dtypes bfloat16 -> torch.bfloat16（uint16 位视图无损搬运）。"""
    return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint16)).view(
        torch.bfloat16
    )


def _torch_to_bf16_numpy(tensor):
    """torch.bfloat16 -> ml_dtypes bfloat16 numpy（int16 位视图无损搬运）。"""
    import ml_dtypes

    return tensor.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def _tensor_dtype_bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _lp_norm_reduce_core(x_tensor, p, axes, keepdim):
    """调用 thirdparty 类完成核心计算（torch 域）。"""
    golden = LpNormReduceV2(x_tensor, p=p, axes=axes, keepdim=keepdim)
    return golden(x_tensor, p=p, axes=axes, keepdim=keepdim)


def lp_norm_reduce_v2_golden(
    x, *, p=2.0, axes=[], keepdim=False, epsilon=1e-12, **kwargs
):
    """Golden function for lp_norm_reduce_v2 (TTK kernel mode).

    All the parameters (names and order) follow lp_norm_reduce_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor（dtype 与 x 一致）
    """
    # epsilon 不参与计算（Reduce 段语义，参数为家族签名对齐保留）
    _ = epsilon
    if isinstance(x, torch.Tensor):
        return _lp_norm_reduce_core(x, p, list(axes), keepdim).numpy()
    if _is_bf16_numpy(x):
        res = _lp_norm_reduce_core(_bf16_numpy_to_torch(x), p, list(axes), keepdim)
        return _torch_to_bf16_numpy(res)
    res = _lp_norm_reduce_core(torch.from_numpy(x), p, list(axes), keepdim)
    return res.numpy().astype(x.dtype, copy=False)


def aclnn_lp_norm_reduce_v2_golden(
    x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, out=None, **kwargs
):
    """Aclnn golden for aclnnLpNormReduceV2 (TTK aclnn mode).

    Parameters follow aclnnLpNormReduceV2GetWorkspaceSize without workspaceSize &
    executor. All the input Tensors are torch.Tensor (CPU); attrs 按 C 签名位次
    传入（p/axes/keepdim/epsilon），y 输出张量落在 out 位。

    Returns:
        [y_golden]（torch.Tensor，dtype 与 x 一致）
    """
    x_tensor = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))
    axes = [] if axes is None else list(axes)
    res = _lp_norm_reduce_core(x_tensor, p, axes, keepdim)
    # epsilon 不参与计算（Reduce 段语义，参数为家族签名对齐保留）
    _ = epsilon, out
    return [res]


# ---------------------------------------------------------------------------
# __golden__ registration: TTK 框架使用此注册发现 golden 函数
# ---------------------------------------------------------------------------
__golden__ = {
    "kernel": {"lp_norm_reduce_v2": "lp_norm_reduce_v2_golden"},
    "aclnn": {"aclnnLpNormReduceV2": "aclnn_lp_norm_reduce_v2_golden"},
}
