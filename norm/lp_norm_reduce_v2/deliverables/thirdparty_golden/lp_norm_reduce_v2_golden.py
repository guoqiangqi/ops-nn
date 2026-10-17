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
"""LpNormReduceV2 thirdparty golden.

y = sum(|x|^p) reduced along axes (empty axes = all dims, negative axes fold
by +rank, keepdim only affects output shape). p=0 counts non-zero elements,
p=+-inf (encoded as 2147483647.0/-2147483648.0) takes max/min|x|, other p
(including negative) computes the power sum. No 1/p root, no epsilon.

Input dtype conversion (fp16/bf16 -> fp32) is done in __init__; __call__
performs pure computation on pre-converted data. The result cast back to the
original dtype is in the return statement (allowed by the framework).
"""

import math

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


# ---------------------------------------------------------------------------
# Thirdparty golden class
# ---------------------------------------------------------------------------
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
