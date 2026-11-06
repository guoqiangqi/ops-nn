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
"""TTK TestSpec for global_lp_pool (kernel / GEIR 通路, arch35/Ascend950).

y = (sum_spatial |x|^p)^(1/p), keepdims=True.
输入 x: 4D(NCHW) / 5D(NCD0D1D2), dtype ∈ {float32, float16, bfloat16};
属性 p: float, 必须为非零有限值（p=0/±inf/NaN 由 Tiling 拒绝）; 输出 dtype 与 x 相同。

注册说明：
    __spec__  —— TTK TestSpec（优先加载）。GEIR 通路复用 kernel 通路同一注册键
                 （op_name = global_lp_pool），不单独注册。
    __golden__ —— 兼容旧插件的 kernel 入口，与 __spec__ 共用同一实现。

数值口径：直接使用 torch 现成的 Lp 范数算子 torch.linalg.vector_norm（ord=p），
统一抬到 fp64 计算后再舍回 x.dtype；numpy 仅用于 numpy<->torch 的数组转换与
bfloat16 桥接，不参与数值计算。不代表 kernel 内部计算域。
"""

import math

import ml_dtypes
import numpy as np
import torch

__spec__ = {"global_lp_pool": "GlobalLpPoolKernelSpec", "GlobalLpPool": "GlobalLpPoolKernelSpec"}


def _np_to_torch(arr):
    """numpy -> torch, preserving bf16 bit-exactly via int16 bridge."""
    if isinstance(arr, torch.Tensor):
        return arr
    arr = np.ascontiguousarray(np.asarray(arr))
    if arr.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _torch_to_np(t):
    """torch -> numpy, preserving bf16 bit-exactly via int16 bridge."""
    if isinstance(t, np.ndarray):
        return t
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def global_lp_pool_golden(x, **kwargs):
    """y = (sum(|x|^p) over spatial dims)^(1/p), keepdims=True.

    Parameters follow global_lp_pool_def.cpp without outputs (x, attr p).
    Returns [y] (one ndarray per output). Computation uses torch operators only.
    """
    p = float(kwargs.get("p", 2.0))
    if p == 0.0 or not math.isfinite(p):
        # p 必须为非零有限值；p=0/±inf/NaN 均由 Tiling 受控拒绝，golden 同步拒绝。
        raise ValueError("global_lp_pool golden requires a finite non-zero p, got %r" % (p,))

    x_t = _np_to_torch(x)
    orig_dtype = x_t.dtype
    spatial_dims = tuple(range(2, x_t.ndim))

    # 空归约（R = prod(spatial) == 0）：按算子约定输出恒等元 0（kernel EMPTY_R 路径
    # 直接写 0.0f）。对 p<0 公式的自然延拓为 0^(1/p)=+inf，但算子约定恒为 0。
    spatial_size = 1
    for d in x_t.shape[2:]:
        spatial_size *= int(d)
    if spatial_size == 0:
        out_shape = tuple(x_t.shape[:2]) + (1,) * (x_t.ndim - 2)
        return [_torch_to_np(torch.zeros(out_shape, dtype=orig_dtype, device=x_t.device))]

    # 直接使用 torch 现成的 Lp 范数算子：vector_norm(x, ord=p) = (Σ|x|^p)^(1/p)
    xh = x_t.to(torch.float64)
    y = torch.linalg.vector_norm(xh, ord=p, dim=spatial_dims, keepdim=True)

    return [_torch_to_np(y.to(orig_dtype))]


class GlobalLpPoolKernelSpec:
    """kernel / GEIR 共用 spec: golden 收 numpy.ndarray（或 torch.Tensor）, 返 list[np.ndarray]."""

    def golden(x, **kwargs):
        return global_lp_pool_golden(x, **kwargs)


__golden__ = {"kernel": {"global_lp_pool": "global_lp_pool_golden", "GlobalLpPool": "global_lp_pool_golden"}}
