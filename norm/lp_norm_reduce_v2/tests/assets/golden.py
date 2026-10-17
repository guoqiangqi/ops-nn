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
"""LpNormReduceV2 golden（ST 用，kernel/aclnn 双接口）。

Lp 范数两步计算的归约段：y = Σ|x|^p（沿 axes 归约，空 axes = 全轴，负轴按
+rank 折算，keepdim 仅影响输出 shape）。与 lp_norm_v2（完整范数，含 1/p 开方
与 epsilon 数值稳定项）不同，本 golden 只做幂和归约，epsilon 不参与计算。

p 语义：
  - p == 0：非零计数 y = Σ[x≠0]（NaN 计为非零，±0 计为零）
  - p == 2147483647.0（+inf 编码）：y = max|x|
  - p == -2147483648.0（-inf 编码）：y = min|x|
  - 其余 p > 0：y = Σ|x|^p
fp16/bf16 输入升 fp32 计算后按输入 dtype 还原（bf16 最近偶舍入）。
"""

import math

import numpy as np

__golden__ = {
    "kernel": {"lp_norm_reduce_v2": "lp_norm_reduce_v2_golden"},
    "aclnn": {"aclnnLpNormReduceV2": "aclnn_lp_norm_reduce_v2_golden"},
}

# 家族约定的 ±inf 编码（Float 属性无法稳定序列化 ±inf）
INF_POS_SENTINEL = 2147483647.0
INF_NEG_SENTINEL = -2147483648.0
INF_SENTINEL_TOL = 1.0


def _is_bf16_numpy(arr):
    """ml_dtypes bfloat16 numpy 数组识别（torch.from_numpy 不支持该 dtype）。"""
    return isinstance(arr, np.ndarray) and arr.dtype.name == "bfloat16"


def _bf16_numpy_to_torch(arr):
    """ml_dtypes bfloat16 -> torch.bfloat16（uint16 位视图无损搬运）。"""
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint16)).view(
        torch.bfloat16
    )


def _torch_to_bf16_numpy(tensor):
    """torch.bfloat16 -> ml_dtypes bfloat16 numpy（int16 位视图无损搬运）。"""
    import torch

    return tensor.contiguous().view(torch.int16).numpy().view(tensor_dtype_bf16())


def tensor_dtype_bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def get_unique_axis(input_tensor, axis):
    """空 axes -> 全轴；负轴 +rank 折算；去重（首次出现）；升序。"""
    if len(axis) == 0:
        return list(range(len(input_tensor.shape)))
    unique_list = []
    rank = len(input_tensor.shape)
    rank = 1 if rank == 0 else rank
    for item in axis:
        if item < 0:
            item = item + rank
        if item not in unique_list:
            unique_list.append(item)
    return sorted(unique_list)


def _lp_norm_reduce_core(x_tensor, p, axes, keepdim):
    """torch 核心计算：返回与 x_tensor 同 dtype 的归约结果（torch.Tensor）。"""
    import torch

    unique_axis = get_unique_axis(x_tensor, axes)
    dims = tuple(unique_axis)

    # 低精度输入升 FP32 计算（归约累积精度策略），输出按输入 dtype 还原
    compute = (
        x_tensor.float()
        if x_tensor.dtype in (torch.float16, torch.bfloat16)
        else x_tensor
    )

    if math.isclose(p, INF_POS_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
        res = compute.abs().amax(dim=dims, keepdim=keepdim)
    elif math.isclose(p, INF_NEG_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
        res = compute.abs().amin(dim=dims, keepdim=keepdim)
    elif p == 0.0:
        # 非零计数：NaN != 0 -> 计为非零；±0 计为零
        res = (compute != 0).float().sum(dim=dims, keepdim=keepdim)
    else:
        if p < 0:
            raise ValueError(
                f"p={p} must be non-negative or the +-inf sentinels "
                f"{INF_POS_SENTINEL}/{INF_NEG_SENTINEL}"
            )
        res = compute.abs().pow(p).sum(dim=dims, keepdim=keepdim)

    return res.to(x_tensor.dtype)


def lp_norm_reduce_v2_golden(
    x, *, p=2.0, axes=[], keepdim=False, epsilon=1e-12, **kwargs
):
    """Golden function for lp_norm_reduce_v2 (kernel mode).

    All the parameters (names and order) follow lp_norm_reduce_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor（dtype 与 x 一致）
    """
    import torch

    # epsilon 不参与计算（Reduce 段语义，参数为家族签名对齐保留）
    _ = epsilon
    if isinstance(x, torch.Tensor):
        res = _lp_norm_reduce_core(x, p, list(axes), keepdim)
        return res.numpy()
    if _is_bf16_numpy(x):
        res = _lp_norm_reduce_core(_bf16_numpy_to_torch(x), p, list(axes), keepdim)
        return _torch_to_bf16_numpy(res)
    res = _lp_norm_reduce_core(torch.from_numpy(x), p, list(axes), keepdim)
    return res.numpy().astype(x.dtype, copy=False)


def aclnn_lp_norm_reduce_v2_golden(
    x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, out=None, **kwargs
):
    """Aclnn golden for aclnnLpNormReduceV2 (aclnn mode).

    Parameters follow aclnnLpNormReduceV2GetWorkspaceSize without workspaceSize &
    executor. All the input Tensors are torch.Tensor (CPU); attrs 按 C 签名位次
    传入（p/axes/keepdim/epsilon），y 输出张量落在 out 位。

    Returns:
        [y_golden]（torch.Tensor，dtype 与 x 一致）
    """
    import torch

    x_tensor = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))
    axes = [] if axes is None else list(axes)
    res = _lp_norm_reduce_core(x_tensor, p, axes, keepdim)
    # epsilon 不参与计算（Reduce 段语义，参数为家族签名对齐保留）
    _ = epsilon, out
    return [res]
