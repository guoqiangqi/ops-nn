#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {"swiglu_group_grad": "swiglu_group_grad_golden"},
    "aclnn": {"aclnnSwigluGroupGrad": "aclnn_swiglu_group_grad_golden"}
}


def _swiglu_group_grad_impl(grad_y, x, weight=None, y_origin=None,
                            group_index=None, clamp_limit=0.0):
    """
    Core implementation of SwigluGroupGrad golden computation.
    All intermediate computation in FP32.
    """
    # Handle empty tensor
    if x.size == 0:
        grad_x = np.zeros(x.shape, dtype=grad_y.dtype)
        outer_shape = x.shape[:-1]
        grad_weight = np.zeros(outer_shape + (1,), dtype=np.float32)
        return grad_x, grad_weight

    # Determine input dtype and promote to FP32 for computation
    input_dtype = x.dtype
    need_cast_back = str(input_dtype) in ('bfloat16', 'float16')

    if need_cast_back:
        x_f = x.astype(np.float32)
        dy_f = grad_y.astype(np.float32)
    else:
        x_f = x
        dy_f = grad_y

    # Split x into gate(g) and up(u) along last dim
    H = x_f.shape[-1] // 2
    g = x_f[..., :H]   # gate branch (original, before clamp)
    u = x_f[..., H:]   # up branch (original, before clip)

    # Handle clamp_limit
    c = float(clamp_limit)
    has_clamp = (c > 0.0)

    if has_clamp:
        # F1: gate one-sided clamp (upper only)
        g_tilde = np.minimum(g, c)
        # F2: up two-sided clip
        u_tilde = np.clip(u, -c, c)
        # Open interval masks
        m_g = (g < c).astype(np.float32)
        m_u = ((u > -c) & (u < c)).astype(np.float32)
    else:
        g_tilde = g
        u_tilde = u
        m_g = np.ones_like(g, dtype=np.float32)
        m_u = np.ones_like(u, dtype=np.float32)

    # Handle group_index for row mask m_r
    outer_shape = g.shape[:-1]
    total_rows = int(np.prod(outer_shape))

    if group_index is not None:
        trunc = int(np.sum(group_index))
        m_r_flat = np.zeros(total_rows, dtype=np.float32)
        valid_rows = min(trunc, total_rows)
        if valid_rows > 0:
            m_r_flat[:valid_rows] = 1.0
        m_r = m_r_flat.reshape(outer_shape + (1,))
    else:
        m_r = np.ones(outer_shape + (1,), dtype=np.float32)

    # Handle weight
    if weight is not None:
        w = weight.astype(np.float32)
    else:
        w = np.ones(outer_shape + (1,), dtype=np.float32)

    # Core computation (ALL in FP32)
    # F3: sigmoid
    s = 1.0 / (1.0 + np.exp(-g_tilde))
    # F4: silu
    f = g_tilde * s
    # F5: silu' (numerical rewrite: avoids inf*0)
    silu_prime = s + f - f * s

    # dg = gradY * silu'(g_tilde) * u_tilde * w * m_g * m_r
    dg = dy_f * silu_prime * u_tilde * w * m_g * m_r
    # du = gradY * f * w * m_u * m_r
    du = dy_f * f * w * m_u * m_r

    # Concat dg and du to form grad_x
    grad_x = np.concatenate([dg, du], axis=-1)

    # Compute grad_weight
    # Always return a tensor (never None) to ensure TTK framework allocates output tensor.
    # This prevents "CCE Expects N arguments, received N-1" kernel argument mismatch.
    grad_weight = np.zeros(outer_shape + (1,), dtype=np.float32)
    if weight is not None and y_origin is not None:
        y_origin_f = y_origin.astype(np.float32)
        grad_weight = np.sum(dy_f * y_origin_f, axis=-1, keepdims=True)

    # Cast back to original dtype
    if need_cast_back:
        grad_x = grad_x.astype(input_dtype)

    return grad_x, grad_weight


def swiglu_group_grad_golden(grad_y, x, weight=None, y_origin=None,
                              group_index=None, *, clamp_limit=0.0, **kwargs):
    '''
    Golden function for swiglu_group_grad.
    All the parameters (names and order) follow @swiglu_group_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        grad_y: Upstream gradient [T, H] or [B, S, H], BF16/FP16/FP32
        x: Forward input [T, 2H] or [B, S, 2H], BF16/FP16/FP32
        weight: Optional TopK weight [T, 1] or [B, S, 1], FP32
        y_origin: Optional forward output [T, H] or [B, S, H], BF16/FP16/FP32
        group_index: Optional group indices [G], INT64
        clamp_limit: Clamp threshold (float attribute), 0.0 = no clamp
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        (grad_x, grad_weight) tuple
    '''
    return _swiglu_group_grad_impl(grad_y, x, weight, y_origin,
                                   group_index, clamp_limit)


def aclnn_swiglu_group_grad_golden(gradY, x, weight, yOrigin, groupIndex,
                                    gradX, gradWeight, **kwargs):
    '''
    Aclnn golden for aclnnSwigluGroupGrad.
    All the parameters (name & order) follow \
        function `aclnnSwigluGroupGradGetWorkspaceSize` in @aclnn_swiglu_group_grad.h \
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, \
        the Tensors in the parameters are all torch.Tensor. \
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors (gradX, gradWeight).
    '''
    # Extract clampLimit from attributes (float type parameter in aclnn API)
    clamp_limit = kwargs.get('clampLimit', 0.0)
    if isinstance(clamp_limit, (list, tuple)):
        clamp_limit = clamp_limit[0] if clamp_limit else 0.0

    # Handle None optional inputs
    weight_np = weight if weight is not None else None
    y_origin_np = yOrigin if yOrigin is not None else None
    group_index_np = groupIndex if groupIndex is not None else None

    # Convert torch tensors to numpy if needed
    import torch
    if isinstance(gradY, torch.Tensor):
        grad_y_np = gradY.cpu().numpy()
    else:
        grad_y_np = gradY

    if isinstance(x, torch.Tensor):
        x_np = x.cpu().numpy()
    else:
        x_np = x

    if weight_np is not None:
        if isinstance(weight_np, torch.Tensor):
            weight_np = weight_np.cpu().numpy()

    if y_origin_np is not None:
        if isinstance(y_origin_np, torch.Tensor):
            y_origin_np = y_origin_np.cpu().numpy()

    if group_index_np is not None:
        if isinstance(group_index_np, torch.Tensor):
            group_index_np = group_index_np.cpu().numpy()

    grad_x, grad_wt = _swiglu_group_grad_impl(
        grad_y_np, x_np, weight_np, y_origin_np,
        group_index_np, clamp_limit)

    return grad_x, grad_wt
