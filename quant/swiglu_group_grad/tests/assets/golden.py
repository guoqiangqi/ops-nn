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

import numpy as np

__golden__ = {"kernel": {"swiglu_group_grad": "swiglu_group_grad_golden"}}


def swiglu_group_grad_golden(grad_y, x, weight=None, y_origin=None,
                                group_index=None, *, clamp_limit=0.0, **kwargs):
    '''
    Golden function for SwigluGroupGrad.
    All the parameters (names and order) follow aclnnSwigluGroupGrad API without outputs.
    All the input Tensors are numpy.ndarray.

    Computes the backward gradient of ClampedSwiglu activation function.

    Forward (with clamp):
        y = silu(min(g, c)) * clip(u, -c, c) * w
    Forward (without clamp, clamp_limit=0):
        y = silu(g) * u * w

    Gradient formulas (from design doc §4.1.3–§4.1.5):
        dg = grad_y * silu'(g_tilde) * u_tilde * w * m_g * m_r
        du = grad_y * silu(g_tilde)  * w * m_u * m_r
        grad_weight = sum(grad_y * (f * u_tilde))  (along hidden dim, row-masked)

    Where:
        g_tilde = min(g, c)           -- gate one-sided clamp (upper only)
        u_tilde = clip(u, -c, c)      -- up two-sided clip
        s       = sigmoid(g_tilde)     -- 1/(1+exp(-g_tilde))
        f       = silu(g_tilde)        -- g_tilde * s
        silu'   = s + f - f*s          -- numerical rewrite (avoids inf*0)
        m_g     = I(g < c)             -- open interval (g=c => m_g=0)
        m_u     = I(-c < u < c)        -- open interval (u=±c => m_u=0)
        m_r     = I(r < trunc)         -- row mask from groupIndex; invalid rows are +0.0
        w       = weight or 1.0        -- broadcast over hidden dim

    Args:
        grad_y: Upstream gradient [T, H] or [B, S, H], BF16/FP16/FP32
        x:           Forward input    [T, 2H] or [B, S, 2H], BF16/FP16/FP32
        weight:      Optional TopK weight [T, 1] or [B, S, 1], FP32 (None => w=1)
        y_origin:    Optional weighted forward output [T, H] or [B, S, H], BF16/FP16/FP32
                     (must be provided with weight, but is not used to calculate gradWeight)
        group_index: Optional group indices [G], INT64 (None => all rows valid)
        clamp_limit: Clamp threshold (float attribute), 0.0 = no clamp
        **kwargs:    {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                     full_soc_version, short_soc_version, testcase_name

    Returns:
        (grad_x, grad_weight) tuple:
            grad_x:      [T, 2H] or [B, S, 2H], same dtype as grad_y
            grad_weight: [T, 1] or [B, S, 1], FP32; or None if weight not provided
    '''
    # ── Handle empty tensor ──
    if x.size == 0:
        grad_x = np.zeros(x.shape, dtype=grad_y.dtype)
        grad_weight = (np.zeros(weight.shape, dtype=np.float32)
                       if weight is not None else None)
        return grad_x, grad_weight

    # ── Determine input dtype and promote to FP32 for computation ──
    input_dtype = x.dtype
    need_cast_back = str(input_dtype) in ('bfloat16', 'float16')

    if need_cast_back:
        x_f = x.astype(np.float32)
        dy_f = grad_y.astype(np.float32)
    else:
        # FP32 input: use directly (no copy needed, computation creates new arrays)
        x_f = x
        dy_f = grad_y

    # ── Split x into gate(g) and up(u) along last dim ──
    H = x_f.shape[-1] // 2
    g = x_f[..., :H]   # gate branch  (original, before clamp)
    u = x_f[..., H:]   # up branch    (original, before clip)

    # ── Handle clamp_limit ──
    # clamp_limit > 0: enable clamp masks; clamp_limit = 0: no clamp (masks all 1)
    c = float(clamp_limit)
    has_clamp = (c > 0.0)

    if has_clamp:
        # F1: gate one-sided clamp (upper only): g_tilde = min(g, c)
        g_tilde = np.minimum(g, c)
        # F2: up two-sided clip: u_tilde = clip(u, -c, c) = min(c, max(-c, u))
        u_tilde = np.clip(u, -c, c)

        # Mask with OPEN INTERVAL convention (critical for boundary correctness)
        # m_g = I(g < c)     -- strictly less than c, NOT g <= c
        #       At g = c exactly, m_g = 0 (open interval)
        m_g = (g < c).astype(np.float32)

        # m_u = I(-c < u < c) -- strictly between bounds
        #       At u = c or u = -c exactly, m_u = 0 (open interval)
        m_u = ((u > -c) & (u < c)).astype(np.float32)
    else:
        # No clamp: g_tilde = g, u_tilde = u, all masks = 1.0
        g_tilde = g
        u_tilde = u
        m_g = np.ones_like(g, dtype=np.float32)
        m_u = np.ones_like(u, dtype=np.float32)

    # ── Handle group_index for row mask m_r ──
    # m_r = I(r < trunc) where trunc = sum(groupIndex) and r is absolute row index
    # For 2D [T, H]: rows indexed 0..T-1
    # For 3D [B, S, H]: rows indexed 0..(B*S-1) (flattened outer dims)
    outer_shape = g.shape[:-1]  # (T,) for 2D, (B, S) for 3D
    total_rows = int(np.prod(outer_shape))

    if group_index is not None:
        trunc = 0
        for raw_count in np.asarray(group_index).reshape(-1):
            count = int(raw_count)
            if count <= 0:
                continue
            remaining = total_rows - trunc
            if count >= remaining:
                trunc = total_rows
                break
            trunc += count
        # Open interval: rows 0..trunc-1 are valid, row trunc and beyond are zeroed
        m_r_flat = np.zeros(total_rows, dtype=bool)
        if trunc > 0:
            m_r_flat[:trunc] = True
        m_r = m_r_flat.reshape(outer_shape + (1,))  # broadcast over H dim
    else:
        # No group_index: all rows valid, m_r = 1 everywhere
        m_r = np.ones(outer_shape + (1,), dtype=bool)

    # ── Handle weight ──
    # weight broadcasts over hidden dim; default w = 1.0 when not provided
    if weight is not None:
        w = weight.astype(np.float32)  # [T, 1] or [B, S, 1], FP32
    else:
        w = np.ones(outer_shape + (1,), dtype=np.float32)

    # ── Core computation (ALL in FP32) ──

    # F3: sigmoid(g_tilde) → s = 1/(1 + exp(-g_tilde))
    #     Numerically stable: for large positive g_tilde, exp(-g_tilde) -> 0, s -> 1
    #     For large negative g_tilde, exp(-g_tilde) -> inf, s -> 0
    s = 1.0 / (1.0 + np.exp(-g_tilde))

    # F4: silu(g_tilde) → f = g_tilde * s
    f = g_tilde * s

    # F5: silu'(g_tilde) → silu_prime = s + f - f*s
    #     NUMERICAL REWRITE: avoids the naive formula s*(1 + g_tilde*(1-s))
    #     which produces (+inf)*0 when g_tilde -> +inf.
    #     The rewrite s + f - f*s only involves bounded multiply-add in FP32.
    #     Even when s = 1.0 exactly (exp underflow), result = 1 + f - f = 1.0 (correct).
    silu_prime = s + f - f * s

    # F6: dg = grad_y * silu'(g_tilde) * u_tilde * w * m_g, then row-mask
    # np.where guarantees invalid rows are exact +0.0 even if the expression is NaN/Inf.
    dg = np.where(m_r, dy_f * silu_prime * u_tilde * w * m_g, np.float32(0.0))

    # F7: du = grad_y * f * w * m_u, then row-mask
    #     Note: du uses f (silu(g_tilde)), NOT u_tilde
    du = np.where(m_r, dy_f * f * w * m_u, np.float32(0.0))

    # ── Concat dg and du to form grad_x ──
    # grad_x[..., 0:H] = dg, grad_x[..., H:2H] = du
    grad_x = np.concatenate([dg, du], axis=-1)

    # ── Compute grad_weight (only when weight AND y_origin are provided) ──
    # grad_weight = sum(grad_y * (f * u_tilde)) along hidden dim (last dim).
    # Form the FP32 activation product before multiplying by FP32 grad_y to match kernel rounding.
    # y_origin remains required with weight but includes weight and is not the numerical source here.
    grad_weight = None
    if weight is not None and y_origin is not None:
        activation_product = f * u_tilde
        grad_weight_unmasked = np.sum(
            dy_f * activation_product, axis=-1, keepdims=True)
        grad_weight = np.where(m_r, grad_weight_unmasked, np.float32(0.0))
        # grad_weight dtype is always FP32

    # ── Cast back to original dtype ──
    # BF16/FP16: intermediate FP32 -> original dtype (with RINT rounding, matching kernel)
    # FP32: no cast needed
    if need_cast_back:
        grad_x = grad_x.astype(input_dtype)

    return grad_x, grad_weight
