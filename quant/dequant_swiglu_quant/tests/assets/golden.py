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
TTK kernel golden for dequant_swiglu_quant (arch35), supporting swiglu_mode 0/2/3.

Pipeline (mirrors tests/st/aclnnDequantSwigluQuantV2/executor golden and the
arch35 kernel math in op_kernel/arch35/dequant_swiglu_quant_common.h):

  1. dequant (int32 x only): x' = x(+int_bias) * weight_scale [* act_scale] [+ float_bias]
     (bf16/fp16 x pass through unchanged)
  2. split along activate_dim into gate / linear (front/back, per activate_left)
  3. activation:
       mode0: act = silu(gate);                              out = act * linear
       mode2: g = min(gate, L); act = g * sigmoid(a*g);
              lin = clip(linear, -L, L) + b;                 out = act * lin
       mode3: act = min(silu(gate), L);
              lin = clip(linear, -L, L);                     out = act * lin
  4. quant:
       dynamic: [out *= quant_scale]; s = max(|out|)/127; y = round(out * 127/max); scale = s
       static : out = out / quant_scale [+ quant_offset]; y = round(out); scale = 0
     y clamped to [-128, 127] int8.

Inputs (positional, op-def order):
    x, weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index
Attributes (keyword, from CSV attributes):
    quant_mode, activate_left, dst_type, round_mode, activate_dim,
    swiglu_mode, clamp_limit, glu_alpha, glu_bias
Outputs: [y(int8), scale(float32)]
"""

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None


def _f32(a):
    if a is None:
        return None
    return np.asarray(a).astype(np.float32)


def _is_int32(a):
    return a is not None and str(np.asarray(a).dtype) == "int32"


def dequant_swiglu_quant_golden(
    x,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    *,
    quant_mode="static",
    activate_left=False,
    dst_type=2,
    round_mode="rint",
    activate_dim=-1,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    **kwargs,
):
    x = np.asarray(x)
    x_is_int32 = str(x.dtype) == "int32"
    orig_shape = list(x.shape)
    ndim = len(orig_shape)
    dim_pos = activate_dim % ndim

    # collapse to [pre, cut] with cut along activate_dim
    pre = 1
    for i in range(dim_pos):
        pre *= orig_shape[i]
    cut = 1
    for i in range(dim_pos, ndim):
        cut *= orig_shape[i]
    xf = x.astype(np.float32).reshape(pre, cut)

    ws = _f32(weight_scale)
    if ws is not None:
        ws = ws.reshape(1, -1)
    acts = _f32(activation_scale)
    if acts is not None:
        acts = acts.reshape(pre, 1)

    # ---- dequant (int32 x only) ----
    if x_is_int32:
        if _is_int32(bias):
            xf = xf + np.asarray(bias).astype(np.float32).reshape(1, -1)
        res = xf * ws if ws is not None else xf
        if acts is not None:
            res = res * acts
        if bias is not None and not _is_int32(bias):
            res = res + _f32(bias).reshape(1, -1)
    else:
        res = xf

    # ---- split ----
    # Authoritative truth source (non-arch35 production kernel
    #   op_kernel/dequant_swiglu_quant.h: actOffset_/gateOffset_ = contiguous halves for
    #   swigluMode 0/2/3, gather/interleaved only for swigluMode==1; and 02_design.md B.1):
    #   mode1     -> INTERLEAVED even/odd columns (res[...,::2] / res[...,1::2])
    #   mode0/2/3 -> chunk halves (front/back) along activate_dim, gate/linear by activate_left
    h = cut // 2
    if swiglu_mode == 1:
        even, odd = res[:, 0::2], res[:, 1::2]
        if activate_left:
            gate, linear = even, odd
        else:
            gate, linear = odd, even
    else:
        front, back = res[:, :h], res[:, h:]
        if activate_left:
            gate, linear = front, back
        else:
            gate, linear = back, front

    L = float(clamp_limit)
    a = float(glu_alpha)
    b = float(glu_bias)

    def silu(v):
        return v / (1.0 + np.exp(-v))

    if swiglu_mode == 2:
        g = np.minimum(gate, L)
        act = g * (1.0 / (1.0 + np.exp(-a * g)))
        lin = np.clip(linear, -L, L) + b
        out = act * lin
    elif swiglu_mode == 3:
        act = np.minimum(silu(gate), L)
        lin = np.clip(linear, -L, L)
        out = act * lin
    else:  # mode0
        out = silu(gate) * linear

    out = out.astype(np.float32)

    # ---- quant ----
    qmode = quant_mode
    if isinstance(qmode, (int, np.integer)):
        qmode = "dynamic" if qmode == 1 else "static"

    scale_out = np.zeros((pre,), dtype=np.float32)
    if qmode == "static":
        qs = _f32(quant_scale)
        if qs is not None:
            qs = qs.reshape(1, -1)
            out = out / qs
        if quant_offset is not None:
            out = out + _f32(quant_offset).reshape(1, -1)
        # Static quant produces NO dynamic per-token scale: the arch35 static
        # kernels (dequant_swiglu_quant_static*.h) never write scaleGm_ (only
        # SetGlobalBuffer, no store). The scale output is therefore undefined in
        # static mode (ttk leaves its output buffer at the init value 1.0).
        # Return None so ttk SUPPRESSES the comparison of this undefined output,
        # rather than asserting a fabricated 0.0. (This is a golden-correctness
        # fix; the kernel is unchanged and correct.)
        scale_out = None
    else:  # dynamic
        qs = _f32(quant_scale)
        if qs is not None:
            out = out * qs.reshape(1, -1)
        absmax = np.max(np.abs(out), axis=-1)
        absmax_safe = np.where(absmax == 0, 1.0, absmax)
        scale_out = (absmax / 127.0).astype(np.float32)
        out = out * (127.0 / absmax_safe)[:, None]

    if round_mode in ("rint", "round"):
        out = np.rint(out)
    elif round_mode == "floor":
        out = np.floor(out)
    elif round_mode == "ceil":
        out = np.ceil(out)
    else:  # trunc
        out = np.trunc(out)
    out = np.clip(out, -128, 127).astype(np.int8)

    out_shape = list(orig_shape)
    out_shape[dim_pos] = h if dim_pos == ndim - 1 else out_shape[dim_pos]
    # y last-dim halved along activate_dim
    y_shape = list(orig_shape)
    y_shape[dim_pos] = orig_shape[dim_pos] // 2
    y = out.reshape(y_shape)

    return [y, scale_out]


__golden__ = {"kernel": {"dequant_swiglu_quant": "dequant_swiglu_quant_golden"}}
