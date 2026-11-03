#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU golden plugin for FusedBiasLeakyReluGrad (TTK kernel mode).

Upcast policy: FP16/BF16 inputs are promoted to FP32 BEFORE all computation.
ThirdPartyImpl: reference implementation using torch, does NOT upcast.

Formula (NPU computation order):
  Step 1: coef = where(features > 0, 1.0, negative_slope)
  Step 2: tmp  = y_grad * coef          (vector multiply)
  Step 3: dst  = tmp * scale            (scalar multiply)
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# dtype promotion helpers
# ---------------------------------------------------------------------------


def _is_bf16(arr):
    return arr.dtype.kind == "V" and arr.dtype.itemsize == 2


def _bf16_to_f32(arr):
    u16 = arr.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def _promote_to_fp32(arr):
    """Promote FP16/BF16 to FP32.  Called BEFORE any computation.

    float32 / float64 are left unchanged (already >= FP32 precision).
    """
    if arr is None:
        return None
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if _is_bf16(arr):
        return _bf16_to_f32(arr)
    return arr


# ---------------------------------------------------------------------------
# TTK kernel plugin registration
# ---------------------------------------------------------------------------

__golden__ = {
    "kernel": {
        "fused_bias_leaky_relu_grad": "_fused_bias_leaky_relu_grad_golden",
    }
}


def _fused_bias_leaky_relu_grad_golden(y_grad, features, **kwargs):
    """Golden: compute fused bias leaky relu grad in FP32 (upcast from FP16/BF16).

    Parameters (positional, from CSV input order):
        y_grad   : (...,)  float16 / bfloat16 / float32 / float64
        features : (...,)  same dtype as y_grad (broadcast-compatible)

    Keyword args (from CSV attributes + metadata):
        negative_slope : float  default 0.2     (also accepts camelCase negativeSlope)
        scale          : float  default 1.414213562373
    """
    negative_slope = float(
        kwargs.get("negative_slope", kwargs.get("negativeSlope", 0.2))
    )
    scale = float(kwargs.get("scale", 1.414213562373))

    # --- Step 1: promote ALL FP16/BF16 inputs to FP32 BEFORE computation ---
    yg = _promote_to_fp32(np.asarray(y_grad))
    ft = _promote_to_fp32(np.asarray(features))

    # --- Step 2: compute entirely in FP32 (NPU order) ---
    # Step 1: coef = where(features > 0, 1.0, negative_slope)
    coef = np.where(ft > 0, np.float32(1.0), np.float32(negative_slope))

    # Step 2: Mul — tmp = y_grad * coef (vector multiply, broadcasts)
    tmp = yg * coef

    # Step 3: Muls — dst = tmp * scale (scalar multiply)
    x_grad = tmp * np.float32(scale)

    # --- Step 3: return in FP32 (framework handles output dtype) ---
    return x_grad.astype(np.float32)


# ---------------------------------------------------------------------------
# ThirdPartyImpl — reference using torch, NO upcasting
# ---------------------------------------------------------------------------


class ThirdPartyImpl:
    """Third-party reference implementation using torch.

    Computes in the ORIGINAL input dtype — does NOT upcast FP16/BF16 to FP32.
    Intended for cross-checking against the upcast golden.
    """

    def __init__(self, negative_slope=0.2, scale=1.414213562373, **kwargs):
        self.negative_slope = negative_slope
        self.scale = scale

    def __call__(self, y_grad, features, **kwargs):
        if "negative_slope" in kwargs:
            self.negative_slope = float(kwargs["negative_slope"])
        if "negativeSlope" in kwargs:
            self.negative_slope = float(kwargs["negativeSlope"])
        if "scale" in kwargs:
            self.scale = float(kwargs["scale"])

        yg = torch.from_numpy(np.asarray(y_grad))
        ft = torch.from_numpy(np.asarray(features))

        # NO upcast — compute in original dtype (NPU order)
        coef = torch.where(
            ft > 0,
            torch.tensor(1.0, dtype=yg.dtype),
            torch.tensor(self.negative_slope, dtype=yg.dtype),
        )
        tmp = yg * coef
        x_grad = tmp * torch.tensor(self.scale, dtype=yg.dtype)

        return x_grad.numpy()
