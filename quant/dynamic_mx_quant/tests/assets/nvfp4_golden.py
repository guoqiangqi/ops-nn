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

"""NVFP4 oracle: source rounding is complete before all FP32 arithmetic.

Enumerates the E4M3FN and E2M1 formats independently. No device implementation
tables or output are used to construct the reference.
"""

import numpy as np

# Frozen FP32 reciprocal-of-six coefficient; multiply after maxLowBound.
INV_SIX = np.float32(float.fromhex("0x1.555556p-3"))

FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
FP8 = np.array(
    [
        i * 2.0**-9 if i < 8 else (1 + (i & 7) / 8) * 2.0 ** ((i >> 3) - 7)
        for i in range(127)
    ],
    dtype=np.float32,
)


def encode_nearest(values, table, mode="rint"):
    """Vectorized enumerated nearest value, ties even/away, or signed floor."""
    values = np.asarray(values, dtype=np.float32)
    # Clamp finite magnitudes before selecting adjacent representable values.
    magnitude = np.minimum(np.abs(values), table[-1])
    hi = np.minimum(np.searchsorted(table, magnitude, side="left"), len(table) - 1)
    lo = np.maximum(hi - 1, 0)
    # FP64 distances avoid loss of tiny source differences; arithmetic is FP32.
    dl = magnitude.astype(np.float64) - table[lo]
    dh = table[hi].astype(np.float64) - magnitude
    if mode == "floor":
        below = np.maximum(np.searchsorted(table, magnitude, side="right") - 1, 0)
        below = np.minimum(below, len(table) - 1)
        codes = np.where(np.signbit(values), hi, below)
    else:
        tie_hi = True if mode == "round" else (hi % 2 == 0)
        codes = np.where((dh < dl) | ((dh == dl) & tie_hi), hi, lo)
    codes = np.where(np.isinf(magnitude), len(table) - 1, codes).astype(np.uint8)
    sign_bit = 8 if len(table) == 8 else 128
    codes |= np.where(np.signbit(values), sign_bit, 0).astype(np.uint8)
    return np.where(np.isnan(values), 7 if len(table) == 8 else 127, codes).astype(
        np.uint8
    )


def nvfp4_reference(
    x,
    *,
    axis=-1,
    blocksize=16,
    round_mode="rint",
    max_low_bound=0.0,
    promoted_source=False,
):
    """Return packed y, raw E4M3 scale, and exact-result mask, all flat.

    promoted_source=True attests that float32 values are an exact widening of
    an already-rounded FP16/BF16 tensor. It does not enable native FP32 inputs.
    """
    x = np.asarray(x)
    if x.dtype.name not in ("float16", "bfloat16") and not (
        promoted_source and x.dtype.name == "float32"
    ):
        raise ValueError("NVFP4 source must be FP16 or BF16")
    if not 1 <= x.ndim <= 7 or axis not in (-1, x.ndim - 1):
        raise ValueError("NVFP4 requires rank 1..7 and the tail axis")
    if blocksize != 16 or x.shape[-1] % 2:
        raise ValueError("NVFP4 requires block16 and even K")
    mode = "rint" if round_mode is None else round_mode
    if mode not in ("rint", "round", "floor"):
        raise ValueError("Unsupported rounding mode")
    # Host validates the FP32 attribute, not just its Python float carrier.
    with np.errstate(over="ignore", invalid="ignore"):
        max_low_bound = np.float32(max_low_bound)
    if not np.isfinite(max_low_bound) or max_low_bound < 0:
        raise ValueError("Invalid maxLowBound after FP32 conversion")
    k = x.shape[-1]
    rows = int(np.prod(x.shape[:-1]))
    blocks = (k + 15) // 16
    scales = np.zeros((rows, (blocks + 1) // 2 * 2), np.uint8)
    if x.size == 0:
        return np.empty(0, np.uint8), scales.ravel(), np.empty(0, np.uint8)
    # Native sources: abs/max in FP16/BF16, then widen amax to FP32.
    # Trusted Promote sources already contain exactly those source values;
    # abs/max selects the same value after widening, with the NaN rules below.
    # Never round promoted FP16 values to BF16.
    source = x.reshape(rows, k)
    source_padded = np.full((rows, blocks * 16), np.nan, dtype=x.dtype)
    source_padded[:, :k] = source
    source_part = source_padded.reshape(rows, blocks, 16)
    all_nan = np.all(np.isnan(source_part), axis=-1)
    source_zero = np.array(0, dtype=x.dtype)
    amax_source = np.max(
        np.where(np.isnan(source_part), source_zero, np.abs(source_part)), axis=-1
    )
    amax = amax_source.astype(np.float32)

    values = source.astype(np.float32)
    padded = np.full((rows, blocks * 16), np.nan, np.float32)
    padded[:, :k] = values
    part = padded.reshape(rows, blocks, 16)
    with np.errstate(all="ignore"):
        scale32 = np.multiply(
            np.maximum(amax, np.float32(max_low_bound)), INV_SIX, dtype=np.float32
        )
        scale32 = np.minimum(scale32, np.float32(448))
        scale_codes = encode_nearest(scale32, FP8)
        scale_codes = np.where(amax == 0, 0, scale_codes).astype(np.uint8)
        scale_codes[all_nan] = 127
        back = FP8[np.minimum(scale_codes, 126)]
        inv = np.divide(np.float32(1), back, dtype=np.float32)
        inv[amax == 0] = np.float32(0)
        product = np.multiply(part, inv[..., None], dtype=np.float32)
        codes = encode_nearest(product, FP4, mode).reshape(rows, blocks * 16)[:, :k]
    exact = ((~np.isfinite(product)) | (product == 0)).reshape(rows, blocks * 16)[:, :k]
    scales[:, :blocks] = scale_codes
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed.ravel(), scales.ravel(), exact.astype(np.uint8).ravel()


def ttk_outputs(x, **params):
    """TTK expects logical dtype arrays; the local ACLNN runner uses raw bytes."""
    from en_dtypes import float4_e2m1
    from ml_dtypes import float8_e4m3fn

    packed, scales, _ = nvfp4_reference(x, **params)
    codes = np.stack((packed & 15, packed >> 4), axis=-1).ravel()
    values = FP4[codes & 7] * np.where(codes & 8, np.float32(-1), np.float32(1))
    blocks = (x.shape[-1] + 15) // 16
    scale_shape = (*x.shape[:-1], (blocks + 1) // 2, 2)
    return values.astype(float4_e2m1).reshape(x.shape), scales.view(
        float8_e4m3fn
    ).reshape(scale_shape)
