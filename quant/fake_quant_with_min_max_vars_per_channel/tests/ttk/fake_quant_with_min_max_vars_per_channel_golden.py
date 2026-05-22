#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Golden generator for FakeQuantWithMinMaxVarsPerChannel.
#
# Reference: TensorFlow `tf.quantization.fake_quant_with_min_max_vars_per_channel`
# Algorithm summary:
#     quant_min = 1.0 if narrow_range else 0.0
#     quant_max = 2**num_bits - 1                                 # fp32 scalar
#     scale[c]            = (max[c] - min[c]) / (quant_max - quant_min)
#     scale_safe[c]       = 1.0 if scale[c] == 0 else scale[c]
#     zp_from_min[c]      = quant_min - min[c] / scale_safe[c]
#     nudged_zp[c]        = floor(clip(zp_from_min[c], quant_min, quant_max) + 0.5)
#     nudged_min[c]       = (quant_min - nudged_zp[c]) * scale_safe[c]
#     nudged_max[c]       = (quant_max - nudged_zp[c]) * scale_safe[c]
#     bool_both_zero[c]   = 0.0 if (|min[c]| + |max[c]| == 0) else 1.0
#     out = (floor((clip(x, nudged_min, nudged_max) - nudged_min) / scale_safe + 0.5)
#            * scale_safe + nudged_min) * bool_both_zero
#
# Implementation notes:
#     * All arithmetic stays in fp32 to mirror the kernel's RegBase VF compute path
#       (DESIGN v2.2 §3.5.5). Using fp64 would introduce mismatches at rounding
#       boundaries because the kernel's CAST_FLOOR rounds fp32 values.
#     * `scale_safe` is the kernel's bookkeeping trick to dodge IEEE NaN/Inf when
#       max == min (= 0 or != 0). For the |min|+|max| == 0 case the final
#       multiplication by `bool_both_zero` forces the output to 0. For the case
#       min == max != 0 the golden mirrors the kernel's deterministic behavior
#       (scale_safe = 1.0) rather than the reference Python (TBE) implementation
#       which produces NaN/Inf there.

import numpy as np


def fake_quant_with_min_max_vars_per_channel(
    x: np.ndarray,
    min_val: np.ndarray,
    max_val: np.ndarray,
    num_bits: int = 8,
    narrow_range: bool = False,
    **kwargs,
) -> np.ndarray:
    """Per-channel fake quantize along the trailing axis (fp32 only).

    Args:
        x          : Input tensor, dtype float32, shape (..., C).
        min_val    : 1-D fp32, shape (C,). Per-channel lower bound.
        max_val    : 1-D fp32, shape (C,). Per-channel upper bound.
        num_bits   : Quantization bit-width, int in [2, 16]. Default 8.
        narrow_range: If True, quant_min = 1.0; else 0.0. Default False.

    Returns:
        y : fp32 ndarray, same shape/dtype as `x`.
    """
    out_dtype = x.dtype  # operator is float-only

    # Empty tensor short-circuit.
    if x.size == 0:
        return x.copy()

    channel = x.shape[-1]
    if min_val.shape != (channel,) or max_val.shape != (channel,):
        raise ValueError(
            "min/max must be 1-D with length == x.shape[-1], "
            f"got min={min_val.shape}, max={max_val.shape}, channel={channel}"
        )
    if not (2 <= int(num_bits) <= 16):
        raise ValueError(f"num_bits must be in [2, 16], got {num_bits}")

    quant_min_f = np.float32(1.0 if narrow_range else 0.0)
    quant_max_f = np.float32(float((1 << int(num_bits)) - 1))
    inv_range = np.float32(1.0) / (quant_max_f - quant_min_f)

    min_f32 = min_val.astype(np.float32, copy=False)
    max_f32 = max_val.astype(np.float32, copy=False)

    # scale = (max - min) / (quant_max - quant_min)
    scale = (max_f32 - min_f32) * inv_range

    # scale_safe: replace 0 with 1.0 to dodge divide-by-zero; both-zero output is
    # later masked out by `bool_both_zero`.
    scale_safe = np.where(scale == np.float32(0.0), np.float32(1.0), scale).astype(np.float32)

    # zero_point_from_min = quant_min - min / scale_safe
    zp_from_min = quant_min_f - (min_f32 / scale_safe)

    # nudged_zp = floor(clip(zp_from_min, quant_min, quant_max) + 0.5)
    zp_clipped = np.clip(zp_from_min, quant_min_f, quant_max_f)
    nudged_zp = np.floor(zp_clipped + np.float32(0.5)).astype(np.float32)

    nudged_min = (quant_min_f - nudged_zp) * scale_safe
    nudged_max = (quant_max_f - nudged_zp) * scale_safe

    # both_zero: 0 when min == max == 0, else 1
    bool_both_zero = (np.abs(min_f32) + np.abs(max_f32) > np.float32(0.0)).astype(np.float32)

    # Broadcast per-channel vectors along the trailing axis.
    bc = [1] * x.ndim
    bc[-1] = channel
    nudged_min_bc = nudged_min.reshape(bc)
    nudged_max_bc = nudged_max.reshape(bc)
    scale_safe_bc = scale_safe.reshape(bc)
    both_bc = bool_both_zero.reshape(bc)

    # Main formula in fp32, mirroring the kernel VF order.
    x_f32 = x.astype(np.float32, copy=False)
    clamped = np.minimum(np.maximum(x_f32, nudged_min_bc), nudged_max_bc)
    shift = clamped - nudged_min_bc
    scaled = shift / scale_safe_bc + np.float32(0.5)
    floored = np.floor(scaled).astype(np.float32)
    out = (floored * scale_safe_bc + nudged_min_bc) * both_bc

    return out.astype(out_dtype, copy=False)


__golden__ = {
    "kernel": {
        "fake_quant_with_min_max_vars_per_channel": "fake_quant_with_min_max_vars_per_channel",
    }
}
