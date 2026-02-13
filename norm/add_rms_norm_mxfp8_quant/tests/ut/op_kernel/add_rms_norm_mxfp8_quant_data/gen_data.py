#!/usr/bin/python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Golden data generator for AddRmsNormMxfp8Quant operator.

Computation:
    add_out = x1 + x2
    rms = sqrt(mean(add_out^2) + epsilon)
    norm_out = gamma * add_out / rms
    y, y_scale = mxfp8_quantize(norm_out, block_size=32)

Outputs:
    y       - MXFP8 quantized norm output (fp8_e4m3fn or fp8_e5m2)
    y_scale - per-block float8_e8m0 scale (one per 32 elements along last dim)
    x       - residual output (add_out = x1 + x2)

Usage:
    python gen_data.py <x_shape> <gamma_shape> <x_dtype> <dst_type> [epsilon]

    x_shape:     e.g. "2,2560" or "4,128,4096"
    gamma_shape: e.g. "2560" or "4096"
    x_dtype:     "float16" or "bfloat16"
    dst_type:    "e4m3" or "e5m2"
    epsilon:     optional, default 1e-6

Example:
    python gen_data.py 2,2560 2560 bfloat16 e4m3 1e-6
"""

import sys
import os
import struct
import math
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import tensorflow as tf
    bf16_np = tf.bfloat16.as_numpy_dtype
    HAS_TF = True
except ImportError:
    HAS_TF = False


# ---------------------------------------------------------------------------
# MXFP8 constants (must match hardware implementation)
# ---------------------------------------------------------------------------
MX_BLOCK_SIZE = 32

# BF16 exponent mask: bits [14:7] in a bf16 value
BF16_EMASK = 0x7f80
BF16_INF_VAL = 0x7f80
BF16_NAN_VAL = 0x7f81

# FP16 exponent mask
FP16_EMASK = 0x7c00

# Lower bounds for maxExp per target FP8 type (as BF16 exponent-field values)
LOWER_BOUND_E4M3 = 0x0400
LOWER_BOUND_E5M2 = 0x0780

# For computing invScale: invScale_bf16 = BF16_EXP_INVSUB - sharedExp
BF16_EXP_INVSUB = 0x7f00
BF16_EXP_SHR_BITS = 7

# E8M0 special values
FP8_E8M0_NAN_VAL = 0xFF
FP8_E8M0_SPECIAL_MIN = 0x40  # used when invScale == 0


# ---------------------------------------------------------------------------
# Helper: interpret a float as BF16 and extract exponent field
# ---------------------------------------------------------------------------
def float32_to_bf16_bits(x):
    """Convert float32 value to bf16 bit representation (uint16)."""
    f32_bits = np.array(x, dtype=np.float32).view(np.uint32)
    # BF16 = upper 16 bits of float32 (truncation, matching CAST_TRUNC)
    bf16_bits = (f32_bits >> 16).astype(np.uint16)
    return bf16_bits


def bf16_bits_to_float32(bits):
    """Convert bf16 bit representation (uint16) back to float32."""
    f32_bits = bits.astype(np.uint32) << 16
    return f32_bits.view(np.float32)


def extract_bf16_exponent_field(bf16_bits):
    """Extract the exponent field from bf16 bits (keeping position in bits [14:7])."""
    return bf16_bits & BF16_EMASK


# ---------------------------------------------------------------------------
# MXFP8 quantization reference implementation
# ---------------------------------------------------------------------------
def mxfp8_quantize(data_fp32, dst_type="e4m3"):
    """
    MXFP8 quantization of float32 data.

    Args:
        data_fp32: numpy array of float32 values, shape [..., hidden_size]
                   hidden_size must be divisible by MX_BLOCK_SIZE (32)
        dst_type:  "e4m3" or "e5m2"

    Returns:
        y_quant:   quantized fp8 values as uint8, same shape as input
        y_scale:   float8_e8m0 scale values as uint8, shape [..., hidden_size // 32]
    """
    original_shape = data_fp32.shape
    hidden_size = original_shape[-1]

    # Ensure hidden_size is a multiple of 32
    assert hidden_size % MX_BLOCK_SIZE == 0, \
        f"hidden_size ({hidden_size}) must be a multiple of MX_BLOCK_SIZE ({MX_BLOCK_SIZE})"

    # Flatten all but last dim
    flat_shape = (-1, hidden_size)
    data_flat = data_fp32.reshape(flat_shape)
    num_rows = data_flat.shape[0]
    num_blocks = hidden_size // MX_BLOCK_SIZE

    y_quant = np.zeros_like(data_flat, dtype=np.uint8)
    y_scale = np.zeros((num_rows, num_blocks), dtype=np.uint8)

    exp_lower_bound = LOWER_BOUND_E4M3 if dst_type == "e4m3" else LOWER_BOUND_E5M2

    for row in range(num_rows):
        for blk in range(num_blocks):
            start = blk * MX_BLOCK_SIZE
            end = start + MX_BLOCK_SIZE
            block = data_flat[row, start:end]

            # Step 1: Extract BF16 exponent for each element
            bf16_bits = float32_to_bf16_bits(block)
            exp_fields = extract_bf16_exponent_field(bf16_bits)  # uint16 with exp in bits [14:7]

            # Step 2: Find max exponent in the block
            max_exp = int(np.max(exp_fields))

            # Step 3: Compute scale and invScale
            # Check for special cases
            is_inf = (max_exp == BF16_INF_VAL)
            is_zero = (max_exp == 0)

            # Clamp to lower bound
            if max_exp < exp_lower_bound and not is_zero:
                max_exp = exp_lower_bound

            shared_exp = max_exp - exp_lower_bound
            if is_zero:
                shared_exp = 0

            # mxScale = sharedExp >> 7 (extract pure exponent value)
            mx_scale_val = shared_exp >> BF16_EXP_SHR_BITS

            # Special cases for mxScale
            if is_inf:
                mx_scale_val = FP8_E8M0_NAN_VAL  # NaN
            elif is_zero:
                mx_scale_val = 0

            y_scale[row, blk] = np.uint8(mx_scale_val & 0xFF)

            # invScale as bf16 value
            if is_inf:
                # NaN -> multiplication gives NaN -> saturated to fp8 NaN
                inv_scale_bf16 = BF16_NAN_VAL
            elif is_zero:
                inv_scale_bf16 = 0
            else:
                inv_scale_bf16 = BF16_EXP_INVSUB - shared_exp
                if inv_scale_bf16 == 0:
                    # Special case: use minimum scale
                    inv_scale_bf16 = FP8_E8M0_SPECIAL_MIN

            # Convert invScale bf16 bits to float
            inv_scale_f32 = bf16_bits_to_float32(np.array([inv_scale_bf16], dtype=np.uint16))[0]

            # Step 4: Quantize: y_quant = saturated_cast_to_fp8(block * inv_scale)
            scaled = block * inv_scale_f32

            # Cast to fp8
            if dst_type == "e4m3":
                y_quant[row, start:end] = cast_to_fp8_e4m3(scaled)
            else:
                y_quant[row, start:end] = cast_to_fp8_e5m2(scaled)

    # Reshape outputs
    y_quant = y_quant.reshape(original_shape)
    scale_shape = list(original_shape[:-1]) + [num_blocks]
    y_scale = y_scale.reshape(scale_shape)

    return y_quant, y_scale


# ---------------------------------------------------------------------------
# FP8 cast helpers
# ---------------------------------------------------------------------------
def cast_to_fp8_e4m3(values):
    """
    Cast float32 values to fp8_e4m3fn format (saturated, round-to-nearest-even).
    Returns uint8 array.

    fp8_e4m3fn: [1:4:3], bias=7, max=448, no Inf, NaN=0x7f
    """
    result = np.zeros_like(values, dtype=np.uint8)
    for i, v in enumerate(values.flat):
        result.flat[i] = _float_to_fp8_e4m3(float(v))
    return result


def cast_to_fp8_e5m2(values):
    """
    Cast float32 values to fp8_e5m2 format (saturated, round-to-nearest-even).
    Returns uint8 array.

    fp8_e5m2: [1:5:2], bias=15, max=57344, Inf=0x7c, NaN=0x7d+
    """
    result = np.zeros_like(values, dtype=np.uint8)
    for i, v in enumerate(values.flat):
        result.flat[i] = _float_to_fp8_e5m2(float(v))
    return result


def _float_to_fp8_e4m3(value):
    """Convert a single float to fp8_e4m3fn (saturated, round-to-nearest-even)."""
    if math.isnan(value):
        return 0x7F  # NaN

    sign = 0
    if value < 0:
        sign = 1
        value = -value

    # Max representable value for e4m3fn: 448
    max_val = 448.0
    if value >= max_val:
        # Saturate (no Inf in e4m3fn)
        return (sign << 7) | 0x7E  # 0x7E = max positive = 448

    if value == 0:
        return sign << 7

    # E4M3: bias=7, exponent bits=4, mantissa bits=3
    bias = 7
    exp_bits = 4
    man_bits = 3

    # Compute exponent and mantissa
    # Normal range: 2^(1-bias) to 2^(2^exp_bits - 2 - bias) * (1 + (2^man_bits - 1)/2^man_bits)
    # Subnormal range: below 2^(1-bias)
    min_normal = 2.0 ** (1 - bias)  # 2^(-6) = 0.015625

    if value < min_normal:
        # Subnormal: e=0, mantissa encodes value / 2^(1-bias-man_bits)
        # value = mantissa * 2^(1-bias) / 2^man_bits = mantissa * 2^(1-bias-man_bits)
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = int(round(mantissa))
        mantissa_int = min(mantissa_int, (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    else:
        # Normal: value = 2^(e-bias) * (1 + mantissa/2^man_bits)
        exp = int(math.floor(math.log2(value)))
        # Clamp exponent
        max_exp = (1 << exp_bits) - 2 - bias  # 7 for e4m3fn (no Inf)
        if exp > max_exp:
            exp = max_exp
        mantissa_float = value / (2.0 ** exp) - 1.0
        mantissa_int = int(round(mantissa_float * (1 << man_bits)))
        if mantissa_int >= (1 << man_bits):
            mantissa_int = 0
            exp += 1
            if exp > max_exp:
                # Saturate
                return (sign << 7) | 0x7E
        biased_exp = exp + bias
        if biased_exp <= 0:
            # Fell into subnormal range due to rounding
            mantissa = value / (2.0 ** (1 - bias - man_bits))
            mantissa_int = int(round(mantissa))
            mantissa_int = min(mantissa_int, (1 << man_bits) - 1)
            return (sign << 7) | mantissa_int
        return (sign << 7) | (biased_exp << man_bits) | mantissa_int


def _float_to_fp8_e5m2(value):
    """Convert a single float to fp8_e5m2 (saturated, round-to-nearest-even)."""
    if math.isnan(value):
        return 0x7F  # NaN

    sign = 0
    if value < 0:
        sign = 1
        value = -value

    # Max representable value for e5m2: 57344
    max_val = 57344.0
    if value > max_val:
        # Saturate to max (not Inf, matching SAT mode)
        return (sign << 7) | 0x7B  # 0x7B = max finite positive

    if math.isinf(value):
        return (sign << 7) | 0x7C  # Inf

    if value == 0:
        return sign << 7

    # E5M2: bias=15, exponent bits=5, mantissa bits=2
    bias = 15
    exp_bits = 5
    man_bits = 2

    min_normal = 2.0 ** (1 - bias)  # 2^(-14)

    if value < min_normal:
        # Subnormal
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = int(round(mantissa))
        mantissa_int = min(mantissa_int, (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    else:
        exp = int(math.floor(math.log2(value)))
        max_exp = (1 << exp_bits) - 2 - bias  # 15 for e5m2
        if exp > max_exp:
            exp = max_exp
        mantissa_float = value / (2.0 ** exp) - 1.0
        mantissa_int = int(round(mantissa_float * (1 << man_bits)))
        if mantissa_int >= (1 << man_bits):
            mantissa_int = 0
            exp += 1
            if exp > max_exp:
                return (sign << 7) | 0x7B  # Saturate
        biased_exp = exp + bias
        if biased_exp <= 0:
            mantissa = value / (2.0 ** (1 - bias - man_bits))
            mantissa_int = int(round(mantissa))
            mantissa_int = min(mantissa_int, (1 << man_bits) - 1)
            return (sign << 7) | mantissa_int
        return (sign << 7) | (biased_exp << man_bits) | mantissa_int


# ---------------------------------------------------------------------------
# E8M0 decode helper (for verification)
# ---------------------------------------------------------------------------
def e8m0_to_float(e8m0_val):
    """Convert a float8_e8m0 value (uint8) to its float representation."""
    if e8m0_val == 0xFF:
        return float('nan')
    if e8m0_val == 0x00:
        return 2.0 ** (-127)  # Smallest positive value
    return 2.0 ** (int(e8m0_val) - 127)


def fp8_e4m3_to_float(val):
    """Convert fp8_e4m3fn uint8 to float."""
    sign = (val >> 7) & 1
    exp = (val >> 3) & 0xF
    man = val & 0x7

    if exp == 0xF and man == 0x7:
        return float('nan')

    if exp == 0:
        # Subnormal
        result = (man / 8.0) * (2.0 ** (-6))
    else:
        result = (1.0 + man / 8.0) * (2.0 ** (exp - 7))

    return -result if sign else result


def fp8_e5m2_to_float(val):
    """Convert fp8_e5m2 uint8 to float."""
    sign = (val >> 7) & 1
    exp = (val >> 2) & 0x1F
    man = val & 0x3

    if exp == 0x1F:
        if man == 0:
            return float('-inf') if sign else float('inf')
        return float('nan')

    if exp == 0:
        result = (man / 4.0) * (2.0 ** (-14))
    else:
        result = (1.0 + man / 4.0) * (2.0 ** (exp - 15))

    return -result if sign else result


# ---------------------------------------------------------------------------
# AddRmsNorm computation
# ---------------------------------------------------------------------------
def add_rms_norm_golden(x1, x2, gamma, epsilon=1e-6):
    """
    Compute AddRmsNorm in float32.

    Args:
        x1, x2: input tensors, shape [batch, ..., hidden_size]
        gamma: scale weight, shape [hidden_size]
        epsilon: small constant

    Returns:
        add_out: x1 + x2 (in original dtype precision model)
        norm_out: gamma * add_out / rms (in float32)
    """
    x1_f32 = x1.astype(np.float32)
    x2_f32 = x2.astype(np.float32)
    gamma_f32 = gamma.astype(np.float32)

    # Add
    add_out_f32 = x1_f32 + x2_f32

    # RmsNorm
    variance = np.mean(np.square(add_out_f32), axis=-1, keepdims=True)
    rms = np.sqrt(variance + epsilon)
    rstd = 1.0 / rms
    norm_out_f32 = add_out_f32 * rstd * gamma_f32

    return add_out_f32, norm_out_f32


# ---------------------------------------------------------------------------
# Full pipeline: AddRmsNorm + MXFP8 Quant
# ---------------------------------------------------------------------------
def add_rms_norm_mxfp8_quant_golden(x1, x2, gamma, epsilon=1e-6, dst_type="e4m3",
                                     x_dtype_str="bfloat16"):
    """
    Full golden computation for AddRmsNormMxfp8Quant.

    The computation models the hardware behavior:
    1. Add is done in the input precision for fp16, in fp32 for bf16
       (matching the executor pattern from add_rms_norm)
    2. RmsNorm is done in fp32
    3. For bf16: norm multiplication (normalized * gamma) is done in fp32->bf16->fp32
       For fp16: norm multiplication is done via cast to fp16 first
    4. MXFP8 quantization is done on the norm_out in float32

    Returns:
        y_quant: uint8 array, shape same as x1
        y_scale: uint8 array, shape [..., ceil(hidden_size/32)]
        x_out:   residual output in original dtype, same shape as x1
    """
    hidden_size = x1.shape[-1]

    # Pad hidden_size to multiple of 32 if needed (for MXFP8 block alignment)
    pad_size = 0
    if hidden_size % MX_BLOCK_SIZE != 0:
        pad_size = MX_BLOCK_SIZE - (hidden_size % MX_BLOCK_SIZE)

    x1_f32 = x1.astype(np.float32)
    x2_f32 = x2.astype(np.float32)
    gamma_f32 = gamma.astype(np.float32)

    # Step 1: Add
    # Model the precision behavior based on input dtype
    if x_dtype_str == "float16":
        # FP16 add: done in fp16 precision
        add_out_native = (x1.astype(np.float16) + x2.astype(np.float16))
        add_out_f32 = add_out_native.astype(np.float32)
        x_out = add_out_native  # residual output in fp16
    else:
        # BF16 add: done in fp32 then cast back
        add_out_f32 = x1_f32 + x2_f32
        if HAS_TORCH:
            x_out_torch = torch.from_numpy(add_out_f32).to(torch.bfloat16)
            x_out = x_out_torch  # Keep as torch bf16 tensor, handle in save
        elif HAS_TF:
            x_out = add_out_f32.astype(bf16_np)
        else:
            # Truncate fp32 -> bf16 by zeroing lower 16 mantissa bits
            x_out = truncate_to_bf16(add_out_f32)

    # Step 2: RmsNorm in fp32
    variance = np.mean(np.square(add_out_f32), axis=-1, keepdims=True)
    rms = np.sqrt(variance + 1e-6 * 0 + epsilon)  # just epsilon, not 1e-6*0
    rstd = 1.0 / rms

    # Step 3: Normalize and apply gamma
    # Model precision: for bf16, normalize in fp32 then gamma multiply in bf16 precision
    if x_dtype_str == "bfloat16":
        normalized_f32 = add_out_f32 * rstd
        # Cast normalized to bf16 then back to fp32, then multiply by gamma in fp32
        # This models the hardware path: Mul in bf16 domain for gamma
        if HAS_TORCH:
            normalized_bf16 = torch.from_numpy(normalized_f32).to(torch.bfloat16)
            gamma_bf16 = torch.from_numpy(gamma_f32).to(torch.bfloat16)
            norm_out_bf16 = normalized_bf16 * gamma_bf16
            norm_out_f32 = norm_out_bf16.to(torch.float32).numpy()
        else:
            norm_out_f32 = normalized_f32 * gamma_f32
    else:
        # FP16: normalized -> fp16, multiply gamma in fp16, then back
        normalized_f32 = add_out_f32 * rstd
        normalized_fp16 = normalized_f32.astype(np.float16)
        norm_out_fp16 = normalized_fp16 * gamma.astype(np.float16)
        norm_out_f32 = norm_out_fp16.astype(np.float32)

    # Step 4: Pad for MXFP8 if needed
    if pad_size > 0:
        pad_width = [(0, 0)] * (len(norm_out_f32.shape) - 1) + [(0, pad_size)]
        norm_out_padded = np.pad(norm_out_f32, pad_width, mode='constant', constant_values=0)
    else:
        norm_out_padded = norm_out_f32

    # Step 5: MXFP8 quantize
    y_quant_padded, y_scale = mxfp8_quantize(norm_out_padded, dst_type)

    # Remove padding from y_quant
    if pad_size > 0:
        y_quant = y_quant_padded[..., :hidden_size]
    else:
        y_quant = y_quant_padded

    return y_quant, y_scale, x_out


def truncate_to_bf16(f32_arr):
    """Truncate float32 to bfloat16 precision by zeroing lower 16 bits."""
    f32_bits = f32_arr.view(np.uint32)
    bf16_bits = f32_bits & 0xFFFF0000
    return bf16_bits.view(np.float32)


# ---------------------------------------------------------------------------
# Scale shape computation
# ---------------------------------------------------------------------------
def compute_scale_shape(x_shape):
    """Compute y_scale shape: [..., ceil_align(ceil(hidden_size/32), 2)]."""
    hidden_size = x_shape[-1]
    num_scales = (hidden_size + MX_BLOCK_SIZE - 1) // MX_BLOCK_SIZE
    # Align to even number
    num_scales_aligned = (num_scales + 1) // 2 * 2
    return list(x_shape[:-1]) + [num_scales_aligned]


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def gen_data_and_golden(x_shape_str, gamma_shape_str, x_dtype_str="bfloat16",
                        dst_type_str="e4m3", epsilon=1e-6):
    """
    Generate input data and golden outputs, saving to binary files.

    File naming convention:
        {dtype}_{dst_type}_input_x1.bin
        {dtype}_{dst_type}_input_x2.bin
        {dtype}_{dst_type}_input_gamma.bin
        {dtype}_{dst_type}_golden_y.bin       (uint8, fp8 values)
        {dtype}_{dst_type}_golden_y_scale.bin (uint8, e8m0 values)
        {dtype}_{dst_type}_golden_x.bin       (residual, in x_dtype)
    """
    # Parse shapes
    x_shape = tuple(int(d) for d in x_shape_str.split(","))
    gamma_shape = tuple(int(d) for d in gamma_shape_str.split(","))
    hidden_size = x_shape[-1]

    assert gamma_shape == (hidden_size,), \
        f"gamma_shape {gamma_shape} must be ({hidden_size},)"

    # Determine numpy dtype
    if x_dtype_str == "float16":
        np_dtype = np.float16
        dtype_tag = "float16"
    elif x_dtype_str in ("bfloat16", "bf16"):
        dtype_tag = "bfloat16"
        if HAS_TORCH:
            np_dtype = np.float32  # Generate as float32, convert later
        elif HAS_TF:
            np_dtype = bf16_np
        else:
            np_dtype = np.float32
    else:
        raise ValueError(f"Unsupported x_dtype: {x_dtype_str}")

    dst_tag = dst_type_str  # "e4m3" or "e5m2"
    prefix = f"{dtype_tag}_{dst_tag}"

    # Generate random input data
    np.random.seed(42)  # Reproducible

    if dtype_tag == "bfloat16":
        # Generate in float32 then truncate to bf16 precision
        x1_f32 = np.random.uniform(-2.0, 2.0, x_shape).astype(np.float32)
        x2_f32 = np.random.uniform(-2.0, 2.0, x_shape).astype(np.float32)
        gamma_f32 = np.random.uniform(0.5, 1.5, gamma_shape).astype(np.float32)

        if HAS_TORCH:
            x1_data = torch.from_numpy(x1_f32).to(torch.bfloat16)
            x2_data = torch.from_numpy(x2_f32).to(torch.bfloat16)
            gamma_data = torch.from_numpy(gamma_f32).to(torch.bfloat16)
            # Save as bf16 binary
            x1_bytes = x1_data.view(torch.int16).numpy().astype(np.int16)
            x2_bytes = x2_data.view(torch.int16).numpy().astype(np.int16)
            gamma_bytes = gamma_data.view(torch.int16).numpy().astype(np.int16)
            x1_bytes.tofile(f"{prefix}_input_x1.bin")
            x2_bytes.tofile(f"{prefix}_input_x2.bin")
            gamma_bytes.tofile(f"{prefix}_input_gamma.bin")
            # For golden computation, use float32 versions
            x1_np = x1_data.to(torch.float32).numpy()
            x2_np = x2_data.to(torch.float32).numpy()
            gamma_np = gamma_data.to(torch.float32).numpy()
        elif HAS_TF:
            x1_np = x1_f32.astype(bf16_np)
            x2_np = x2_f32.astype(bf16_np)
            gamma_np = gamma_f32.astype(bf16_np)
            x1_np.tofile(f"{prefix}_input_x1.bin")
            x2_np.tofile(f"{prefix}_input_x2.bin")
            gamma_np.tofile(f"{prefix}_input_gamma.bin")
        else:
            # Fallback: truncate to bf16 precision
            x1_np = truncate_to_bf16(x1_f32)
            x2_np = truncate_to_bf16(x2_f32)
            gamma_np = truncate_to_bf16(gamma_f32)
            x1_np.tofile(f"{prefix}_input_x1.bin")
            x2_np.tofile(f"{prefix}_input_x2.bin")
            gamma_np.tofile(f"{prefix}_input_gamma.bin")
    else:
        # FP16
        x1_np = np.random.uniform(-2.0, 2.0, x_shape).astype(np.float16)
        x2_np = np.random.uniform(-2.0, 2.0, x_shape).astype(np.float16)
        gamma_np = np.random.uniform(0.5, 1.5, gamma_shape).astype(np.float16)
        x1_np.tofile(f"{prefix}_input_x1.bin")
        x2_np.tofile(f"{prefix}_input_x2.bin")
        gamma_np.tofile(f"{prefix}_input_gamma.bin")

    # Compute golden outputs
    y_quant, y_scale, x_out = add_rms_norm_mxfp8_quant_golden(
        x1_np, x2_np, gamma_np,
        epsilon=epsilon,
        dst_type=dst_tag,
        x_dtype_str=dtype_tag
    )

    # Save golden outputs
    y_quant.astype(np.uint8).tofile(f"{prefix}_golden_y.bin")
    y_scale.astype(np.uint8).tofile(f"{prefix}_golden_y_scale.bin")

    # Save residual output
    if dtype_tag == "bfloat16" and HAS_TORCH:
        if isinstance(x_out, torch.Tensor):
            x_out_save = x_out.view(torch.int16).numpy().astype(np.int16)
        else:
            x_out_torch = torch.from_numpy(x_out.astype(np.float32)).to(torch.bfloat16)
            x_out_save = x_out_torch.view(torch.int16).numpy().astype(np.int16)
        x_out_save.tofile(f"{prefix}_golden_x.bin")
    else:
        x_out_np = np.asarray(x_out)
        x_out_np.tofile(f"{prefix}_golden_x.bin")

    # Print summary
    print(f"Generated data for {prefix}:")
    print(f"  x_shape:     {x_shape}")
    print(f"  gamma_shape: {gamma_shape}")
    print(f"  y shape:     {y_quant.shape} (uint8, fp8_{dst_tag})")
    print(f"  y_scale shape: {y_scale.shape} (uint8, float8_e8m0)")
    print(f"  x_out shape: {x_shape} ({dtype_tag})")
    print(f"  epsilon:     {epsilon}")

    # Print sample values for verification
    flat_y = y_quant.flatten()
    flat_scale = y_scale.flatten()
    if dst_tag == "e4m3":
        sample_vals = [fp8_e4m3_to_float(int(v)) for v in flat_y[:8]]
    else:
        sample_vals = [fp8_e5m2_to_float(int(v)) for v in flat_y[:8]]
    sample_scales = [e8m0_to_float(int(v)) for v in flat_scale[:4]]
    print(f"  y sample (as float): {sample_vals}")
    print(f"  y_scale sample (as float): {sample_scales}")

    return y_quant, y_scale, x_out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 5:
        print("Usage: python gen_data.py <x_shape> <gamma_shape> <x_dtype> <dst_type> [epsilon]")
        print("  x_shape:     e.g. '2,2560'")
        print("  gamma_shape: e.g. '2560'")
        print("  x_dtype:     'float16' or 'bfloat16'")
        print("  dst_type:    'e4m3' or 'e5m2'")
        print("  epsilon:     optional, default 1e-6")
        sys.exit(1)

    x_shape_str = sys.argv[1]
    gamma_shape_str = sys.argv[2]
    x_dtype_str = sys.argv[3]
    dst_type_str = sys.argv[4]
    epsilon = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-6

    # Clean old bin files
    os.system("rm -rf *.bin")

    gen_data_and_golden(x_shape_str, gamma_shape_str, x_dtype_str, dst_type_str, epsilon)


if __name__ == "__main__":
    main()
