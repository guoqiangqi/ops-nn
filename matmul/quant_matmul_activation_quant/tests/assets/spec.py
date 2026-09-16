# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""MXFP8 reference and TTK kernel / ACLNN / PyTorch TestSpecs."""

import math

import ml_dtypes
import numpy as np

try:  # TTK resolves float8_e8m0 through en_dtypes; mirror it so binary_equal
    # sees identical dtype strings on both sides (fallback keeps portability).
    from en_dtypes import float8_e8m0 as np_float8_e8m0
except ModuleNotFoundError:  # pragma: no cover
    np_float8_e8m0 = ml_dtypes.float8_e8m0fnu


__spec__ = {
    "quant_matmul_activation_quant": "QuantMatmulActivationQuantTestSpec",
    "aclnnQuantMatmulActivationQuant": "QuantMatmulActivationQuantAclnnTestSpec",
    "cann_ops_nn.ops.quant_matmul_activation_quant": "QuantMatmulActivationQuantE2ETestSpec",
}


def fp8_dtype(dtype):
    """Normalize GE dtype codes and framework dtype names."""
    if dtype in (23, 35) or "e5m2" in str(dtype).lower():
        return "float8_e5m2"
    if dtype in (24, 36) or "e4m3" in str(dtype).lower():
        return "float8_e4m3fn"
    raise ValueError("The MXFP8 reference requires E4M3FN or E5M2")


_FP32_TINY = np.float32(np.finfo(np.float32).tiny)


def _ftz_float32(value):
    """Flush FP32 subnormals to signed zero, as the 950 VF pipes do by default."""
    value = np.asarray(value, dtype=np.float32)
    signed_zero = np.copysign(np.float32(0.0), value)
    return np.where(np.abs(value) < _FP32_TINY, signed_zero, value).astype(
        np.float32, copy=False
    )


def _div_ftz_float32(lhs, rhs):
    """Model the kernel's FP32 Div under --cce-ftz=true (operands and quotient)."""
    lhs = _ftz_float32(lhs)
    rhs = _ftz_float32(rhs)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _ftz_float32(np.divide(lhs, rhs))


def decode_fp8(raw, dtype):
    """Decode all FP8 encodings, including signed zero, subnormals and NaNs."""
    raw = np.asarray(raw, dtype=np.uint8)
    is_e5m2 = fp8_dtype(dtype) == "float8_e5m2"
    mantissa_bits, bias = (2, 15) if is_e5m2 else (3, 7)
    exponent = (raw & 0x7F) >> mantissa_bits
    mantissa = raw & ((1 << mantissa_bits) - 1)
    fraction = mantissa.astype(np.float32) / (1 << mantissa_bits)
    normal = np.ldexp(1 + fraction, exponent.astype(np.int32) - bias)
    subnormal = np.ldexp(fraction, 1 - bias)
    result = np.where(exponent == 0, subnormal, normal)
    if is_e5m2:
        result = np.where(
            exponent == 31, np.where(mantissa == 0, np.inf, np.nan), result
        )
    else:
        result = np.where((exponent == 15) & (mantissa == 7), np.nan, result)
    return np.copysign(result, np.where(raw & 0x80, -1.0, 1.0)).astype(np.float32)


def encode_fp8(values, dtype):
    """Round-to-nearest-even mirroring the hardware FP32->FP8 SAT cast.

    Values past the last finite grid point are NOT software-clamped: they round
    into the E4M3 NaN slot (0x7F) or the E5M2 Inf slot (0x7C), matching the
    kernel's saturating cast at the RNE boundary (QuantizeFp8Vf keeps no clamp).
    """
    dtype = fp8_dtype(dtype)
    values = np.asarray(values, dtype=np.float64)
    is_e5m2 = dtype == "float8_e5m2"
    max_code = 0x7B if is_e5m2 else 0x7E
    table = decode_fp8(np.arange(max_code + 1, dtype=np.uint8), dtype).astype(
        np.float64
    )
    magnitude = np.abs(values)
    # RNE boundary of the first non-finite grid point: E4M3 448 -> 480 (0x7F,
    # midpoint 464); E5M2 57344 -> 65536 (0x7C, midpoint 61440). Ties go to
    # the even code: for E4M3 that is 126 (0x7E, the finite max), but for
    # E5M2 it is 124 (0x7C, the Inf slot), so an exact E5M2 tie overflows
    # while an exact E4M3 tie stays finite — both verified on Ascend950
    # (7.8k+ exact-464.0 elements resolve to 0x7E; exact-61440.0 -> 0x7C).
    overflow_mid = 61440.0 if is_e5m2 else 464.0
    overflow_code = np.uint8(0x7C if is_e5m2 else 0x7F)
    overflow = (magnitude >= overflow_mid) if is_e5m2 else (magnitude > overflow_mid)
    in_range = np.where(overflow, table[-1], magnitude)
    upper = np.minimum(np.searchsorted(table, in_range), max_code)
    lower = np.maximum(upper - 1, 0)
    lower_distance = in_range - table[lower]
    upper_distance = table[upper] - in_range
    use_upper = (upper_distance < lower_distance) | (
        (upper_distance == lower_distance) & ((upper & 1) == 0)
    )
    raw = np.where(use_upper, upper, lower).astype(np.uint8)
    raw = np.where(overflow, overflow_code, raw)
    # The E4M3 NaN slot is emitted without a sign bit (the hardware cast drops
    # it even for negative overflow); the E5M2 Inf slot keeps the sign.
    if is_e5m2:
        raw = raw | np.where(np.signbit(values), 0x80, 0).astype(np.uint8)
    else:
        raw = np.where(
            overflow, raw, raw | np.where(np.signbit(values), 0x80, 0).astype(np.uint8)
        )
    return np.where(np.isnan(values), np.uint8(0x7F), raw).astype(np.uint8)


def decode_e8m0(raw):
    """E8M0 byte 0 denotes 2**-127; byte 255 denotes NaN (there is no zero)."""
    raw = np.asarray(raw, dtype=np.uint8)
    result = np.ldexp(np.ones(raw.shape, dtype=np.float32), raw.astype(np.int32) - 127)
    return np.where(raw == 255, np.nan, result).astype(np.float32)


def quantize_mx(values, output_dtype, scale_alg=0):
    """Quantize FP32 values in 32-element groups, stored as ceil(N/64),2."""
    output_dtype = fp8_dtype(output_dtype)
    if scale_alg not in (0, 1):
        raise ValueError("MXFP8 supports scale_alg 0 or 1")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] <= 0:
        raise ValueError("Quantization requires a nonempty last dimension")
    width = values.shape[-1]
    rows = values.reshape(-1, width)
    quantized = np.empty(rows.shape, dtype=np.uint8)
    scales = np.zeros((len(rows), (width + 63) // 64 * 2), dtype=np.uint8)
    emax = 15 if output_dtype == "float8_e5m2" else 8
    for row_index, row in enumerate(rows):
        for offset in range(0, width, 32):
            block = row[offset : offset + 32]
            if not np.isfinite(block).all():
                scales[row_index, offset // 32] = 255
                quantized[row_index, offset : offset + len(block)] = 0x7F
                continue
            amax = float(np.max(np.abs(block)))
            code = 0
            if amax:
                mantissa, exponent = math.frexp(amax)
                exponent -= 1 + emax
                # qmax is exactly 1.75 * 2**emax for both FP8 formats.
                if scale_alg == 1 and mantissa * 2 > 1.75:
                    exponent += 1
                code = min(254, max(0, exponent + 127))
            scales[row_index, offset // 32] = code
            normalized = np.ldexp(block.astype(np.float64), 127 - code)
            quantized[row_index, offset : offset + len(block)] = encode_fp8(
                normalized, output_dtype
            )
    return (
        quantized.reshape(values.shape),
        scales.reshape(values.shape[:-1] + ((width + 63) // 64, 2)),
    )


def _dequantize_operand(values, scales, k_axis):
    # Finite FP8 * E8M0 can exceed FP32 even when the scaled dot product is finite.
    # Keep reference operands wide until the complete matmul result is rounded to FP32.
    values = np.asarray(values, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    k = values.shape[k_axis]
    groups = (k + 63) // 64
    expected = values.shape[:-2] + (
        (values.shape[-2], groups, 2) if k_axis == -1 else (groups, values.shape[-1], 2)
    )
    if scales.shape != expected:
        raise ValueError(f"MX scale shape must be {expected}, got {scales.shape}")
    if k_axis == -1:
        expanded = np.repeat(scales.reshape(scales.shape[:-2] + (-1,)), 32, axis=-1)[
            ..., :k
        ]
    else:
        paired = np.swapaxes(scales, -1, -2)
        expanded = np.repeat(
            paired.reshape(paired.shape[:-3] + (-1, values.shape[-1])), 32, axis=-2
        )
        expanded = expanded[..., :k, :]
    return values * expanded


def matmul_mx(
    x1, x2, x1_scale, x2_scale, bias=None, transpose_x1=False, transpose_x2=False
):
    """Broadcast all batch axes; add the full-N FP32 bias before activation."""
    if x1_scale is None or x2_scale is None:
        raise ValueError("MX inputs require explicit x1_scale and x2_scale")
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if not 2 <= x1.ndim <= 6 or not 2 <= x2.ndim <= 6 or min(*x1.shape, *x2.shape) <= 0:
        raise ValueError("Inputs must be nonempty tensors with rank 2 through 6")
    a = _dequantize_operand(x1, x1_scale, -2 if transpose_x1 else -1)
    b = _dequantize_operand(x2, x2_scale, -1 if transpose_x2 else -2)
    if transpose_x1:
        a = np.swapaxes(a, -1, -2)
    if transpose_x2:
        b = np.swapaxes(b, -1, -2)
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("The contraction dimensions must match")
    result = np.matmul(a, b).astype(np.float32)
    if bias is not None:
        bias = np.asarray(bias, dtype=np.float32)
        valid_shapes = [(result.shape[-1],)]
        if result.ndim == 3:
            valid_shapes.append((result.shape[0], 1, result.shape[-1]))
        if bias.shape not in valid_shapes:
            raise ValueError("Bias must be [N], or [B,1,N] for a rank-3 output")
        result = result + bias
    return result


def activate(values, activation_type):
    values = np.asarray(values, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        if activation_type == "swiglu":
            if values.shape[-1] % 2:
                raise ValueError("SwiGLU requires an even N")
            left, right = np.split(values, 2, axis=-1)
            # Mirror the kernel FP32 chain (Muls -> Exp -> Adds -> Div -> Mul)
            # under --cce-ftz=true: Exp and Div flush subnormal inputs/outputs,
            # while the final Mul and the BF16 cast keep them (the subnormal_bias
            # kernel UT relies on a subnormal SiLU*gate surviving into gluRes).
            exp_neg = _ftz_float32(np.exp(_ftz_float32(-left)))
            denom = np.float32(1.0) + exp_neg
            silu = _div_ftz_float32(left, denom)
            return silu * right
        if activation_type == "gelu_tanh":
            return (
                0.5
                * values
                * (
                    1
                    + np.tanh(
                        np.float32(math.sqrt(2 / math.pi))
                        * (values + np.float32(0.044715) * values**3)
                    )
                )
            )
        if activation_type == "gelu_erf":
            erf = np.vectorize(math.erf, otypes=[np.float32])(
                values / np.float32(math.sqrt(2))
            )
            return 0.5 * values * (1 + erf)
    raise ValueError("Unsupported activation_type")


def round_bfloat16(values):
    """RNE BF16 boundary used by the activation epilogues, in an FP32 array."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    rounded = np.where(np.isnan(values), bits | np.uint32(0x00400000), rounded).astype(
        np.uint32
    )
    return rounded.view(np.float32)


def reference(
    x1,
    x2,
    bias,
    x1_scale,
    x2_scale,
    *,
    activation_type="gelu_tanh",
    output_dtype="float8_e4m3fn",
    scale_alg=0,
    transpose_x1=False,
    transpose_x2=False,
):
    if activation_type == "swiglu" and transpose_x1:
        raise ValueError("SwiGLU requires transpose_x1=false")
    matrix = matmul_mx(x1, x2, x1_scale, x2_scale, bias, transpose_x1, transpose_x2)
    activated = round_bfloat16(activate(matrix, activation_type))
    return quantize_mx(activated, output_dtype, scale_alg)


def _numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32)
    return value.detach().cpu().float().numpy()


def _raw_outputs(raw_y, raw_scale, dtype, torch_output=False):
    """Return the quantized y codes and the E8M0 scale bytes in storage dtypes.

    TTK's default comparison then routes each output independently and reports
    one precision per output: y (FP8) through mix_tolerance on the decoded
    values, y_scale (E8M0) through binary_equal on the raw bytes.
    """
    is_e5m2 = fp8_dtype(dtype) == "float8_e5m2"
    if torch_output:
        import torch

        return [
            torch.from_numpy(np.ascontiguousarray(raw_y, dtype=np.uint8)).view(
                torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
            ),
            torch.from_numpy(np.ascontiguousarray(raw_scale, dtype=np.uint8)).view(
                torch.float8_e8m0fnu
            ),
        ]
    return [
        np.ascontiguousarray(raw_y, dtype=np.uint8).view(
            ml_dtypes.float8_e5m2 if is_e5m2 else ml_dtypes.float8_e4m3fn
        ),
        np.ascontiguousarray(raw_scale, dtype=np.uint8).view(np_float8_e8m0),
    ]


# Per-output precision standard for TTK's default comparison routing
# (Spec.tolerance). y routes to mix_tolerance with the plain double-permille
# standard: an element is off when its relative error exceeds 1 permille
# (rtol=0.001, atol=0), and at most 1 permille of the elements may be off
# (required_matched_ratio=0.999). For FP8 outputs an adjacent-code difference
# already has a 3%-12% relative error, so the off-elements are exactly the
# code mismatches and the standard reads as a bit-error rate. The plain
# standard sets no outlier-magnitude cap, so max_abs_error_limit is the
# unreachable decoded-value spread (2x the finite max: E4M3 896, E5M2
# 114688); float('inf') is not usable because the metrics must survive the
# CSV literal_eval round trip. NaN/Inf mismatches still fail unconditionally
# (TTK built-in). y_scale routes to binary_equal via TTK's built-in
# float8_e8m0 handling: every scale byte must match exactly; a wrong scale
# algorithm must not pass by compensating FP8 values.
_MX_TOLERANCE = {
    "float8_e4m3fn": {
        "rtol": 0.001,
        "atol": 0.0,
        "required_matched_ratio": 0.999,
        "max_abs_error_limit": 896.0,
    },
    "float8_e5m2": {
        "rtol": 0.001,
        "atol": 0.0,
        "required_matched_ratio": 0.999,
        "max_abs_error_limit": 114688.0,
    },
}


class QuantMatmulActivationQuantTestSpec:
    tolerance = _MX_TOLERANCE

    @staticmethod
    def golden(
        x1,
        x2,
        bias,
        x1_scale,
        x2_scale,
        *,
        activation_type="gelu_tanh",
        y_dtype=36,
        transpose_x1=False,
        transpose_x2=False,
        scale_alg=0,
        quant_mode="mx",
        round_mode="rint",
        **kwargs,
    ):
        if quant_mode != "mx" or round_mode != "rint":
            raise ValueError("This TestSpec covers MXFP8 with rint")
        # TTK kernel path normalizes the first output dtype to float32, so the
        # FP8 kind must come from the y_dtype attribute (GE code 36/35 or name).
        dtype = y_dtype
        result = reference(
            *map(_numpy, (x1, x2, bias, x1_scale, x2_scale)),
            activation_type=activation_type,
            output_dtype=dtype,
            scale_alg=scale_alg,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
        )
        return _raw_outputs(*result, dtype)


class QuantMatmulActivationQuantAclnnTestSpec:
    tolerance = _MX_TOLERANCE

    @staticmethod
    def golden(
        x1,
        x2,
        x1ScaleOptional,
        x2Scale,
        biasOptional=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=4295032864,
        activationType="gelu_tanh",
        quantMode="mx",
        roundMode="rint",
        scaleAlg=0,
        dstTypeMax=0.0,
        yOut=None,
        yScaleOut=None,
        **kwargs,
    ):
        del dstTypeMax, yScaleOut
        if groupSize not in (0, 4295032864) or quantMode != "mx" or roundMode != "rint":
            raise ValueError("Invalid MXFP8 attributes")
        # TTK aclnn passes a float32 placeholder as yOut and promotes tensor
        # dtypes, so the FP8 kind of y must come from the explicit yDtype
        # attribute (GE code 36/35 or dtype name) when present.
        dtype = kwargs.get("yDtype")
        if dtype is None:
            # yOut is a promoted float32 placeholder; TTK's output_dtypes (the
            # CSV tensor_dtypes) carries the real y kind and wins over yOut.
            output_dtypes = kwargs.get("output_dtypes")
            if output_dtypes:
                dtype = output_dtypes[0]
        if dtype is None:
            dtype = str(yOut.dtype) if yOut is not None else str(x1.dtype)
        result = reference(
            *map(_numpy, (x1, x2, biasOptional, x1ScaleOptional, x2Scale)),
            activation_type=activationType,
            output_dtype=dtype,
            scale_alg=scaleAlg,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
        )
        return _raw_outputs(*result, dtype, torch_output=not isinstance(x1, np.ndarray))


class QuantMatmulActivationQuantE2ETestSpec:
    tolerance = _MX_TOLERANCE

    @staticmethod
    def golden(
        x1,
        x2,
        x2_scale,
        *,
        x1_scale=None,
        bias=None,
        output_dtype=None,
        activation_type="gelu_tanh",
        scale_alg=0,
        **kwargs,
    ):
        del kwargs
        # PyTorch views already express the logical matrix: no second transpose.
        dtype = output_dtype if output_dtype is not None else str(x1.dtype)
        result = reference(
            *map(_numpy, (x1, x2, bias, x1_scale, x2_scale)),
            activation_type=activation_type,
            output_dtype=dtype,
            scale_alg=scale_alg,
        )
        return _raw_outputs(*result, dtype, torch_output=not isinstance(x1, np.ndarray))
