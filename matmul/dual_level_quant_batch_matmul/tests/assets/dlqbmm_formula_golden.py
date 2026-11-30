# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent mathematical golden for DualLevelQuantBatchMatmul (TTK kernel).

For logical x1[M,K], x2[N,K], G0=level0_group_size, G1=level1_group_size:

  y[m,n] = bias[n] + sum_i s10[m,i] * s20[i,n] *
      sum_{j: i*G0 <= j*G1 < min((i+1)*G0,K)}
          sum_{k=j*G1}^{min((j+1)*G1,K)-1}
              (s11[m,j//2,j%2] * x1[m,k]) *
              (s21[n,j//2,j%2] * x2[n,k])

Group sizes count K elements, not the number of groups. Level1 indices are
global K-group indices, including when a new level0 group starts. An unused
last level1 scale lane and all NZ padding are ignored, even if they are NaN.

The calculation uses FP64, applies level0 scales AFTER each inner sum, and
adds bias ONCE. This is a mathematical reference, not a simulation of device
FP32 instruction rounding. No existing operator golden/helper is imported.

Inputs contain numeric values: numpy floating arrays, or en_dtypes FP4/E8M0
arrays that support astype(float32). Plain uint8/int8 encodings are rejected;
decode them explicitly with decode_fp4_packed / decode_e8m0 first. FP4 bytes
store the first value in the LOW nibble. x2 must be NZ
[ceil(K/64),ceil(N/16),16,64] in logical FP4 elements (not packed bytes).

TTK entry: DualLevelQuantBatchMatmulTestSpec.golden returns [y]. Select this
file explicitly with --plugin to avoid the old plugin for the same op.
Only the documented transpose_x1=False / transpose_x2=True mode and 512 / 32
group sizes are accepted by the operator entry. The formula function permits
other positive G0/G1 for small hand-checkable examples.
Dependencies: numpy; ml_dtypes only for bfloat16 output.
"""

import operator

import numpy as np


def decode_fp4_packed(data):
    """Decode int8/uint8 E2M1 bytes; double the last dimension, low nibble first."""
    data = np.asarray(data)
    if data.dtype not in (np.dtype("int8"), np.dtype("uint8")) or data.ndim == 0:
        raise ValueError("packed FP4 must be a non-scalar int8/uint8 array")
    bits = data.view(np.uint8)
    codes = np.stack((bits & 15, bits >> 4), axis=-1)
    # E2M1: sign bit, two exponent bits (bias 1), one fraction bit.
    exponent = (codes >> 1) & 3
    fraction = codes & 1
    magnitude = np.where(exponent == 0, fraction * 0.5,
                         np.ldexp(1.0 + fraction * 0.5, exponent.astype(np.int32) - 1))
    values = np.where(codes & 8, -magnitude, magnitude)
    return values.reshape(data.shape[:-1] + (data.shape[-1] * 2,))


def decode_e8m0(data):
    """Decode E8M0 bytes: codes 0..254 mean 2**(code-127); code 255 is NaN."""
    data = np.asarray(data)
    if data.dtype not in (np.dtype("int8"), np.dtype("uint8")):
        raise ValueError("encoded E8M0 must be an int8/uint8 array")
    bits = data.view(np.uint8)
    return np.where(bits == 255, np.nan, np.ldexp(1.0, bits.astype(np.int32) - 127))


def _numeric(value, name):
    array = np.asarray(value)
    if array.dtype.kind in "biucOSU":
        raise TypeError(f"{name} must contain floating numeric values, not {array.dtype}")
    # Native numpy floats keep their precision. Custom low-bit dtypes often
    # implement only float32 casts; all their finite values fit exactly there.
    if array.dtype.kind != "f":
        array = array.astype(np.float32)
    return array.astype(np.float64)


def _shape(array, expected, name):
    if array.shape != expected:
        raise ValueError(f"{name}: expected shape {expected}, got {array.shape}")


def _group_sizes(level0_group_size, level1_group_size):
    sizes = []
    for name, value in (("level0_group_size", level0_group_size),
                        ("level1_group_size", level1_group_size)):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer")
        try:
            size = operator.index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a positive integer") from exc
        if size <= 0:
            raise ValueError(f"{name} must be a positive integer")
        sizes.append(size)
    if sizes[0] % sizes[1]:
        raise ValueError("level0_group_size must be divisible by level1_group_size")
    return sizes


def formula_reference(x1, x2, x1_level0_scale, x1_level1_scale,
                      x2_level0_scale, x2_level1_scale, bias=None, *,
                      level0_group_size=512, level1_group_size=32):
    """Return unrounded FP64 [M,N] from logical x1[M,K] and x2[N,K]."""
    g0, g1 = _group_sizes(level0_group_size, level1_group_size)
    a, b, a0, a1, b0, b1 = (
        _numeric(value, name) for name, value in (
            ("x1", x1), ("x2", x2), ("x1_level0_scale", x1_level0_scale),
            ("x1_level1_scale", x1_level1_scale),
            ("x2_level0_scale", x2_level0_scale),
            ("x2_level1_scale", x2_level1_scale)))
    if a.ndim != 2 or b.ndim != 2 or min(a.shape + b.shape) <= 0:
        raise ValueError("x1 and x2 must be nonempty 2D logical matrices")
    m, k = a.shape
    n = b.shape[0]
    _shape(b, (n, k), "x2")
    groups0 = (k + g0 - 1) // g0
    pairs1 = (k + 2 * g1 - 1) // (2 * g1)
    _shape(a0, (m, groups0), "x1_level0_scale")
    _shape(b0, (groups0, n), "x2_level0_scale")
    _shape(a1, (m, pairs1, 2), "x1_level1_scale")
    _shape(b1, (n, pairs1, 2), "x2_level1_scale")
    bias_values = None if bias is None else _numeric(bias, "bias")
    if bias_values is not None:
        _shape(bias_values, (n,), "bias")

    result = np.zeros((m, n), dtype=np.float64)
    # Bound temporary [M,N] storage even for large testcases. Blocking only
    # partitions output elements; it does not alter K summation order.
    for row in range(0, m, 128):
        for col in range(0, n, 256):
            rows, cols = slice(row, row + 128), slice(col, col + 256)
            tile = result[rows, cols]
            for start0 in range(0, k, g0):
                group0 = start0 // g0
                stop0 = min(start0 + g0, k)
                inner = np.zeros_like(tile)
                for start1 in range(start0, stop0, g1):
                    group1 = start1 // g1
                    pair, lane = divmod(group1, 2)
                    stop1 = min(start1 + g1, stop0)
                    left = a[rows, start1:stop1] * a1[rows, pair, lane, None]
                    right = b[cols, start1:stop1] * b1[cols, pair, lane, None]
                    inner += left @ right.T
                outer = a0[rows, group0, None] * b0[group0, cols][None, :]
                tile += outer * inner
            if bias_values is not None:
                tile += bias_values[cols][None, :]
    return result


def _logical_x2(x2, n, k, input_formats, input_ori_shapes):
    array = np.asarray(x2)
    if input_ori_shapes and len(input_ori_shapes) > 1 and input_ori_shapes[1] is not None:
        if tuple(input_ori_shapes[1]) != (n, k):
            raise ValueError(f"x2 input_ori_shapes must describe logical [N,K] = {(n, k)}")
    if input_formats and len(input_formats) > 1 and input_formats[1] != "FRACTAL_NZ":
        raise ValueError("x2 format must be FRACTAL_NZ")
    expected = ((k + 63) // 64, (n + 15) // 16, 16, 64)
    _shape(array, expected, "NZ x2 (logical FP4 elements)")
    # NZ[k//64,n//16,n%16,k%64] -> ND[n,k]; crop before arithmetic.
    return array.transpose(1, 2, 0, 3).reshape(expected[1] * 16, expected[0] * 64)[:n, :k]


def _cast_output(values, dtype, output_dtypes):
    if dtype not in (1, 27):
        raise ValueError("dtype must be 1 (float16) or 27 (bfloat16)")
    target = output_dtypes[0] if output_dtypes else ("float16" if dtype == 1 else "bfloat16")
    # TTK Promote supplies float32/float64 output_dtypes. Honor that request
    # instead of prematurely rounding to the device's 16-bit output type.
    if str(target) == "bfloat16":
        try:
            from ml_dtypes import bfloat16
        except ImportError as exc:
            raise ImportError("bfloat16 output requires ml_dtypes") from exc
        target = bfloat16
    target = np.dtype(target)
    if target.name not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError(f"unsupported golden output dtype: {target}")
    return values.astype(target)


class DualLevelQuantBatchMatmulTestSpec:
    """TTK kernel plugin with the operator's input order and [y] return format."""

    @staticmethod
    def golden(x1, x2, x1_level0_scale, x1_level1_scale,
               x2_level0_scale, x2_level1_scale, bias=None, *, dtype=1,
               transpose_x1=False, transpose_x2=True,
               level0_group_size=512, level1_group_size=32, **kwargs):
        if transpose_x1 != False or transpose_x2 != True:
            raise ValueError("this operator requires transpose_x1=False, transpose_x2=True")
        if level0_group_size != 512 or level1_group_size != 32:
            raise ValueError("this operator requires level0_group_size=512, level1_group_size=32")
        if np.ndim(x1) != 2 or np.ndim(x2_level0_scale) != 2:
            raise ValueError("x1 and x2_level0_scale must be 2D")
        k = np.shape(x1)[1]
        n = np.shape(x2_level0_scale)[1]
        x2_nd = _logical_x2(x2, n, k, kwargs.get("input_formats"), kwargs.get("input_ori_shapes"))
        values = formula_reference(
            x1, x2_nd, x1_level0_scale, x1_level1_scale,
            x2_level0_scale, x2_level1_scale, bias,
            level0_group_size=level0_group_size, level1_group_size=level1_group_size)
        return [_cast_output(values, dtype, kwargs.get("output_dtypes"))]


__spec__ = {"dual_level_quant_batch_matmul": "DualLevelQuantBatchMatmulTestSpec"}
