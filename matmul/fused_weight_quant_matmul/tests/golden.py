# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent NumPy oracle. No kernel tiling/address implementation is imported."""

import numpy as np


def pack_int4(values):
    a = np.asarray(values)
    if np.any((a < -8) | (a > 7)) or np.any(a != np.floor(a)):
        raise ValueError("signed int4 range is [-8,7]")
    nib = a.astype(np.int8).reshape(-1).astype(np.uint8) & 15
    if nib.size % 2:
        nib = np.pad(nib, (0, 1))
    return nib[0::2] | (nib[1::2] << 4)


def unpack_int4(packed, shape):
    b = np.asarray(packed, dtype=np.uint8).reshape(-1)
    count = int(np.prod(shape))
    if b.size != (count + 1) // 2:
        raise ValueError("incorrect packed byte count")
    n = np.stack((b & 15, b >> 4), axis=1).reshape(-1)[:count].astype(np.int8)
    return np.where(n >= 8, n - 16, n).astype(np.int8).reshape(shape)


def to_nz(logical):
    """VC INT4: batch+[column_outer,row_outer,row_inner16,column_inner16]."""
    a = np.asarray(logical)
    r, c = a.shape[-2:]
    rp, cp = (r + 15) // 16 * 16, (c + 15) // 16 * 16
    out = np.zeros(a.shape[:-2] + (rp, cp), dtype=a.dtype)
    out[..., :r, :c] = a
    b = out.reshape(a.shape[:-2] + (rp // 16, 16, cp // 16, 16))
    return b.swapaxes(-4, -2).swapaxes(-3, -2).copy()


def from_nz(storage, logical_shape):
    a = np.asarray(storage)
    r, c = logical_shape[-2:]
    expected = tuple(logical_shape[:-2]) + ((c + 15) // 16, (r + 15) // 16, 16, 16)
    if a.shape != expected:
        raise ValueError("incorrect NZ storage shape")
    b = a.swapaxes(-3, -2).swapaxes(-4, -2)
    return b.reshape(
        tuple(logical_shape[:-2]) + (((r + 15) // 16) * 16, ((c + 15) // 16) * 16)
    )[..., :r, :c].copy()


def pack_quant_scale(scale, embedded_offset=0):
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    offset = np.asarray(embedded_offset)
    if np.any(offset != np.rint(offset)) or np.any((offset < -256) | (offset > 255)):
        raise ValueError("embedded offset must be signed 9-bit integer")
    return (
        scale.view(np.uint32).astype(np.uint64)
        | np.uint64(1 << 46)
        | (
            (offset.astype(np.int64).astype(np.uint64) & np.uint64(511))
            << np.uint64(37)
        )
    )


def unpack_quant_scale(packed):
    """Reference: matmul/common/tests/st/arch35/matmul_quant_util.py."""
    p = np.asarray(packed, dtype=np.uint64)
    scale = (p.astype(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
    off = ((p >> np.uint64(37)) & np.uint64(511)).astype(np.int32)
    return scale, np.where(off >= 256, off - 512, off).astype(np.float32)


def golden(
    x,
    weight,
    scale,
    group_size,
    offset=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    transpose_x=False,
    transpose_weight=False,
    fused_op_type="",
    dtype=-1,
):
    x, weight, scale = np.asarray(x), np.asarray(weight), np.asarray(scale)
    if x.dtype != np.float16 or scale.dtype != np.float32:
        raise ValueError("x FP16 and antiquant_scale FP32 required")
    if x.ndim < 2 or weight.ndim < 2 or any(d <= 0 for d in x.shape + weight.shape):
        raise ValueError("nonempty matrix inputs required")
    a = x.swapaxes(-1, -2) if transpose_x else x
    q = weight.swapaxes(-1, -2) if transpose_weight else weight
    m, k = a.shape[-2:]
    if q.shape[-2] != k or not 1 <= m <= 128:
        raise ValueError("matrix dimension mismatch or M outside [1,128]")
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, (int, np.integer))
        or not 0 < group_size < k
    ):
        raise ValueError("group_size requires integer 0<G<K")
    n, p = q.shape[-1], (k + group_size - 1) // group_size
    expected = (n, p) if transpose_weight else (p, n)
    if scale.shape != expected:
        raise ValueError("antiquant_scale has incorrect shape or independent batch")
    s = scale.T if transpose_weight else scale
    w = q.astype(np.float32)
    groups = np.arange(k) // group_size
    if offset is not None:
        offset = np.asarray(offset)
        if offset.dtype != np.float32 or offset.shape != expected:
            raise ValueError("antiquant_offset shape/dtype mismatch")
        o = offset.T if transpose_weight else offset
        w = np.add(w, o[groups], dtype=np.float32)
    w16 = np.multiply(w, s[groups], dtype=np.float32).astype(np.float16)
    # FP64 reference accumulation independent of device MMAD accumulation order.
    c = np.matmul(a.astype(np.float64), w16.astype(np.float64)).astype(np.float32)
    if bias is not None:
        bias = np.asarray(bias)
        if bias.dtype != np.float16 or bias.shape not in ((n,), (1, n)):
            raise ValueError("bias must be shared FP16 [N] or [1,N]")
        c = np.add(c, bias, dtype=np.float32)
    if fused_op_type not in ("", "relu"):
        raise ValueError("invalid fused_op_type")
    if fused_op_type == "relu":
        c = np.maximum(c, np.float32(0))
    if dtype not in (-1, 1, 2) or (dtype == 2 and quant_scale is None):
        raise ValueError("invalid dtype / missing quant_scale")
    if quant_scale is None:
        if quant_offset is not None:
            raise ValueError("quant_offset is reserved and must be absent")
        return c.astype(np.float16)
    quant_scale = np.asarray(quant_scale)
    if (
        dtype == 1
        or quant_scale.dtype != np.uint64
        or quant_scale.shape not in ((1,), (1, n))
    ):
        raise ValueError("invalid quant_scale shape/dtype/output combination")
    qs, qo = unpack_quant_scale(quant_scale)
    c = np.add(np.multiply(c, qs, dtype=np.float32), qo, dtype=np.float32)
    if quant_offset is not None:
        raise ValueError(
            "quant_offset is reserved; UINT64 quant_scale already encodes offset"
        )
    return np.clip(np.rint(c), -128, 127).astype(np.int8)


def compare(actual, expected, rtol=1e-3, atol=1e-8, max_bad_fraction=1e-3):
    a, e = np.asarray(actual), np.asarray(expected)
    if a.shape != e.shape or a.dtype != e.dtype:
        return {"pass": False, "reason": "shape/dtype mismatch"}
    if a.dtype == np.int8:
        bad = a != e
    else:
        bad = ~np.isclose(
            a.astype(np.float64),
            e.astype(np.float64),
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    fraction = float(np.mean(bad))
    return {
        "pass": fraction <= (0 if a.dtype == np.int8 else max_bad_fraction),
        "bad_fraction": fraction,
        "max_abs_error": float(
            np.max(np.abs(a.astype(np.float64) - e.astype(np.float64)))
        ),
    }
