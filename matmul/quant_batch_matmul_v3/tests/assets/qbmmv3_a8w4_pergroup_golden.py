#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# See LICENSE in the root of the software repository.
"""Independent NumPy reference and deterministic inputs for 1952 A8W4 per-group.

Only NumPy is required. INT4 values are logical signed integers here; file-level
packing is explicitly handled by pack_int4, never by numpy int8.tofile().
"""
import numpy as np


def encode_scale(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return (bits & np.uint32(0xFFFFE000)).astype(np.uint64)


def decode_scale(values):
    bits = np.asarray(values, dtype=np.uint64).astype(np.uint32)
    return (bits & np.uint32(0xFFFFE000)).view(np.float32)


def pack_int4(values):
    values = np.asarray(values)
    if np.any(values < -8) or np.any(values > 7) or np.any(values != np.trunc(values)):
        raise ValueError("INT4 values must be integers in [-8, 7]")
    nibble = values.astype(np.int8).reshape(-1).astype(np.uint8) & 15
    if nibble.size % 2:
        nibble = np.pad(nibble, (0, 1))
    return nibble[0::2] | (nibble[1::2] << 4)


def unpack_int4(data, shape):
    data = np.asarray(data, dtype=np.uint8).reshape(-1)
    count = int(np.prod(shape))
    if data.size != (count + 1) // 2:
        raise ValueError("packed INT4 byte count does not match shape")
    values = np.empty(data.size * 2, dtype=np.int8)
    values[0::2] = data & 15
    values[1::2] = data >> 4
    values[values >= 8] -= 16
    return values[:count].reshape(shape)


def nd_to_nz(values):
    """[..., R, C] -> [..., ceil(C/64), ceil(R/16), 16, 64]."""
    values = np.asarray(values)
    rows, cols = values.shape[-2:]
    r1, c1 = (rows + 15) // 16, (cols + 63) // 64
    padded = np.zeros(values.shape[:-2] + (r1 * 16, c1 * 64), dtype=values.dtype)
    padded[..., :rows, :cols] = values
    blocked = padded.reshape(values.shape[:-2] + (r1, 16, c1, 64))
    axes = list(range(values.ndim - 2)) + [values.ndim, values.ndim - 2,
                                         values.ndim - 1, values.ndim + 1]
    return np.ascontiguousarray(blocked.transpose(axes))


def nz_to_nd(values, logical_shape, c0=64):
    """Decode logical NZ elements; C0=64 for INT4, C0=32 for INT8."""
    if c0 not in (32, 64):
        raise ValueError("NZ C0 must be 32 or 64")
    values = np.asarray(values)
    logical_shape = tuple(logical_shape)
    rows, cols = logical_shape[-2:]
    expected = logical_shape[:-2] + ((cols + c0 - 1) // c0, (rows + 15) // 16, 16, c0)
    if values.shape != expected:
        raise ValueError(f"NZ shape {values.shape} != expected {expected}")
    prefix = len(logical_shape) - 2
    axes = list(range(prefix)) + [prefix + 1, prefix + 2, prefix, prefix + 3]
    nd = values.transpose(axes).reshape(logical_shape[:-2] +
                                       (expected[-3] * 16, expected[-4] * c0))
    return np.ascontiguousarray(nd[..., :rows, :cols])


def reference(x1, x2_nd, scale_u64, group_k, transpose_x2=False, bias=None, *, weight_dtype="int4"):
    """FP16 group results, FP32 reduction/post-bias, final FP16 output.

    Multiply uses FP32 (int32 converted first), then FP16 RNE; groups are widened
    to FP32 and added in ascending K order. FP16 bias is widened to FP32 and
    added once after all groups, before final FP16 RNE. This is
    the current kernel numerical contract, not a full-K floating matmul.
    """
    x1, x2_nd = np.asarray(x1), np.asarray(x2_nd)
    if group_k < 64 or group_k > 65472 or group_k % 64:
        raise ValueError("group_k must be a multiple of 64 in [64, 65472]")
    if x1.dtype != np.int8:
        raise ValueError("x1 must be INT8")
    if weight_dtype not in ("int4", "int8"):
        raise ValueError("weight_dtype must be int4 or int8")
    lo, hi = (-8, 7) if weight_dtype == "int4" else (-128, 127)
    if not np.issubdtype(x2_nd.dtype, np.integer) or np.any(x2_nd < lo) or np.any(x2_nd > hi):
        raise ValueError(f"x2 values exceed {weight_dtype.upper()} integer range")
    b = np.swapaxes(x2_nd, -1, -2) if transpose_x2 else x2_nd
    m, k = x1.shape[-2:]
    if b.shape[-2] != k or (weight_dtype == "int4" and b.shape[-1] % 2):
        raise ValueError("K must match and INT4 N must be even")
    n = b.shape[-1]
    groups = (k + group_k - 1) // group_k
    expected_scale = b.shape[:-2] + (groups, n)
    if scale_u64.dtype != np.uint64 or scale_u64.shape != expected_scale:
        raise ValueError(f"scale must be UINT64 {expected_scale}")
    batch = np.broadcast_shapes(x1.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(x1, batch + (m, k))
    b = np.broadcast_to(b, batch + (k, n))
    scale = np.broadcast_to(decode_scale(scale_u64), batch + (groups, n))
    bias_view = None
    if bias is not None:
        bias = np.asarray(bias)
        if bias.dtype != np.float16:
            raise ValueError("bias must be FP16")
        if bias.shape != (n,) and not (len(batch) == 1 and bias.shape == batch + (1, n)):
            raise ValueError("bias must be [N], or [B,1,N] for 3D output")
        bias_view = np.broadcast_to(bias, batch + (m, n))
    acc = np.zeros(batch + (m, n), dtype=np.float32)
    for g in range(groups):
        start, end = g * group_k, min((g + 1) * group_k, k)
        integers = np.matmul(a[..., start:end].astype(np.int32),
                             b[..., start:end, :].astype(np.int32))
        dequant = integers.astype(np.float32) * scale[..., g, None, :]
        partial = dequant.astype(np.float16)
        widened = partial.astype(np.float32)
        acc = widened if g == 0 else np.add(acc, widened, dtype=np.float32)
    if bias_view is not None:
        acc = np.add(acc, bias_view.astype(np.float32), dtype=np.float32)
    return acc.astype(np.float16)


def make_inputs(a_shape, b_shape, group_k, transpose_x2=False, bias_shape=None,
                seed=20261012, pattern="random"):
    rng = np.random.default_rng(seed)
    a = rng.integers(-16, 17, size=a_shape, dtype=np.int8)
    b = rng.integers(-8, 8, size=b_shape, dtype=np.int8)
    k = a_shape[-1]
    n = b_shape[-2] if transpose_x2 else b_shape[-1]
    groups = (k + group_k - 1) // group_k
    if pattern == "ones":
        a.fill(1)
        b.fill(1)
    elif pattern == "zero_bias":
        a.fill(0)
    elif pattern != "random":
        raise ValueError(f"unknown pattern: {pattern}")
    # Distinct positive scales per batch/group/channel expose wrong group and batch offsets.
    scale_shape = tuple(b_shape[:-2]) + (groups, n)
    raw = rng.uniform(0.0005, 0.02, size=scale_shape).astype(np.float32)
    if pattern != "random":
        raw = np.broadcast_to((np.arange(groups, dtype=np.float32) + 1)[:, None] / 64,
                              scale_shape).copy()
    scale = encode_scale(raw)
    bias = None if bias_shape is None else rng.uniform(-127, 128, size=bias_shape).astype(np.float16)
    if bias is not None and pattern == "zero_bias":
        bias.fill(64)
    return a, b, scale, bias


class A8W4PerGroupTestSpec:
    """Adapter matching this repository's TestSpec interface (TTK version dependent)."""
    @staticmethod
    def customize_inputs(x1, x2, scale, offset=None, bias=None, pertoken_scale=None,
                         *, group_size, transpose_x1=False, transpose_x2=False, **kwargs):
        if transpose_x1 or offset is not None or pertoken_scale is not None:
            raise ValueError("A8W4 per-group requires transA=false and no offset/pertoken")
        if group_size >> 16 != (1 << 16) | 1:
            raise ValueError("group_size must encode [1,1,G]")
        logical_shape = tuple(kwargs["input_ori_shapes"][1])
        a, b, s, bias_values = make_inputs(
            x1.shape, logical_shape, group_size & 0xFFFF, transpose_x2,
            None if bias is None else bias.shape)
        b_nz = nd_to_nz(b)
        if b_nz.shape != x2.shape:
            raise ValueError("TTK must pass logical INT4 NZ array; packed bytes require unpack_int4")
        return (a.astype(x1.dtype), b_nz.astype(x2.dtype), s, None,
                None if bias is None else bias_values, None)

    @staticmethod
    def golden(x1, x2, scale, offset=None, bias=None, pertoken_scale=None,
               *, dtype=1, transpose_x1=False, transpose_x2=False, group_size, **kwargs):
        if dtype != 1 or transpose_x1 or offset is not None or pertoken_scale is not None:
            raise ValueError("only FP16 A8W4 per-group is supported")
        if group_size >> 16 != (1 << 16) | 1:
            raise ValueError("group_size must encode [1,1,G]")
        b = nz_to_nd(x2, kwargs["input_ori_shapes"][1])
        return [reference(x1, b, scale, group_size & 0xFFFF, transpose_x2, bias)]


__spec__ = {"quant_batch_matmul_v3": "A8W4PerGroupTestSpec"}
