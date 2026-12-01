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

"""AntiMxQuant TTK TestSpec.

Based on the OA `anti_mx_quant.py` golden and extended for the current
AntiMxQuant contract:

    y = cast(x_q * scale)

- E8M0 mxscale (OCP MX): block=32, scale = 2^(byte - 127), 0xFF -> NaN;
- E4M3FN mxscale (NVFP4): block=16, scale = E4M3FN value, only with E2M1 x;
- x: FLOAT4_E2M1 / FLOAT4_E1M2 / FLOAT8_E4M3FN / FLOAT8_E5M2;
- y: FLOAT16 / BFLOAT16 / FLOAT32 (dst_type 0/1/27).

The NaN-to-zero and saturation rules below follow the OA golden's observation
of the NPU cast behavior; they are applied only on the paths where the NPU
drops NaN to +0 and saturates the converted result.
"""

import numpy as np
from ml_dtypes import bfloat16

__spec__ = {
    "anti_mx_quant": "AntiMxQuantKernelSpec",
    "AntiMxQuant": "AntiMxQuantKernelSpec",
    "aclnnAntiMxQuant": "AntiMxQuantAclnnSpec",
    "aclnnAntiMxQuantV2": "AntiMxQuantAclnnV2Spec",
}

# Compatibility with the legacy golden entry.
__golden__ = {
    "kernel": {"anti_mx_quant": "anti_mx_quant_golden"},
    "aclnn": {
        "aclnnAntiMxQuant": "aclnn_anti_mx_quant_golden",
        "aclnnAntiMxQuantV2": "aclnn_anti_mx_quant_v2_golden",
    },
}

_FP4_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_FP4_E1M2 = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32)
_BF16_MAX = 3.3895313892515355e38
_FP16_MAX = 65504.0
_FLOAT4_NAMES = ("float4_e2m1", "float4_e1m2")
_FP8_NAMES = ("float8_e4m3fn", "float8_e5m2")
_DST_TYPE_TO_NAME = {0: "float32", 1: "float16", 27: "bfloat16"}

_DTYPE_ALIASES = {
    "fp4_e2m1": "float4_e2m1",
    "f4_e2m1": "float4_e2m1",
    "float4_e2m1fn": "float4_e2m1",
    "fp4_e1m2": "float4_e1m2",
    "f4_e1m2": "float4_e1m2",
    "float4_e1m2fn": "float4_e1m2",
    "fp8_e4m3fn": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
    "f8_e4m3fn": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
    "f8_e5m2": "float8_e5m2",
    "fp8_e8m0": "float8_e8m0",
    "f8_e8m0": "float8_e8m0",
    "bf16": "bfloat16",
    "fp16": "float16",
    "fp32": "float32",
}


def _canonical_dtype(name):
    if name is None:
        return ""
    text = str(name).lower()
    return _DTYPE_ALIASES.get(text, text)


def _dtype_hint(meta, index):
    values = meta.get("input_dtypes")
    if values is None:
        values = meta.get("tensor_dtypes")
    if values is None:
        return ""
    if isinstance(values, (tuple, list)):
        return values[index] if index < len(values) else ""
    return values


def _as_numpy(value):
    if hasattr(value, "detach"):
        import torch

        tensor = value.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            return tensor.view(torch.int16).numpy().view(bfloat16)
        if str(tensor.dtype) in ("torch.float8_e4m3fn", "torch.float8_e5m2"):
            # torch does not implement .numpy() for FP8; view as raw bytes and
            # let the declared dtype drive decoding.
            return tensor.contiguous().view(torch.uint8).numpy()
        try:
            return tensor.numpy()
        except TypeError:
            return tensor.float().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _shape_of(value):
    if hasattr(value, "shape"):
        return tuple(int(v) for v in value.shape)
    return tuple(int(v) for v in np.asarray(value).shape)


def _logical_view_shape(value, meta):
    view_shapes = meta.get("tensor_view_shapes")
    if view_shapes:
        shape = view_shapes[0] if isinstance(view_shapes, (tuple, list)) else view_shapes
        if shape is not None:
            return tuple(int(v) for v in shape)
    return None


def transform_input(x):
    if isinstance(x, np.ndarray):
        if len(x.shape) > 2:
            last_dim = x.shape[-1]
            x = x.reshape(-1, last_dim)
    else:
        # 防止非numpy非tensor的输入导致程序崩溃
        raise TypeError(f"Unsupported input type: {type(x)}")
    return x


def _anti_mx_reshape_to_blocks(x: np.ndarray, axis: int, block_size: int = 32):
    # 输入shape预处理
    axis = len(x.shape) + axis if axis < 0 else axis
    x = np.expand_dims(x, axis=axis + 1)
    orig_shape = x.shape
    # 计算覆盖原始长度需要的最少分块数
    num_blocks = (orig_shape[axis] + block_size - 1) // block_size
    # 如果分块数是奇数，加1变为偶数（与 scale 成对 pad 布局闭环）
    if num_blocks % 2 != 0:
        num_blocks += 1
    # 计算需要pad的总长度
    total_pad_length = num_blocks * block_size - orig_shape[axis]

    pad = [[0, 0] for _ in range(len(orig_shape))]
    pad[axis][1] = total_pad_length
    if total_pad_length > 0:
        x = np.pad(x, pad, "constant")
    padded_shape = x.shape

    reshape = list(padded_shape)
    reshape[axis] = num_blocks
    reshape[axis + 1] = block_size
    x = x.reshape(reshape)

    return x, orig_shape, padded_shape


def _mx_undo_reshape_to_blocks(x: np.ndarray, axis: int, orig_shape: tuple, padded_shape: tuple):
    # Undo tile reshaping
    x = x.reshape(padded_shape)
    # Undo padding
    if tuple(padded_shape) != tuple(orig_shape):
        slices = [slice(0, size) for size in orig_shape]
        x = x[tuple(slices)]
    # Remove extra dimension
    x = np.squeeze(x, axis=-1)
    return x


def get_dtype_range(dt):
    if "bfloat16" in str(dt):
        return -_BF16_MAX, _BF16_MAX
    if "uint4" in str(dt):
        return 0, 15
    if "int4" in str(dt):
        return -8, 7
    if "bool" in str(dt):
        return 0, 1
    if "float4_e2m1" in str(dt):
        return -float.fromhex("0x1.8p2"), float.fromhex("0x1.8p2")
    if "float4_e1m2" in str(dt):
        return -float.fromhex("0x1.Cp0"), float.fromhex("0x1.Cp0")
    if "float8_e8m0" in str(dt):
        return float.fromhex("0x1.p-127"), float.fromhex("0x1.p127")
    if "float8_e5m2" in str(dt):
        return -float.fromhex("0x1.Cp15"), float.fromhex("0x1.Cp15")
    if "float8_e4m3fn" in str(dt):
        return -float.fromhex("0x1.Cp8"), float.fromhex("0x1.Cp8")
    if "hifloat8" in str(dt):
        return -float.fromhex("0x1.p15"), float.fromhex("0x1.p15")
    if "complex32" in str(dt):
        dt = "float16"
    numpy_dtype = np.dtype(dt)
    if numpy_dtype.kind in "iu":
        numpy_info = np.iinfo(numpy_dtype)
    else:
        numpy_info = np.finfo(numpy_dtype)
    return numpy_info.min, numpy_info.max


def _decode_x_values(value, declared_dtype, logical_shape):
    """Decode quantized x to float32 values (one value per logical element)."""
    arr = _as_numpy(value)
    actual = _canonical_dtype(getattr(arr.dtype, "name", arr.dtype))
    declared = _canonical_dtype(declared_dtype)
    name = declared if declared in _FLOAT4_NAMES + _FP8_NAMES else actual
    expected = int(np.prod(logical_shape, dtype=np.int64)) if logical_shape else arr.size

    if np.issubdtype(arr.dtype, np.floating) and actual not in _FLOAT4_NAMES + _FP8_NAMES:
        # Promote/ACLNN may hand over already-decoded numeric values.
        return arr.astype(np.float32).reshape(-1)[:expected]

    if "float4" in name:
        table = _FP4_E1M2 if "e1m2" in name else _FP4_E2M1
        if actual in _FLOAT4_NAMES:
            # en_dtypes stores one logical element per byte; astype is the
            # proven OA decoding path.
            return arr.astype(np.float32).reshape(-1)[:expected]
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if raw.size != expected and raw.size * 2 == expected:
            # ACLNN/Torch packed two FP4 values per byte.
            low = raw & 0x0F
            high = (raw >> 4) & 0x0F
            raw = np.stack((low, high), axis=-1).reshape(-1)
        if raw.size < expected:
            raise ValueError(f"x has {raw.size} 4-bit values, expected {expected}")
        codes = raw[:expected] & 0x0F
        values = table[codes & 0x07]
        return np.where((codes & 0x08) != 0, -values, values).astype(np.float32)

    if "float8" in name:
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if raw.size < expected:
            raise ValueError(f"x has {raw.size} FP8 bytes, expected {expected}")
        raw = raw[:expected]
        if "e4m3" in name:
            from ml_dtypes import float8_e4m3fn

            return raw.view(float8_e4m3fn).astype(np.float32)
        from ml_dtypes import float8_e5m2

        return raw.view(float8_e5m2).astype(np.float32)

    if np.issubdtype(arr.dtype, np.floating):
        # Promote 模式：输入已升档为解码后的数值。
        return arr.astype(np.float32).reshape(-1)[:expected]

    raise TypeError(f"Dtype of input tensor to be anti-quantized is not supported: {actual}")


def _decode_scale_values(value, declared_dtype, rows, blocks):
    arr = _as_numpy(value)
    actual = _canonical_dtype(getattr(arr.dtype, "name", arr.dtype))
    declared = _canonical_dtype(declared_dtype)
    name = declared if declared in ("float8_e8m0", "float8_e4m3fn") else actual
    if blocks == 0:
        return np.empty((rows, 0), dtype=np.float32)

    if np.issubdtype(arr.dtype, np.floating):
        # Promote/ACLNN may hand over already-decoded numeric scale values.
        values = arr.astype(np.float32).reshape(rows, -1)
        return values[:, :blocks]
    if "float8" in name or actual in ("uint8", "int8", "void"):
        raw = np.ascontiguousarray(arr).view(np.uint8)
    else:
        raise TypeError(f"Not support {arr.dtype} mxscale yet!")

    row_width = raw.size // rows if rows else 0
    raw = raw.reshape(rows, row_width)
    if row_width < blocks:
        raise ValueError(f"mxscale row has {row_width} scales, expected at least {blocks}")
    raw = np.ascontiguousarray(raw[:, :blocks])

    if "e8m0" in name:
        codes = raw.astype(np.int64)
        values = np.exp2(codes.astype(np.float64) - 127.0)
        values[codes == 0xFF] = np.nan
        return values.astype(np.float32)
    if "e4m3" in name:
        from ml_dtypes import float8_e4m3fn

        values = raw.view(float8_e4m3fn).astype(np.float32)
        # The NPU cast of E4M3FN negative zero produces +0, so the product
        # sign follows x only.
        values[values == 0] = 0.0
        return values
    raise RuntimeError(f"Not support {arr.dtype} mxscale yet!")


def anti_mx_quant(input_x, mxscale, axis=-1, anti_result_dtype="bfloat16", *, logical_shape=None, blocksize=0,
                  **kwargs):
    """
    dequantize the mx-quantized FLOAT4/FLOAT8 input into FLOAT16/BFLOAT16/FLOAT32 format
    :parameter input_x: FLOAT4_E1M2/FLOAT4_E2M1/FLOAT8_E5M2/FLOAT8_E4M3
    :parameter mxscale: FLOAT8_E8M0 (block32) or FLOAT8_E4M3FN (block16, NVFP4)
    :parameter axis: only the tail axis is supported
    :parameter anti_result_dtype: FLOAT16/BFLOAT16/FLOAT32
    :return: anti-quantized result
    """
    if logical_shape is None:
        logical_shape = _shape_of(input_x)
    x_shape = tuple(int(v) for v in logical_shape)
    rank = len(x_shape)
    if rank < 1:
        raise ValueError("AntiMxQuant requires rank >= 1")
    if axis != -1 and axis != rank - 1:
        raise RuntimeError(f"Not support {axis} yet!")

    rows = int(np.prod(x_shape[:-1], dtype=np.int64)) if rank > 1 else 1
    k = x_shape[-1]
    if rows == 0 or k == 0:
        out_dtype = bfloat16 if anti_result_dtype == "bfloat16" else np.dtype(anti_result_dtype)
        return np.empty(x_shape, dtype=out_dtype)

    x_raw = _as_numpy(input_x)
    scale_raw = _as_numpy(mxscale)
    x_declared = _canonical_dtype(_dtype_hint(kwargs, 0))
    scale_declared = _canonical_dtype(_dtype_hint(kwargs, 1))
    x_is_promote = np.asarray(x_raw).size == 0 or np.asarray(x_raw).dtype == np.float32
    scale_is_promote = np.asarray(scale_raw).size == 0 or np.asarray(scale_raw).dtype == np.float32
    if not scale_declared:
        scale_declared = _canonical_dtype(getattr(np.asarray(mxscale).dtype, "name", ""))
    if not x_declared:
        x_declared = _canonical_dtype(getattr(np.asarray(input_x).dtype, "name", ""))
    scale_name = scale_declared if scale_declared in ("float8_e8m0", "float8_e4m3fn") else _canonical_dtype(
        getattr(np.asarray(mxscale).dtype, "name", "")
    )

    x_name = "promote" if x_is_promote else (x_declared or _canonical_dtype(getattr(np.asarray(input_x).dtype, "name", "")))
    if not x_is_promote and x_name not in _FLOAT4_NAMES + _FP8_NAMES:
        # Promote 模式允许 float16/float32 载体，但仍保留原 dtype 声明。
        if "float4" not in x_name and "float8" not in x_name:
            raise RuntimeError(f"Dtype of input tensor to be anti-quantized is not supported: {x_name}")
    if not scale_is_promote and scale_name not in ("float8_e8m0", "float8_e4m3fn"):
        raise RuntimeError(f"Not support {scale_name} yet!")
    if anti_result_dtype not in ("float16", "bfloat16", "float32"):
        raise RuntimeError(f"Not support {anti_result_dtype} yet!")

    blocksize = int(blocksize)
    if scale_is_promote and blocksize == 0:
        # ACLNN Promote hands over decoded float32 scale values. E8M0 scales
        # are powers of two; E4M3FN scales are not.
        probe = np.asarray(scale_raw, dtype=np.float32).reshape(rows, -1)
        vals = probe[np.isfinite(probe) & (probe > 0)]
        powers_of_two = bool(vals.size) and bool(np.allclose(np.log2(vals), np.round(np.log2(vals)), atol=1e-6))
        blocksize = 32 if (vals.size == 0 or powers_of_two) else 16
    if blocksize == 0:
        blocksize = 16 if scale_name == "float8_e4m3fn" else 32
    blocks = (k + blocksize - 1) // blocksize if k > 0 else 0

    if x_is_promote:
        x_values = np.asarray(x_raw, dtype=np.float32).reshape(rows, k)
    else:
        x_values = _decode_x_values(input_x, x_declared, x_shape).reshape(rows, k)
    if scale_is_promote:
        scale_values = np.asarray(scale_raw, dtype=np.float32).reshape(rows, -1)[:, :blocks]
    else:
        scale_values = _decode_scale_values(mxscale, scale_name, rows, blocks)

    x = x_values.reshape(rows, k)
    x, orig_shape, padded_shape = _anti_mx_reshape_to_blocks(x, -1, block_size=blocksize)
    # _anti_mx_reshape_to_blocks 把 (rows, k) 变成 (rows, even_blocks, block)
    even_blocks = x.shape[-2]
    if scale_values.shape[1] < even_blocks:
        pad = np.zeros((rows, even_blocks - scale_values.shape[1]), dtype=np.float32)
        scale_values = np.concatenate([scale_values, pad], axis=1)
    scale_values = scale_values[:, :even_blocks]
    mxscale = np.tile(scale_values[:, :, None], (1, 1, blocksize))

    anti_result = x.astype("float32") * mxscale.astype("float32")

    anti_result = anti_result.reshape(rows, even_blocks * blocksize)
    anti_result = anti_result[:, :k].reshape(x_shape)

    is_fp8 = "float8" in x_name
    is_fp4 = "float4" in x_name
    npu_nan_to_zero = (is_fp8 and anti_result_dtype != "float32") or (
        is_fp4 and anti_result_dtype == "float16"
    )
    if npu_nan_to_zero:
        # NPU will cast NaN (with or without sign) to positive ZERO (sign is dropped)
        anti_result = np.nan_to_num(anti_result, nan=0.0, copy=False)

    if anti_result_dtype == "bfloat16":
        anti_result = anti_result.astype(bfloat16, copy=False)
    elif anti_result_dtype == "float16":
        anti_result = anti_result.astype("float16", copy=False)
    else:
        anti_result = anti_result.astype("float32", copy=False)

    # clip the result on the paths where the NPU saturates the conversion
    if npu_nan_to_zero:
        low, high = get_dtype_range(anti_result.dtype)
        np.clip(anti_result, a_min=low, a_max=high, out=anti_result)

    # FP8 -> FP16/BF16 on the NPU flushes underflowed zero to +0. FP4 keeps
    # the sign of zero, so only the FP8 paths are normalized here.
    if is_fp8 and anti_result_dtype != "float32":
        if anti_result.dtype.name == "bfloat16":
            anti_result = np.asarray(anti_result, dtype=np.float32)
            anti_result[anti_result == 0] = 0.0
            anti_result = anti_result.astype(bfloat16)
        else:
            anti_result = anti_result.astype(np.float32)
            anti_result[anti_result == 0] = 0.0
            anti_result = anti_result.astype("float16")

    return anti_result


def _resolve_dst_type_name(dst_type):
    dst_type = int(dst_type)
    if dst_type not in _DST_TYPE_TO_NAME:
        raise ValueError(f"Not support dst_type {dst_type} yet!")
    return _DST_TYPE_TO_NAME[dst_type]


def anti_mx_quant_golden(x, mxscale, *, axis=-1, dst_type=27, blocksize=32, **kwargs):
    return [
        anti_mx_quant(
            x,
            mxscale,
            axis=axis,
            anti_result_dtype=_resolve_dst_type_name(dst_type),
            blocksize=blocksize,
            **kwargs,
        )
    ]


def aclnn_anti_mx_quant_v2_golden(x, mxscale, axis=-1, dstType=27, blocksize=0, yOut=None, **kwargs):
    logical_shape = _logical_view_shape(x, kwargs)
    return [
        anti_mx_quant(
            x,
            mxscale,
            axis=axis,
            anti_result_dtype=_resolve_dst_type_name(dstType),
            logical_shape=logical_shape,
            blocksize=blocksize,
            **kwargs,
        )
    ]


def aclnn_anti_mx_quant_golden(x, mxscale, axis=-1, dstType=27, yOut=None, **kwargs):
    logical_shape = _logical_view_shape(x, kwargs)
    return [
        anti_mx_quant(
            x,
            mxscale,
            axis=axis,
            anti_result_dtype=_resolve_dst_type_name(dstType),
            logical_shape=logical_shape,
            **kwargs,
        )
    ]


class AntiMxQuantKernelSpec:
    """kernel / GEIR path (numpy inputs), names follow anti_mx_quant_def.cpp."""

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }

    def golden(x, mxscale, *, axis=-1, dst_type=27, blocksize=0, **kwargs):
        return anti_mx_quant_golden(x, mxscale, axis=axis, dst_type=dst_type, blocksize=blocksize, **kwargs)


class AntiMxQuantAclnnSpec:
    """aclnnAntiMxQuant (torch/numpy inputs), order follows GetWorkspaceSize."""

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }

    def golden(x, mxscale, axis=-1, dstType=27, yOut=None, **kwargs):
        return aclnn_anti_mx_quant_golden(x, mxscale, axis, dstType, yOut, **kwargs)


class AntiMxQuantAclnnV2Spec:
    """aclnnAntiMxQuantV2: adds the required blockSize argument."""

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }

    def golden(x, mxscale, axis=-1, dstType=27, blocksize=0, yOut=None, **kwargs):
        return aclnn_anti_mx_quant_v2_golden(x, mxscale, axis, dstType, blocksize, yOut, **kwargs)
