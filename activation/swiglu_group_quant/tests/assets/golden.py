# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

from ttk.utilities.dtypes import (
    numpy_to_torch_tensor,
    resolve_numpy_dtype,
    torch_to_numpy_tensor,
)


__golden__ = {
    "aclnn": {
        "aclnnSwigluGroupQuant": "aclnn_swiglu_group_quant_golden",
    },
    "kernel": {
        "swiglu_group_quant": "swiglu_group_quant_golden",
    },
    "e2e": {
        "torch.ops.cann_ops_nn.swiglu_group_quant": "torch_swiglu_group_quant_golden",
        "torch.ops.cann_ops_nn.swiglu_group_quant.default": "torch_swiglu_group_quant_golden",
    },
}

__input__ = {
    "aclnn": {
        "aclnnSwigluGroupQuant": "aclnn_swiglu_group_quant_input",
    },
    "kernel": {
        "swiglu_group_quant": "swiglu_group_quant_input",
    },
}


DT_FLOAT8_E5M2 = 35
DT_FLOAT8_E4M3FN = 36
DT_FLOAT4_E2M1 = 40
DT_FLOAT4_E1M2 = 41
DEFAULT_CLAMP_LIMIT = -1.0

FP8_MAX_VALUE = {
    DT_FLOAT8_E5M2: np.float32(57344.0),
    DT_FLOAT8_E4M3FN: np.float32(448.0),
}
INV_FP8_MAX_VALUE = {
    DT_FLOAT8_E5M2: np.array(0x37924925, dtype=np.uint32).view(np.float32),
    DT_FLOAT8_E4M3FN: np.array(0x3B124925, dtype=np.uint32).view(np.float32),
}
EPS = np.float32(1e-4)
EPS_NON_GROUP = np.float32(1e-8)
PER_BLOCK_FP16 = 128
PER_MX_FP16 = 32
MX_SCALE_ALIGN = 2
E1M2_STEP = 0.25
E1M2_MAX_CODE = 7


def _to_numpy(tensor):
    if tensor is None:
        return None
    if isinstance(tensor, np.ndarray):
        return tensor
    if hasattr(tensor, "detach"):
        return torch_to_numpy_tensor(tensor.detach().cpu())
    if hasattr(tensor, "cpu"):
        return tensor.cpu().numpy()
    return np.asarray(tensor)


def _write_tensor(tensor, value):
    if tensor is None:
        return
    if isinstance(tensor, np.ndarray):
        tensor[...] = value.astype(tensor.dtype, copy=False)
        return
    import torch

    src = torch.as_tensor(value, device=tensor.device)
    if src.dtype != tensor.dtype:
        src = src.to(tensor.dtype)
    tensor.copy_(src.reshape(tensor.shape))


def _dtype_to_int(dst_type):
    if isinstance(dst_type, int):
        return dst_type
    text = str(dst_type)
    if text.endswith("float8_e5m2"):
        return DT_FLOAT8_E5M2
    if text.endswith("float8_e4m3fn"):
        return DT_FLOAT8_E4M3FN
    if "float4_e2m1" in text:
        return DT_FLOAT4_E2M1
    if "float4_e1m2" in text:
        return DT_FLOAT4_E1M2
    raise ValueError(f"Unsupported dst_type: {dst_type}")


def _fp8_dtype(dst_type):
    if dst_type == DT_FLOAT8_E5M2:
        return resolve_numpy_dtype("float8_e5m2")
    if dst_type == DT_FLOAT8_E4M3FN:
        return resolve_numpy_dtype("float8_e4m3fn")
    raise ValueError(f"Unsupported fp8 dst_type: {dst_type}")


def _fp8_info(dst_type):
    return _fp8_dtype(dst_type), FP8_MAX_VALUE[dst_type], INV_FP8_MAX_VALUE[dst_type]


def _fp4_dtype(dst_type):
    if dst_type == DT_FLOAT4_E2M1:
        return resolve_numpy_dtype("float4_e2m1")
    if dst_type == DT_FLOAT4_E1M2:
        return resolve_numpy_dtype("float4_e1m2")
    raise ValueError(f"Unsupported fp4 dst_type: {dst_type}")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _ceil_div(x, y):
    return (x + y - 1) // y


def _use_clamp(clamp_limit):
    return clamp_limit is not None and float(clamp_limit) != DEFAULT_CLAMP_LIMIT


def _compute_swiglu(x, weight=None, clamp_limit=None, alpha=1.0, bias=0.0, variant=False):
    x = _to_numpy(x).astype(np.float32)
    orig_shape = x.shape
    hidden = (orig_shape[-1] // 2) if len(orig_shape) else 0
    if hidden <= 0 or x.size == 0:
        empty = np.empty((*orig_shape[:-1], hidden), dtype=np.float32)
        return empty, empty
    x = x.reshape(-1, orig_shape[-1])
    x0 = x[:, :hidden]
    x1 = x[:, hidden:]

    if _use_clamp(clamp_limit):
        limit = float(clamp_limit)
        x0 = np.minimum(x0, limit)
        x1 = np.minimum(limit, np.maximum(x1, -limit))

    if variant:
        y_origin = x0 * _sigmoid(np.float32(alpha) * x0) * (x1 + np.float32(bias))
    else:
        y_origin = _silu(x0) * x1
    y_weighted = y_origin
    weight = _to_numpy(weight)
    if weight is not None:
        y_weighted = y_origin * weight.reshape(-1, 1).astype(np.float32)
    y_origin = y_origin.reshape(*orig_shape[:-1], hidden)
    y_weighted = y_weighted.reshape(*orig_shape[:-1], hidden)
    return y_origin, y_weighted


def _token_num(x):
    x_np = _to_numpy(x)
    return int(np.prod(x_np.shape[:-1]))


def _real_token_num(x, group_index):
    token_num = _token_num(x)
    group_index_np = _to_numpy(group_index)
    if group_index_np is None:
        return token_num
    real_bs = int(group_index_np.reshape(-1).astype(np.int64).sum())
    return min(max(real_bs, 0), token_num)


def _merge_output_buffer(value, output_tensor, token_num, real_bs):
    if value is None:
        return None
    if value.size == 0:
        return value.copy()
    if output_tensor is not None:
        merged = _to_numpy(output_tensor).copy()
        merged.reshape(token_num, -1)[:real_bs] = value.reshape(token_num, -1)[:real_bs]
        return merged
    if real_bs < token_num:
        value = value.copy()
        value.reshape(token_num, -1)[real_bs:] = 0
    return value


def _i32_shl23_as_f32(value):
    value_i64 = np.asarray(value, dtype=np.int64)
    return ((value_i64 << 23) & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


def _round_pow2(scale):
    scale = np.asarray(scale, dtype=np.float32)
    scale_bits = scale.view(np.uint32)
    exp = ((scale_bits >> 23) & 0xFF).astype(np.int32)
    mantissa = scale_bits & ((1 << 23) - 1)
    exp_scale = exp - 127 + (mantissa != 0)
    y_scale_e8m0 = (exp_scale + 127).astype(np.uint8)
    pos_scale = _i32_shl23_as_f32(exp_scale + 127)
    inv_scale = _i32_shl23_as_f32(127 - exp_scale)
    return y_scale_e8m0, inv_scale.astype(np.float32), pos_scale.astype(np.float32)


def _amax_block_fp8(y_block):
    finite = np.isfinite(y_block)
    abs_finite = np.where(finite, np.abs(y_block), np.float32(0.0))
    return np.maximum(abs_finite.max(axis=-1).astype(np.float32), EPS)


def _amax_mx_fp8(y_block):
    return np.maximum(
        np.max(np.abs(y_block.astype(np.float32)), axis=-1).astype(np.float32), EPS
    )


def _quantize_fp8(y_origin, dst_type, quant_mode, round_scale):
    if quant_mode == 1 and not round_scale:
        raise ValueError("quant_mode 1 only supports round_scale=True")

    fp8_type, fp8_max, inv_fp8_max = _fp8_info(dst_type)
    block_size = PER_BLOCK_FP16 if quant_mode == 0 else PER_MX_FP16
    y_shape = y_origin.shape
    hidden = y_shape[-1]
    if hidden == 0 or y_origin.size == 0:
        blocks = _ceil_div(hidden, block_size)
        if quant_mode == 0:
            scale = np.empty((*y_shape[:-1], blocks), dtype=np.float32)
        else:
            scale = np.empty((*y_shape[:-1], _ceil_div(blocks, MX_SCALE_ALIGN), MX_SCALE_ALIGN),
                             dtype=resolve_numpy_dtype("float8_e8m0"))
        return np.empty(y_shape, dtype=fp8_type), scale
    y_2d = y_origin.reshape(-1, hidden).astype(np.float32)
    num_tokens = y_2d.shape[0]
    num_blocks = _ceil_div(hidden, block_size)
    pad_hidden = num_blocks * block_size
    y_pad = np.pad(y_2d, ((0, 0), (0, pad_hidden - hidden)), mode="constant")
    y_block = y_pad.reshape(num_tokens, num_blocks, block_size)

    amax = _amax_block_fp8(y_block) if quant_mode == 0 else _amax_mx_fp8(y_block)
    if round_scale:
        y_scale_e8m0, inv_scale, pos_scale = _round_pow2(amax * inv_fp8_max)
        y_scale = y_scale_e8m0 if quant_mode == 1 else pos_scale
    else:
        y_scale = (amax * inv_fp8_max).astype(np.float32)
        inv_scale = (fp8_max / amax).astype(np.float32)

    y_scaled = y_block * inv_scale.reshape(num_tokens, num_blocks, 1)
    if quant_mode == 0:
        y_scaled = np.where(np.isfinite(y_scaled), y_scaled, y_block)
    y_fp8 = y_scaled.reshape(num_tokens, pad_hidden)[:, :hidden].astype(fp8_type)

    if quant_mode == 0:
        scale = y_scale.astype(np.float32).reshape(*y_shape[:-1], num_blocks)
    else:
        if num_blocks % 2 != 0:
            y_scale = np.pad(y_scale, ((0, 0), (0, 1)), mode="constant")
        scale = y_scale.view(resolve_numpy_dtype("float8_e8m0")).reshape(
            *y_shape[:-1], _ceil_div(num_blocks, MX_SCALE_ALIGN), 2
        )
    return y_fp8.reshape(y_shape), scale


def _hif8_dtype():
    return resolve_numpy_dtype("hifloat8")


def _quantize_hifp8_static(y_origin, scale, group_index):
    """quant_mode=2: y = hif8_cast(y_weighted * invScale); y_scale is empty."""
    hif8 = _hif8_dtype()
    y_shape = y_origin.shape
    hidden = y_shape[-1]
    if hidden == 0 or y_origin.size == 0:
        scale_np = _to_numpy(scale)
        return (np.empty(y_shape, dtype=hif8),
                np.ones_like(np.asarray(scale_np, dtype=np.float32).reshape(-1)) if scale_np is not None else np.empty((0,), dtype=np.float32))
    scale_np = _to_numpy(scale)
    if scale_np is None:
        raise ValueError("quant_mode=2 requires the scale (invScale) input")
    scale_np = np.asarray(scale_np, dtype=np.float32).reshape(-1)
    if scale_np.size == 0:
        raise ValueError("quant_mode=2 scale input is empty")
    y_2d = y_origin.reshape(-1, hidden).astype(np.float32)
    tokens = y_2d.shape[0]
    inv = np.zeros((tokens,), dtype=np.float32)
    group_index_np = _to_numpy(group_index)
    if group_index_np is None:
        inv[:] = scale_np[0]
    else:
        counts = np.asarray(group_index_np, dtype=np.int64).reshape(-1)
        start = 0
        for index, count in enumerate(counts):
            end = min(start + int(max(int(count), 0)), tokens)
            inv[start:end] = scale_np[min(index, scale_np.size - 1)]
            start = end
    y_quant = (y_2d * inv.reshape(-1, 1)).astype(hif8).reshape(y_shape)
    return y_quant, np.ones_like(scale_np, dtype=np.float32)


def _quantize_hifp8_dynamic(y_origin, dst_type_max, group_index):
    """quant_mode=3: s = max(amax, eps) / dstTypeMax; y = hif8_cast(y / s)."""
    hif8 = _hif8_dtype()
    y_shape = y_origin.shape
    hidden = y_shape[-1]
    try:
        max_value = float(dst_type_max)
    except (TypeError, ValueError):
        max_value = 15.0
    if not np.isfinite(max_value) or max_value <= 0:
        max_value = 15.0
    if hidden == 0 or y_origin.size == 0:
        return np.empty(y_shape, dtype=hif8), np.asarray([EPS_NON_GROUP / max_value], dtype=np.float32)
    y_2d = y_origin.reshape(-1, hidden).astype(np.float32)
    tokens = y_2d.shape[0]
    group_index_np = _to_numpy(group_index)
    if group_index_np is None:
        amax = max(float(np.max(np.abs(y_2d))), float(EPS_NON_GROUP))
        scale = np.float32(amax / max_value)
        y_quant = (y_2d / scale).astype(hif8).reshape(y_shape)
        return y_quant, np.asarray([scale], dtype=np.float32)

    counts = np.asarray(group_index_np, dtype=np.int64).reshape(-1)
    scales = np.zeros((counts.size,), dtype=np.float32)
    scaled = np.zeros_like(y_2d)
    start = 0
    for index, count in enumerate(counts):
        end = min(start + int(max(int(count), 0)), tokens)
        if end > start:
            amax = max(float(np.max(np.abs(y_2d[start:end]))), float(EPS_NON_GROUP))
            scale = np.float32(amax / max_value)
            scales[index] = scale
            scaled[start:end] = y_2d[start:end] / scale
        else:
            scales[index] = np.float32(1.0)
        start = end
    return scaled.astype(hif8).reshape(y_shape), scales


def _quantize_fp8_cubals(y_origin, dst_type, round_scale):
    """quant_mode=5: MX FP8 with CuBALS exponent rounding and no amax lower bound."""
    if not round_scale:
        raise ValueError("quant_mode 5 only supports round_scale=True")
    fp8_type, fp8_max, _ = _fp8_info(dst_type)
    y_shape = y_origin.shape
    hidden = y_shape[-1]
    if hidden == 0 or y_origin.size == 0:
        scale_shape = (*y_shape[:-1], 0, MX_SCALE_ALIGN)
        return np.empty(y_shape, dtype=fp8_type), np.empty(
            scale_shape, dtype=resolve_numpy_dtype("float8_e8m0"))
    block_size = PER_MX_FP16
    num_blocks = _ceil_div(hidden, block_size)
    pad_hidden = num_blocks * block_size
    y_2d = y_origin.reshape(-1, hidden).astype(np.float32)
    num_tokens = y_2d.shape[0]
    y_pad = np.pad(y_2d, ((0, 0), (0, pad_hidden - hidden)), mode="constant")
    y_block = y_pad.reshape(num_tokens, num_blocks, block_size)

    amax = np.max(np.abs(y_block), axis=-1).astype(np.float32)
    s_raw = (amax / np.float32(fp8_max)).astype(np.float32)
    bits = np.ascontiguousarray(s_raw).view(np.uint32)
    exp_bits = ((bits >> 23) & 0xFF).astype(np.int32)
    mantissa = (bits & ((1 << 23) - 1)).astype(np.float32) / float(1 << 23)
    normal = exp_bits > 0
    exponent = exp_bits - 127
    increment = np.where(normal, (exponent < 254) & (mantissa > 0.0), mantissa > 0.5)
    exponent_star = np.where(amax > 0, exponent + increment.astype(np.int32), -127)
    code = np.where(amax > 0, np.clip(exponent_star + 127, 0, 255), 0).astype(np.uint8)
    scale_value = np.where(amax > 0, np.exp2(exponent_star.astype(np.float32)), np.float32(0.0))
    inv_scale = np.where(scale_value > 0, np.float32(1.0) / scale_value, np.float32(0.0))
    y_scaled = y_block * inv_scale.reshape(num_tokens, num_blocks, 1)
    y_fp8 = y_scaled.reshape(num_tokens, pad_hidden)[:, :hidden].astype(fp8_type)
    if num_blocks % 2 != 0:
        code = np.pad(code, ((0, 0), (0, 1)), mode="constant")
    scale = code.view(resolve_numpy_dtype("float8_e8m0")).reshape(
        *y_shape[:-1], _ceil_div(num_blocks, MX_SCALE_ALIGN), MX_SCALE_ALIGN)
    return y_fp8.reshape(y_shape), scale


def _quantize_dispatch(y_origin, dst_type, quant_mode, round_scale, scale,
                       group_index, dst_type_max, pack=False):
    if dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
        return _quantize_fp4(y_origin, dst_type, pack=pack)
    if quant_mode in (0, 1):
        return _quantize_fp8(y_origin, dst_type, quant_mode, round_scale)
    if quant_mode == 2:
        return _quantize_hifp8_static(y_origin, scale, group_index)
    if quant_mode == 3:
        return _quantize_hifp8_dynamic(y_origin, dst_type_max, group_index)
    if quant_mode == 5:
        return _quantize_fp8_cubals(y_origin, dst_type, round_scale)
    raise NotImplementedError(f"No independent reference for quant_mode={quant_mode}")


def _float32_to_bf16_bits(value):
    return value.astype(resolve_numpy_dtype("bfloat16")).view(np.uint16)


def _quantize_e1m2_nibble(y_scaled):
    mag = np.rint(np.abs(y_scaled) / E1M2_STEP).astype(np.int32)
    mag = np.clip(mag, 0, E1M2_MAX_CODE).astype(np.uint8)
    return np.where(y_scaled < 0, mag | 0x8, mag).astype(np.uint8)


def _quantize_fp4(y_origin, dst_type, pack=True):
    block_size = 32
    y_shape = y_origin.shape
    hidden = y_shape[-1]
    y_2d = y_origin.reshape(-1, hidden).astype(np.float32)
    num_tokens = y_2d.shape[0]
    if hidden % block_size != 0:
        raise ValueError("MxFp4 golden only supports hidden divisible by 32")

    num_blocks = hidden // block_size
    y_block = y_2d.reshape(num_tokens, num_blocks, block_size)

    fp4_emax_exp = 2 if dst_type == DT_FLOAT4_E2M1 else 0
    amax = np.max(np.abs(y_block), axis=-1)
    e_amax = ((_float32_to_bf16_bits(amax) >> 7) & 0xFF).astype(np.int32)
    e8m0 = np.maximum(e_amax - fp4_emax_exp, 0).astype(np.uint8)
    inv_scale = np.exp2(127.0 - e8m0.astype(np.float32)).astype(np.float32)
    y_scaled = y_block * inv_scale.reshape(num_tokens, num_blocks, 1)

    if dst_type == DT_FLOAT4_E2M1:
        fp4_values = (
            y_scaled.reshape(num_tokens, hidden)
            .astype(np.float32)
            .astype(_fp4_dtype(dst_type))
        )
        nibble = fp4_values.view(np.uint8).reshape(num_tokens, hidden)
    elif dst_type == DT_FLOAT4_E1M2:
        nibble = _quantize_e1m2_nibble(y_scaled.astype(np.float32)).reshape(
            num_tokens, hidden
        )
        fp4_values = nibble.view(_fp4_dtype(dst_type))
    else:
        raise RuntimeError(
            f"MxFp4 golden only implements FLOAT4_E2M1/E1M2, got {dst_type}"
        )

    if num_blocks % 2 != 0:
        e8m0 = np.pad(e8m0, ((0, 0), (0, 1)), mode="constant")
    scale = e8m0.view(resolve_numpy_dtype("float8_e8m0")).reshape(
        *y_shape[:-1], _ceil_div(num_blocks, 2), 2
    )
    if not pack:
        return fp4_values.reshape(y_shape), scale

    packed = np.bitwise_or(
        nibble[:, 0::2],
        nibble[:, 1::2] << np.uint8(4),
    ).astype(np.uint8)
    packed = packed.view(_fp4_dtype(dst_type))
    return packed.reshape(*y_shape[:-1], _ceil_div(hidden, 2)), scale


def _cast_y_origin(y_origin, x):
    x_np = _to_numpy(x)
    if x_np.dtype.name == "bfloat16":
        return y_origin.astype(resolve_numpy_dtype("bfloat16"))
    return y_origin.astype(x_np.dtype, copy=False)


def _maybe_to_torch(value, use_torch):
    if not use_torch:
        return value
    if value is None or not isinstance(value, np.ndarray):
        return value
    if value.dtype.name in ("float4_e2m1", "float4_e1m2", "float8_e8m0"):
        return value
    return numpy_to_torch_tensor(value)


def aclnn_swiglu_group_quant_golden(
    x,
    weightOptional,
    groupIndexOptional,
    scaleOptional,
    dstType,
    quantMode,
    blockSize,
    roundScale,
    clampLimit,
    dstTypeMax,
    outputOrigin,
    yOut,
    yScaleOut,
    yOriginOut,
    **kwargs,
):
    del blockSize
    use_torch = kwargs.get("use_torch", False)
    dst_type = _dtype_to_int(dstType)
    quant_mode = int(quantMode)
    token_num = _token_num(x)
    real_bs = _real_token_num(x, groupIndexOptional)
    y_origin, y_quant = _compute_swiglu(
        x, weightOptional, clampLimit, variant=(quant_mode == 5))

    y, y_scale = _quantize_dispatch(
        y_quant, dst_type, quant_mode, bool(roundScale), scaleOptional,
        groupIndexOptional, dstTypeMax, pack=True)

    y_origin = _cast_y_origin(y_origin, x)
    y = _merge_output_buffer(y, yOut, token_num, real_bs)
    y_scale = _merge_output_buffer(y_scale, yScaleOut, token_num, real_bs)
    y_origin = (
        _merge_output_buffer(y_origin, yOriginOut, token_num, real_bs)
        if outputOrigin
        else None
    )
    return (
        _maybe_to_torch(y, use_torch),
        _maybe_to_torch(y_scale, use_torch),
        _maybe_to_torch(y_origin, use_torch),
    )


def aclnn_swiglu_group_quant_input(
    x,
    weightOptional,
    groupIndexOptional,
    scaleOptional,
    dstType,
    quantMode,
    blockSize,
    roundScale,
    clampLimit,
    dstTypeMax,
    outputOrigin,
    yOut,
    yScaleOut,
    yOriginOut,
    **kwargs,
):
    del quantMode, blockSize, roundScale
    del scaleOptional, clampLimit, dstTypeMax, outputOrigin, yOut, yScaleOut, yOriginOut
    dst_type = _dtype_to_int(dstType)
    if dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
        x_np = _to_numpy(x)
        hidden = x_np.shape[-1] // 2
        stable_x = np.ones(x_np.shape, dtype=np.float32)
        sign_pattern = np.where(np.arange(hidden) % 2 == 0, 1.0, -1.0).astype(
            np.float32
        )
        stable_x.reshape(-1, x_np.shape[-1])[:, hidden:] = sign_pattern
        _write_tensor(x, stable_x)
        if weightOptional is not None:
            _write_tensor(
                weightOptional,
                np.ones(_to_numpy(weightOptional).shape, dtype=np.float32),
            )
    if groupIndexOptional is None:
        return
    token_num = int(np.prod(_to_numpy(x).shape[:-1]))
    group_index = _to_numpy(groupIndexOptional).reshape(-1)
    group_index[...] = 0
    if group_index.size == 1:
        group_index[0] = token_num
    else:
        group_index[0] = token_num // 2
        group_index[1] = token_num - group_index[0]
    if isinstance(groupIndexOptional, np.ndarray):
        return
    import torch

    groupIndexOptional.copy_(
        torch.as_tensor(group_index, device=groupIndexOptional.device)
    )


def swiglu_group_quant_golden(
    x,
    weight,
    group_index,
    scale=None,
    dst_type=DT_FLOAT8_E4M3FN,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=DEFAULT_CLAMP_LIMIT,
    output_origin=False,
    alpha=1.0,
    bias=0.0,
    dst_type_max=15.0,
    **kwargs,
):
    del block_size, kwargs
    dst_type = _dtype_to_int(dst_type)
    quant_mode = int(quant_mode)
    token_num = _token_num(x)
    real_bs = _real_token_num(x, group_index)
    y_origin, y_quant = _compute_swiglu(
        x, weight, clamp_limit, alpha=alpha, bias=bias, variant=(quant_mode == 5))

    y, y_scale = _quantize_dispatch(
        y_quant, dst_type, quant_mode, bool(round_scale), scale, group_index,
        dst_type_max, pack=False)

    y_origin = _cast_y_origin(y_origin, x) if output_origin else None
    y = _merge_output_buffer(y, None, token_num, real_bs)
    y_scale = _merge_output_buffer(y_scale, None, token_num, real_bs)
    y_origin = (
        _merge_output_buffer(y_origin, None, token_num, real_bs)
        if output_origin
        else None
    )
    return y, y_scale, y_origin


def torch_swiglu_group_quant_golden(
    x,
    weight=None,
    group_index=None,
    scale=None,
    *,
    dst_type=291,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=DEFAULT_CLAMP_LIMIT,
    dst_type_max=15.0,
    output_origin=False,
    **kwargs,
):
    """Use the packed ACLNN reference with the Torch dtype and output conventions."""
    if quant_mode not in (0, 1):
        raise NotImplementedError(f"No independent reference for quant_mode={quant_mode}")
    dst_type = {
        23: DT_FLOAT8_E5M2,
        24: DT_FLOAT8_E4M3FN,
        291: DT_FLOAT8_E5M2,
        292: DT_FLOAT8_E4M3FN,
        296: DT_FLOAT4_E2M1,
        297: DT_FLOAT4_E1M2,
    }.get(dst_type, dst_type)
    y, y_scale, y_origin = aclnn_swiglu_group_quant_golden(
        x, weight, group_index, scale, dst_type, quant_mode, block_size,
        round_scale, clamp_limit, dst_type_max, output_origin, None, None, None,
    )
    if dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
        y = y.view(np.uint8)
    if y_origin is None:
        y_origin = np.empty((0,), dtype=_to_numpy(x).dtype)
    return y, y_scale, y_origin


def swiglu_group_quant_input(
    x,
    weight,
    group_index,
    scale=None,
    dst_type=DT_FLOAT8_E4M3FN,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=DEFAULT_CLAMP_LIMIT,
    output_origin=False,
    **kwargs,
):
    del kwargs
    aclnn_swiglu_group_quant_input(
        x,
        weight,
        group_index,
        None,
        dst_type,
        quant_mode,
        block_size,
        round_scale,
        clamp_limit,
        None,
        output_origin,
        None,
        None,
        None,
    )
    return x, weight, group_index, scale
