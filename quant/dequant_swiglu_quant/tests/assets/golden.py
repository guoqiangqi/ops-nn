#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""dequant_swiglu_quant golden and input plugins"""

import numpy as np

from ttk.utilities.dtypes import (
    numpy_bfloat16,
    numpy_float4_e1m2,
    numpy_float4_e2m1,
    numpy_float8_e4m3fn,
    numpy_float8_e5m2,
)


__golden__ = {
    "kernel": {
        "dequant_swiglu_quant": "dequant_swiglu_quant_golden",
    },
}

__input__ = {
    "kernel": {
        "dequant_swiglu_quant": "dequant_swiglu_quant_input",
    },
}


MAX_VALUE_WITH_INT8 = 127
MIN_VALUE_WITH_INT8 = -128
MAX_VALUE_WITH_FLOAT8E5M2 = 57344
MAX_VALUE_WITH_FLOAT8E4M3 = 448
MAX_VALUE_WITH_FLOAT4E2M1 = 6
MAX_VALUE_WITH_FLOAT4E1M2 = 1.75

ROUND_MODE_MAP = {
    "rint": np.rint,
    "round": np.round,
    "floor": np.floor,
    "ceil": np.ceil,
    "trunc": np.trunc,
}

_DST_DTYPE_MAP = {
    2: np.int8,
    35: numpy_float8_e5m2(),
    36: numpy_float8_e4m3fn(),
    40: numpy_float4_e2m1(),
    41: numpy_float4_e1m2(),
}


def _to_numpy(t):
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    if hasattr(t, "cpu"):
        return t.cpu().numpy()
    return np.asarray(t)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _get_max_num(dst_type):
    if dst_type == 2:
        return MAX_VALUE_WITH_INT8
    if dst_type == 35:
        return MAX_VALUE_WITH_FLOAT8E5M2
    if dst_type == 36:
        return MAX_VALUE_WITH_FLOAT8E4M3
    if dst_type == 40:
        return MAX_VALUE_WITH_FLOAT4E2M1
    if dst_type == 41:
        return MAX_VALUE_WITH_FLOAT4E1M2
    return MAX_VALUE_WITH_INT8


def _transform_output(y, dst_type, round_mode):
    if dst_type == 2:
        y = ROUND_MODE_MAP.get(round_mode, np.rint)(y)
        return y.astype(np.int8)
    elif dst_type in (40, 41):
        np_dtype = _DST_DTYPE_MAP[dst_type]
        tmp = y.astype(np.float32).astype(numpy_bfloat16())
        return tmp.astype(np.float32).astype(np_dtype)
    else:
        return y.astype(_DST_DTYPE_MAP[dst_type])


def _dequant(
    x_part, bias_part, weight_scale_part, activation_scale_part, x_dtype, bias_type
):
    if "int32" in x_dtype:
        if bias_type == "int32" and bias_part is not None:
            x_part = x_part + bias_part
        x_part = x_part.astype(np.float32)

        if activation_scale_part is not None:
            x_part = x_part * weight_scale_part
            x_part = x_part * activation_scale_part
        else:
            if weight_scale_part is not None:
                x_part = x_part * weight_scale_part

        if bias_type != "int32" and bias_type != "" and bias_part is not None:
            x_part = x_part + bias_part.astype(np.float32)
    else:
        x_part = x_part.astype(np.float32)
    return x_part


def dequant_swiglu_quant_golden(
    x,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    activate_left=False,
    quant_mode="dynamic",
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    dst_type=2,
    round_mode="rint",
    activate_dim=-1,
    **kwargs,
):
    x = _to_numpy(x)
    weight_scale = _to_numpy(weight_scale)
    activation_scale = _to_numpy(activation_scale)
    bias = _to_numpy(bias)
    quant_scale = _to_numpy(quant_scale)
    quant_offset = _to_numpy(quant_offset)
    group_index = _to_numpy(group_index)

    if quant_scale is not None and "bfloat16" in str(quant_scale.dtype):
        quant_scale = quant_scale.astype(np.float32)
    if quant_offset is not None and "bfloat16" in str(quant_offset.dtype):
        quant_offset = quant_offset.astype(np.float32)

    orig_shape = x.shape
    x_dtype = str(x.dtype)
    bias_type = str(bias.dtype) if bias is not None else ""

    if activate_dim < 0:
        activate_dim = activate_dim + len(orig_shape)

    is_last_axis = activate_dim == len(orig_shape) - 1
    is_int32 = "int32" in x_dtype
    is_dynamic = str(quant_mode).lower() == "dynamic" or quant_mode == 1
    max_val = _get_max_num(dst_type)

    if weight_scale is not None:
        if weight_scale.ndim == 1:
            weight_scale = weight_scale.reshape(1, -1)

    if activation_scale is not None:
        activation_scale = activation_scale.reshape(-1, 1)

    if bias is not None and "bfloat" in str(bias.dtype):
        bias = bias.astype(np.float32)

    if quant_offset is None:
        quant_offset = np.array([0], dtype=np.float32)

    if quant_scale is not None and quant_scale.ndim == 1:
        if group_index is not None:
            quant_scale = quant_scale.reshape(-1, 1)
        else:
            quant_scale = quant_scale.reshape(1, -1)

    if "bfloat16" in x_dtype or "float16" in x_dtype:
        x = x.astype(np.float32)

    if is_last_axis:
        if is_int32:
            x_2d = x.reshape(-1, orig_shape[-1])
        else:
            x_2d = x.reshape(-1, orig_shape[-1]).astype(np.float32)
        total_rows = x_2d.shape[0]
        H = orig_shape[-1]
        half_H = H // 2

        if group_index is not None:
            gi = group_index.astype(np.int64).reshape(-1)
        else:
            gi = np.array([total_rows], dtype=np.int64)

        y_out = np.zeros((total_rows, half_H), dtype=np.float32)
        scale_out = np.zeros(total_rows, dtype=np.float32)

        offset = 0
        for g_idx in range(gi.shape[0]):
            g_size = int(gi[g_idx])
            if g_size == 0:
                continue

            x_part = x_2d[offset : offset + g_size]

            if is_int32:
                ws_part = weight_scale[g_idx] if weight_scale is not None else None
                act_s_part = (
                    activation_scale[offset : offset + g_size]
                    if activation_scale is not None
                    else None
                )
                bias_part = bias[g_idx] if bias is not None else None
                x_part = _dequant(
                    x_part, bias_part, ws_part, act_s_part, x_dtype, bias_type
                )
            else:
                x_part = x_part.astype(np.float32)

            if swiglu_mode == 1:
                self_tensor = x_part[..., ::2]
                other = x_part[..., 1::2]
                self_tensor = np.minimum(self_tensor, clamp_limit)
                other = np.clip(other, -clamp_limit, clamp_limit)
                self_tensor = self_tensor * _sigmoid(glu_alpha * self_tensor)
                y1 = self_tensor * (other + glu_bias)
            else:
                left = x_part[:, :half_H]
                right = x_part[:, half_H:]
                if activate_left:
                    y1 = _silu(left) * right
                else:
                    y1 = _silu(right) * left

            if not is_dynamic:
                qs = (
                    quant_scale[g_idx]
                    if quant_scale is not None
                    else np.array([1], dtype=np.float32)
                )
                qo = quant_offset[g_idx]
                y1 = y1 / qs
                y1 = y1 + qo
                y_scale = None
            else:
                if quant_scale is not None and is_last_axis:
                    y1 = y1 * quant_scale[g_idx]
                abs_vals = np.abs(y1)
                max_per_row = np.max(abs_vals, axis=-1)
                y_scale = max_per_row / max_val
                max_per_row = max_val / max_per_row
                y1 = y1 * max_per_row[:, np.newaxis]

            if dst_type == 2:
                y1 = np.clip(y1, MIN_VALUE_WITH_INT8, MAX_VALUE_WITH_INT8)
            else:
                y1 = np.clip(y1, -max_val, max_val)

            y_out[offset : offset + g_size] = y1
            if y_scale is not None:
                scale_out[offset : offset + g_size] = y_scale
            offset += g_size

        y_final = y_out.reshape(*orig_shape[:-1], half_H)
        scale_final = scale_out.reshape(*orig_shape[:-1])

    else:
        if is_int32:
            x_2d = x.reshape(-1, orig_shape[-1])
        else:
            x_2d = x.reshape(-1, orig_shape[-1]).astype(np.float32)

        if is_int32:
            x_dequant = _dequant(
                x_2d, bias, weight_scale, activation_scale, x_dtype, bias_type
            )
        else:
            x_dequant = x_2d.astype(np.float32)

        x2 = x_dequant.reshape(orig_shape)

        split_dim = orig_shape[activate_dim]
        half_split = split_dim // 2

        idx_left = [slice(None)] * len(orig_shape)
        idx_left[activate_dim] = slice(0, half_split)
        idx_right = [slice(None)] * len(orig_shape)
        idx_right[activate_dim] = slice(half_split, split_dim)

        x_left = x2[tuple(idx_left)]
        x_right = x2[tuple(idx_right)]

        if activate_left:
            y = _silu(x_left) * x_right
        else:
            y = _silu(x_right) * x_left

        if not is_dynamic:
            y = y + quant_offset
            y_scale = None
        else:
            if quant_scale is not None and is_last_axis:
                pass
            if quant_scale is not None and not is_last_axis:
                y = y * quant_scale
            abs_vals = np.abs(y)
            max_values = np.max(abs_vals, axis=-1, keepdims=True)
            y_scale = max_values / max_val
            max_values = max_val / max_values
            y = y * max_values

        if dst_type == 2:
            y = np.clip(y, MIN_VALUE_WITH_INT8, MAX_VALUE_WITH_INT8)
        else:
            y = np.clip(y, -max_val, max_val)

        y_final = y
        if y_scale is not None:
            scale_final = y_scale.squeeze(-1)
        else:
            scale_final = np.zeros(y.shape[:-1], dtype=np.float32)

    y_final = _transform_output(y_final, dst_type, round_mode)

    return y_final, scale_final


def _generate_positive_integer_array(n, s):
    if n > s:
        raise ValueError(f"array length {n} cannot exceed sum {s}")
    arr = np.ones(n, dtype=np.int64)
    remaining = s - n
    for _ in range(remaining):
        idx = np.random.randint(0, n)
        arr[idx] += 1
    return arr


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


def dequant_swiglu_quant_input(
    x,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    **kwargs,
):
    del kwargs
    if group_index is not None:
        x_np = _to_numpy(x)
        x_2d = x_np.reshape(-1, x_np.shape[-1])
        total_rows = x_2d.shape[0]
        gi_np = _to_numpy(group_index).reshape(-1)
        n = gi_np.shape[0]
        if weight_scale is not None:
            ws_np = _to_numpy(weight_scale)
            if ws_np.ndim == 2 and ws_np.shape[0] != n:
                n = ws_np.shape[0]
        new_gi = _generate_positive_integer_array(n, total_rows).astype(gi_np.dtype)
        if n != gi_np.shape[0]:
            if hasattr(group_index, "reshape"):
                group_index = new_gi
            else:
                import torch

                group_index = torch.from_numpy(new_gi)
        else:
            _write_tensor(group_index, new_gi)
        if bias is not None:
            bias_np = _to_numpy(bias)
            if bias_np.ndim == 1 and n > 1:
                bias_2d = np.broadcast_to(
                    bias_np.reshape(1, -1), (n, bias_np.shape[0])
                ).copy()
                if hasattr(bias, "reshape") and not hasattr(bias, "copy_"):
                    bias = bias_2d
                else:
                    import torch

                    bias = torch.from_numpy(bias_2d).to(bias.dtype)

    return (
        x,
        weight_scale,
        activation_scale,
        bias,
        quant_scale,
        quant_offset,
        group_index,
    )
