#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
DequantSituQuant TTK kernel 级 Golden 实现。

支持三种输入路径：
  INT8:  per-channel dequant (weight_scale + bias) → Situ → static/dynamic quant
  INT32: MoE grouped-matmul accumulator (reinterpret as float) → per-expert weight_scale * per-row activation_scale + bias → Situ → dynamic quant
  BF16:  pre-dequantized (skip dequant) → Situ → dynamic quant
"""

import numpy as np
import torch

__golden__ = {"kernel": {"dequant_situ_quant": "dequant_situ_quant_golden"}}

DYNAMIC_QUANT_FACTOR = 1.0 / 127.0
INT8_MIN = -128
INT8_MAX = 127


def _situ(dequant_out, beta, linear_beta, activate_left):
    """Situ 激活子计算 (fp32)。gate/up 切分与 kernel ComputeSitu 一致。"""
    last_dim = dequant_out.shape[-1]
    h = last_dim // 2
    if activate_left:
        gate = dequant_out[..., :h]
        up = dequant_out[..., h:]
    else:
        gate = dequant_out[..., h:]
        up = dequant_out[..., :h]
    beta_f = float(beta)
    situ_a = beta_f * torch.tanh(gate / beta_f) * torch.sigmoid(gate)
    if float(linear_beta) > 0.0:
        lb = float(linear_beta)
        up = lb * torch.tanh(up / lb)
    return situ_a * up


def _dynamic_quant(situ_out, quant_scale=None):
    """Dynamic per-row INT8 quantization."""
    s = situ_out
    if quant_scale is not None:
        s = s * quant_scale.to(torch.float32)
    absmax = s.abs().amax(dim=-1, keepdim=True)
    scale_val = absmax * DYNAMIC_QUANT_FACTOR
    scale_eff = torch.where(scale_val == 0.0, torch.ones_like(scale_val), scale_val)
    quantized = s / scale_eff
    return quantized, scale_val.squeeze(-1)


def _static_quant(situ_out, quant_scale=None, quant_offset=None):
    """Static INT8 quantization."""
    quantized = situ_out
    if quant_scale is not None:
        qs = quant_scale.to(torch.float32)
        if qs.numel() == 1:
            qsv = float(qs.reshape(-1)[0])
            qsv = 1.0 if qsv == 0.0 else qsv
            quantized = quantized / qsv
        else:
            quantized = quantized / qs
        if quant_offset is not None:
            qo = quant_offset.to(torch.float32)
            if qo.numel() == 1:
                quantized = quantized + float(qo.reshape(-1)[0])
            else:
                quantized = quantized + qo
    return quantized, torch.zeros(quantized.shape[:-1], dtype=torch.float32)


def _cast_to_int8(quantized):
    """FP32 → INT8 cast matching kernel: FP32→INT32(RINT)→FP16(ROUND)→INT8(TRUNC)."""
    quantized = torch.round(quantized)
    quantized = torch.clamp(quantized, INT8_MIN, INT8_MAX)
    return quantized.to(torch.int8)


def dequant_situ_quant_torch(
    x,
    *,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    beta=4.0,
    linear_beta=25.0,
    activate_left=True,
    quant_type="dynamic",
):
    """
    Torch 实现 (CPU)。输入 torch.Tensor，输出 (y:int8, scale:float32)。

    INT8 路径:
      x: INT8 [N..., 2H], weight_scale: FP32 [2H] 或 [1], bias: FP32 [2H] 或 [1]
    INT32 路径:
      x: INT32 [rows, width], weight_scale: FP32 [experts, width] 或 [width],
      activation_scale: FP32 [rows], bias: FP32 同 weight_scale, group_index: INT64 [experts]
    BF16 路径:
      x: BF16 [rows, width], 所有可选输入必须 None
    """
    if isinstance(quant_type, str):
        is_dynamic = quant_type.strip().lower() == "dynamic"
    else:
        is_dynamic = bool(int(quant_type))

    is_int8 = x.dtype == torch.int8
    is_int32 = x.dtype == torch.int32
    is_bf16 = x.dtype == torch.bfloat16

    if is_int8:
        x_f = x.to(torch.float32)
        ds = weight_scale.to(torch.float32)
        dequant_out = x_f * ds
        if bias is not None:
            dequant_out = dequant_out + bias.to(torch.float32)

    elif is_int32:
        x_f = x.to(torch.float32)
        rows = x.shape[0]
        width = x.shape[1]
        h = width // 2
        dequant_out = torch.empty((rows, width), dtype=torch.float32)

        if group_index is not None:
            gi = group_index.to(torch.int64).tolist()
            ws = weight_scale.to(torch.float32)
            act_s = activation_scale.to(torch.float32)
            b = bias.to(torch.float32) if bias is not None else None
            offset = 0
            for expert_idx, count in enumerate(gi):
                if count <= 0:
                    continue
                end = min(offset + count, rows)
                rows_slice = slice(offset, end)
                ws_slice = ws[expert_idx] if ws.dim() == 2 else ws
                act_slice = act_s[offset:end].reshape(-1, 1)
                dq = x_f[offset:end] * ws_slice * act_slice
                if b is not None:
                    b_slice = b[expert_idx] if b.dim() == 2 else b
                    dq = dq + b_slice
                dequant_out[offset:end] = dq
                offset = end
        else:
            ws = weight_scale.to(torch.float32)
            act_s = activation_scale.to(torch.float32)
            if ws.dim() == 2 and ws.shape[0] == 1:
                ws = ws.squeeze(0)
            dequant_out = x_f * ws * act_s.reshape(-1, 1)
            if bias is not None:
                b = bias.to(torch.float32)
                if b.dim() == 2 and b.shape[0] == 1:
                    b = b.squeeze(0)
                dequant_out = dequant_out + b

    else:  # BF16
        dequant_out = x.to(torch.float32)

    situ_out = _situ(dequant_out, beta, linear_beta, activate_left)

    if not is_dynamic:
        quantized, y_scale = _static_quant(situ_out, quant_scale, quant_offset)
    else:
        quantized, y_scale = _dynamic_quant(situ_out, quant_scale)

    y = _cast_to_int8(quantized)
    return y, y_scale.to(torch.float32)


def _np_to_torch(arr):
    if arr is None:
        return None
    return torch.from_numpy(np.ascontiguousarray(arr))


def dequant_situ_quant_golden(
    x,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    *,
    beta=4.0,
    linear_beta=25.0,
    activate_left=True,
    quant_type="dynamic",
    **kwargs,
):
    """
    Golden for dequant_situ_quant。参数顺序同 def.cpp 输入 (不含输出)，属性作 kwargs。
    所有输入为 numpy.ndarray，返回 (y:int8, scale:float32) numpy。
    """
    y_t, y_scale_t = dequant_situ_quant_torch(
        _np_to_torch(x),
        weight_scale=_np_to_torch(weight_scale),
        activation_scale=_np_to_torch(activation_scale),
        bias=_np_to_torch(bias),
        quant_scale=_np_to_torch(quant_scale),
        quant_offset=_np_to_torch(quant_offset),
        group_index=_np_to_torch(group_index),
        beta=beta,
        linear_beta=linear_beta,
        activate_left=activate_left,
        quant_type=quant_type,
    )
    return (
        y_t.cpu().numpy().astype(np.int8, copy=False),
        y_scale_t.cpu().numpy().astype(np.float32, copy=False),
    )
