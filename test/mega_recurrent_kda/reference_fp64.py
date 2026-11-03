# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unchanged FP64 projection and Conv helpers for the Replay reference."""

from __future__ import annotations

import torch

HEAD_DIM = 128
CONV_KERNEL_SIZE = 4
# Q/K RMS normalisation epsilon is a compile-time constant in the sample
# (``normalize_qk`` uses ``1e-06``); the output RMSNorm uses the runtime scalar.
QK_RMS_EPSILON = 1e-6

_FP64 = torch.float64
_FP32 = torch.float32
_BF16 = torch.bfloat16


def _fp32_runtime_scalar(value) -> float:
    """Return the FP32 value the device actually receives for a runtime scalar."""
    return float(torch.tensor(float(value), dtype=_FP32).item())


# Runtime FP32 value of the fixed Q/K normalisation epsilon, then used as an
# exact FP64 constant (the device adds it in FP32 arithmetic).
_QK_RMS_EPSILON_FP32 = _fp32_runtime_scalar(QK_RMS_EPSILON)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"mega_recurrent_kda cpu_hp peer: {message}")


def _project(value: torch.Tensor, weight: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    """``value @ weight.T`` accumulated in FP64, rounded once at the storage dtype.

    ``weight`` uses the operator's ``[out, in]`` layout.  This is the peer's
    single projection primitive; ``output_dtype`` selects the declared contract
    boundary (FP32 for the raw QKV workspace, BF16 for the four BF16 projections
    and for the final ABI output).
    """
    accumulated = torch.matmul(value.to(_FP64), weight.to(_FP64).transpose(-1, -2))
    return accumulated.to(output_dtype)


def _causal_conv1d_silu(
    raw_qkv: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
):
    """Pooled K=4 causal Conv1D + SiLU with the operator's Conv-state semantics.

    The window products and the SiLU run in FP64; the only rounding points are the
    BF16 Conv output and the BF16 history rows (a FP32 ``raw_qkv`` value is
    rounded to BF16 when it becomes history).  Slot 0 is the immutable null slot:
    it produces an all-zero sequence and keeps its Conv state rows unchanged.  All
    other selected slots receive the last two selected history rows at ``[0:2]``
    and the raw QKV proposals at ``[2:S+2]``; untouched rows/slots are preserved.

    Returns ``(convolved_bf16 [B,S,3P], conv_state_new [C,L,3P])``.
    """
    if raw_qkv.ndim != 3:
        raise ValueError("mega_recurrent_kda cpu_hp peer: raw_qkv must be [B,S,3*P]")
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    _require(tuple(conv1d_weight.shape) == (CONV_KERNEL_SIZE, channels), "conv1d_weight must be [4,3*P]")
    _require(conv_state.ndim == 3 and int(conv_state.shape[2]) == channels, "conv_state must be [pool,state_length,3*P]")
    _require(int(conv_state.shape[1]) >= seq_len + CONV_KERNEL_SIZE - 2, "conv_state state_length must be at least S+2")
    _require(tuple(conv_state_indices.shape) == (batch_size,), "conv_state_indices must be [B]")
    _require(tuple(conv_num_accepted_tokens.shape) == (batch_size,), "conv_num_accepted_tokens must be [B]")

    convolved = torch.zeros((batch_size, seq_len, channels), dtype=_BF16)
    conv_state_new = conv_state.clone()
    filter_fp64 = conv1d_weight.to(_FP64)

    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index == 0:
            # Null slot: zero Conv output for every proposal token, state untouched.
            continue
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        # The selected history window is read from the *original* pool (never from
        # writes of this call), mirroring the device's snapshot semantics.
        history = conv_state[cache_index, offset:history_stop].to(_FP64)
        _require(int(history.shape[0]) == CONV_KERNEL_SIZE - 1, "accepted Conv history exceeds state_length")
        for token in range(seq_len):
            current = raw_qkv[batch_index, token].to(_FP64)
            window = torch.cat((history, current.unsqueeze(0)), dim=0)
            taps = window * filter_fp64
            convolved_fp64 = taps[0] + taps[1] + (taps[2] + taps[3])
            # SiLU in FP64, then the BF16 Conv-output storage boundary.
            convolved[batch_index, token] = (convolved_fp64 * torch.sigmoid(convolved_fp64)).to(_BF16)
            # The FP32 raw QKV value enters the BF16 history rounded to BF16.
            history = torch.cat((history[1:], current.to(_BF16).to(_FP64).unsqueeze(0)), dim=0)
        selected = conv_state[cache_index, offset:history_stop]
        conv_state_new[cache_index, :2].copy_(selected[1:])
        proposal_stop = 2 + seq_len
        conv_state_new[cache_index, 2:proposal_stop].copy_(raw_qkv[batch_index])
    return convolved, conv_state_new


