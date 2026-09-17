#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""A `torch._VF.lstm`-shaped handle on SingleLayerLstm, for precision testing.

Two entry points, same argument list as aten's `lstm.input`:

    lstm(...)        -> (output, hy, cy)                     -- forward only
    lstm_train(...)  -> (output, hy, cy, dx, dh0, dc0, *dparams)  -- forward and backward

Both **dispatch on the device of `input`**: on the NPU they run this operator, anywhere else they
run `torch._VF.lstm`. That is what makes one CSV row runnable on three legs -- here on Ascend 950,
at float64 on a CPU as golden, at the case dtype on CUDA -- with no per-leg
bookkeeping anywhere in the harness. The golden and competitor legs therefore execute PyTorch's own
LSTM, not a transcription of it that is only supposed to be equivalent.

Because of that dispatch, this module must import on a box that has no NPU at all. `_C` carries the
`TORCH_LIBRARY` registrations and links against torch_npu, so it is loaded lazily, on the first call
that actually reaches the NPU branch.

The default NPU build calls the explicitly selected candidate `aclnnLSTM` library, including its
parameter checks and layer dispatch to l0op and the packaged kernel. It does not exercise the
upstream op-plugin dispatch. Explicit `l0op` and `raw_diagnostic` builds isolate lower layers;
their results must never be counted as public ACLNN coverage. The default ACLNN path is currently
forward-only and refuses reachable autograd; lstm_train requires a diagnostic backend.
"""

__version__ = "1.1.0"

from typing import List, Sequence, Tuple

import torch

__all__ = ["lstm", "lstm_train"]

# Devices whose LSTM is PyTorch's own. Anything else is taken to be the NPU -- naming the NPU
# positively would mean asking torch_npu what it registered, and torch_npu is exactly what a
# golden / competitor box does not have.
_TORCH_NATIVE_DEVICES = ("cpu", "cuda", "mps", "xpu", "hip")

_C_LOADED = False


def _ensure_registered():
    """Load `_C` the first time a call actually reaches the NPU."""
    global _C_LOADED
    if _C_LOADED:
        return
    try:
        from . import _C  # noqa: F401  -- importing it runs the TORCH_LIBRARY registrations
    except ImportError as e:
        raise ImportError(
            "An NPU tensor reached npu_vf_testkits but _C is not importable. Build and install the "
            "wheel first: bash build.sh --soc=ascend950 --install"
        ) from e
    _C_LOADED = True


def _on_npu(t: torch.Tensor) -> bool:
    return t.device.type not in _TORCH_NATIVE_DEVICES


def lstm(
    input: torch.Tensor,
    hx: List[torch.Tensor],
    params: List[torch.Tensor],
    has_biases: bool,
    num_layers: int,
    dropout: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same call as ``torch._VF.lstm(...)`` on the ``.input`` overload."""
    args = (input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
    if _on_npu(input):
        _ensure_registered()
        return torch.ops.npu_vf_testkits.lstm(*args)
    return torch._VF.lstm(*args)


def _grad_seed(like: torch.Tensor, phase: float) -> torch.Tensor:
    """A deterministic upstream gradient.

    It must be bit-reproducible across the three legs and across reruns, so it cannot come from the
    RNG. It also must not be constant: `ones` makes every column of dW the same sum and would hide a
    column permutation, which is precisely the kind of bug the fused [I+H, 4H] weight invites. A
    cosine ramp is cheap, sign-varied, and a pure function of (shape, phase).

    THE RAMP IS BUILT IN float64 AND THEN CAST, WHICH IS WHAT MAKES IT THE SAME RAMP ON EVERY LEG.
    It used to be built at `like.dtype`, so this leg computed `arange * 0.017` and `cos` at the
    case dtype while the golden did it at float64 and the third party at float32 -- three different
    upstream gradients, and so three different problems. Measured at n=2048, float16: this leg's
    seed was 2.6e-2 from the exact ramp where rounding the exact ramp to float16 is 2.4e-4, a
    factor of 107; bfloat16 was 0.1996 against 1.95e-3. float16's `arange` is not even exact past
    2048, and the gap grows with the tensor, which is why the gradient ratios grew with T, B and H.

    Casting to `like.dtype` rather than leaving it wide: this leg can only hold the case dtype, so
    the upstream gradient in the problem statement has to be the one that dtype can represent --
    the same treatment x, w and h0 already get, where the case supplies one value and each leg
    widens it. No threshold is touched by this.
    """
    n = like.numel()
    ramp = torch.arange(n, dtype=torch.float64) * 0.017 + phase
    return torch.cos(ramp).to(dtype=like.dtype, device=like.device).reshape(like.shape)


def lstm_train(
    input: torch.Tensor,
    hx: List[torch.Tensor],
    params: List[torch.Tensor],
    has_biases: bool,
    num_layers: int,
    dropout: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
) -> Tuple[torch.Tensor, ...]:
    """Forward and backward in one call, flattened into one tuple of tensors.

    Returns ``(output, hy, cy, dx, dh0, dc0, *dparams)`` -- 6 + len(params) entries. Flattening is
    what lets the backward be judged by the ordinary three-leg cross_check: the harness compares
    return values slot for slot and needs to know nothing about autograd. The alternative, teaching
    the harness to read `.grad`, would be a change to the harness for one operator.

    The leaves are detached copies made here rather than the caller's tensors, so the gradients are
    a function of this call alone and repeated runs cannot accumulate into each other.
    """
    x = input.detach().clone().requires_grad_(True)
    hx_leaves = [t.detach().clone().requires_grad_(True) for t in hx]
    p_leaves = [t.detach().clone().requires_grad_(True) for t in params]

    output, hy, cy = lstm(
        x, hx_leaves, p_leaves, has_biases, num_layers, dropout, train, bidirectional, batch_first
    )

    # Backprop through all three outputs, with a different phase each, so dh and dc reach the
    # backward as something other than zero -- they are separate kernel inputs and a case that only
    # seeds `output` never exercises them.
    outs = (output, hy, cy)
    leaves = [x, *hx_leaves, *p_leaves]
    if not any(o.requires_grad for o in outs):
        # An empty result -- batch 0 or hidden 0. The forward skips the autograd node entirely for
        # those (see the note at the IsEmptyResult check in lstm_plugin.cpp), so there is no graph
        # to differentiate and torch.autograd.grad would raise. Every gradient is zero there and
        # some of them are themselves empty: with no batch rows nothing contributes to dw and db,
        # and with no hidden units nothing downstream depends on x. Returning zeros of each leaf's
        # own shape is the same answer the float64 golden leg produces, slot for slot.
        grads = tuple(torch.zeros_like(t) for t in leaves)
    else:
        seeds = tuple(_grad_seed(o, phase) for o, phase in zip(outs, (0.0, 1.3, 2.6)))
        grads = torch.autograd.grad(outs, leaves, grad_outputs=seeds)

    return (output.detach(), hy.detach(), cy.detach(), *grads)


def flat_output_names(num_layers: int) -> Sequence[str]:
    """Names for what `lstm_train` returns, in order -- for reading a comparison report."""
    per_layer = ("dw_ih", "dw_hh", "db_ih", "db_hh")
    return ("output", "hy", "cy", "dx", "dh0", "dc0") + tuple(
        f"{n}_l{layer}" for layer in range(num_layers) for n in per_layer
    )
