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
their results must never be counted as public ACLNN coverage. The default ACLNN autograd path
retains real forward saved tensors and calls the explicitly selected aclnnLstmBackward library.
Unsupported public dtype/shape contracts raise errors; there is no diagnostic fallback.
"""

__version__ = "1.3.0"

import os
from typing import List, Optional, Sequence, Tuple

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


_SEED_DTYPES = {
    "float16": torch.float16, "bfloat16": torch.bfloat16,
    "float32": torch.float32, "float64": torch.float64,
}
last_grad_seed_dtype: Optional[str] = None


def _seed_storage_dtype(explicit: Optional[torch.dtype]) -> torch.dtype:
    """The CSV's declared width, shared by CPU golden, CUDA and NPU."""
    if explicit is not None:
        if explicit not in _SEED_DTYPES.values():
            raise ValueError(f"Unsupported gradient seed dtype: {explicit}")
        return explicit
    name = os.environ.get("NPU_VF_TESTKITS_SEED_DTYPE")
    if name not in _SEED_DTYPES:
        raise ValueError(
            "Specify grad_seed_dtype or NPU_VF_TESTKITS_SEED_DTYPE using the row's "
            "declared floating dtype; inferring it from each leg changes the problem")
    return _SEED_DTYPES[name]


def _grad_seed(like: torch.Tensor, phase: float, storage: torch.dtype) -> torch.Tensor:
    """CPU FP64 ramp -> row storage dtype -> this leg's dtype/device.

    dL/dy is an input. Quantizing separately at the golden and tested widths
    would differentiate different functions. CPU ramp construction also avoids
    differences between device cosine implementations.
    """
    ramp = torch.arange(like.numel(), device="cpu", dtype=torch.float64)
    ramp.mul_(0.017).add_(phase).cos_()
    return ramp.to(storage).to(device=like.device, dtype=like.dtype).reshape(like.shape)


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
    *,
    grad_seed_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, ...]:
    """Forward and backward in one call, flattened into one tuple of tensors.

    Returns ``(output, hy, cy, dx, dh0, dc0, *dparams)`` -- 6 + len(params) entries. Flattening is
    what lets the backward be judged by the ordinary three-leg cross_check: the harness compares
    return values slot for slot and needs to know nothing about autograd. The alternative, teaching
    the harness to read `.grad`, would be a change to the harness for one operator.

    Pass the row's declared dtype through keyword-only grad_seed_dtype or\n    NPU_VF_TESTKITS_SEED_DTYPE, including for a widened FP64 golden leg.\n\n    The leaves are detached copies made here rather than the caller's tensors, so the gradients are
    a function of this call alone and repeated runs cannot accumulate into each other.
    """
    global last_grad_seed_dtype
    last_grad_seed_dtype = None
    storage = _seed_storage_dtype(grad_seed_dtype)
    last_grad_seed_dtype = str(storage).rsplit(".", 1)[-1]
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
        raise RuntimeError("lstm_train received no autograd graph; refusing fabricated zero gradients")
    seeds = tuple(_grad_seed(o, phase, storage) for o, phase in zip(outs, (0.0, 1.3, 2.6)))
    grads = torch.autograd.grad(outs, leaves, grad_outputs=seeds)

    return (output.detach(), hy.detach(), cy.detach(), *grads)


def flat_output_names(num_layers: int) -> Sequence[str]:
    """Names for what `lstm_train` returns, in order -- for reading a comparison report."""
    per_layer = ("dw_ih", "dw_hh", "db_ih", "db_hh")
    return ("output", "hy", "cy", "dx", "dh0", "dc0") + tuple(
        f"{n}_l{layer}" for layer in range(num_layers) for n in per_layer
    )
