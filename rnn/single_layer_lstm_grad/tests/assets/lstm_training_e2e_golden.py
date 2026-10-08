# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK LSTM forward/backward with explicit dy, dh_n and dc_n inputs.

Tensor arguments: input, hx, params, dy, dh_n, dc_n; then the six VF attributes.
The harness supplies identical declared-dtype inputs to all three backends.
Only the CPU golden widens those supplied values to FP64.
"""

import contextlib
import warnings

import torch

__spec__ = {
    "aclnnLstmBackward": "AclnnLstmBackwardTestSpec",
    "npu_vf_testkits.lstm_train": "VfLstmTrainTestSpec"
}


def _wide(value):
    return value.detach().to(device="cpu", dtype=torch.float64)


def _leaf(value):
    return value.detach().clone().requires_grad_(True)


def _fp64(args):
    if len(args) != 12:
        raise ValueError(
            "Expected input, hx, params, dy, dh_n, dc_n and six VF attributes"
        )
    x, hx, params, dy, dh_n, dc_n, *attributes = args
    for name, value in zip(("dy", "dh_n", "dc_n"), (dy, dh_n, dc_n)):
        if value.dtype != x.dtype or value.device != x.device:
            raise ValueError(
                f"{name} must have the input dtype and device before golden promotion"
            )
    return (
        _wide(x),
        [_wide(t) for t in hx],
        [_wide(t) for t in params],
        _wide(dy),
        _wide(dh_n),
        _wide(dc_n),
        *attributes,
    )


def _backend(args):
    # CUDA ATen accepts H=0; cuDNN rejects it. Do not change device, dtype or TF32 policy.
    if args[0].device.type == "cuda" and args[1][0].shape[-1] == 0:
        warnings.warn(
            "H=0 reference uses CUDA ATen with cuDNN disabled",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.backends.cudnn.flags(
            enabled=False,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        )
    return contextlib.nullcontext()


def _forward(args):
    if len(args) != 9:
        raise ValueError("Expected the nine arguments of aten::lstm.input")
    if float(args[5]) != 0.0:
        raise ValueError(
            "Cross-backend dropout masks are not synchronized; dropout must be zero"
        )
    return tuple(torch._VF.lstm(*args))


def _train(args):
    if len(args) != 12:
        raise ValueError(
            "Expected input, hx, params, dy, dh_n, dc_n and six VF attributes"
        )
    x, hx, params, dy, dh_n, dc_n, *attributes = args
    if not attributes[3]:
        raise ValueError("lstm_train requires train=True")
    leaves = [_leaf(x), *(_leaf(t) for t in hx), *(_leaf(t) for t in params)]
    call = (leaves[0], leaves[1:3], leaves[3:], *attributes)
    with torch.enable_grad(), _backend(call):
        outputs = _forward(call)
        if not any(value.requires_grad for value in outputs):
            raise RuntimeError("Reference returned no autograd graph")
        upstream = (dy, dh_n, dc_n)
        for name, gradient, value in zip(("dy", "dh_n", "dc_n"), upstream, outputs):
            if (
                gradient.shape != value.shape
                or gradient.dtype != value.dtype
                or gradient.device != value.device
            ):
                raise ValueError(
                    f"{name} must match its output's shape, dtype and device"
                )
        gradients = torch.autograd.grad(outputs, leaves, grad_outputs=upstream)
    return tuple(value.detach() for value in outputs) + gradients


def backward_golden(*args, **kwargs):
    return _train(_fp64(args))


class _BackwardCuda:
    def __call__(
        self,
        input,
        hx,
        params,
        dy,
        dh_n,
        dc_n,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
        **kwargs,
    ):
        if input.device.type != "cuda":
            raise ValueError("The third-party reference must run on CUDA")
        args = (
            input,
            hx,
            params,
            dy,
            dh_n,
            dc_n,
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
        )
        return _train(args)


class VfLstmTrainTestSpec:
    golden = staticmethod(backward_golden)
    third_party = {"torch": _BackwardCuda}
    tolerance = {
        name: {"standard": "cross_check", "level": "L2"}
        for name in ("float32", "float16", "bfloat16")
    }


def aclnn_lstm_backward_golden(
    input, hx, params, dy, dh, dc, i, g, f, o, h, c, tanhc,
    batchSizesOptional=None, hasBias=True, numLayers=1, dropout=0.0,
    train=True, bidirectional=False, batchFirst=False, outputMask=None,
    dxOut=None, dhPrevOut=None, dcPrevOut=None, dparamsOut=None, **kwargs,
):
    """Ideal CPU FP64 gradients in the four public ACLNN output groups.

    Saved lists must come from the same forward inputs/configuration. This
    end-to-end oracle recomputes ideal forward values, as the existing VF
    golden does; it is not an oracle for arbitrary independently filled caches.
    No NPU cache is used as a numerical reference. The 950 narrow kernels also
    replay forward states internally, while public caches remain same-dtype.
    """
    if batchSizesOptional is not None or bidirectional or float(dropout) != 0.0 or not train:
        raise ValueError("ACLNN backward golden requires dense unidirectional train=True, dropout=0")
    if outputMask is not None and tuple(outputMask) != (True, True, True, True):
        raise ValueError("This test contract requests all four gradient groups")
    if len(hx) != 2 or int(numLayers) < 1:
        raise ValueError("Expected h0/c0 and positive numLayers")
    time = input.shape[1 if batchFirst else 0]
    batch = input.shape[0 if batchFirst else 1]
    hidden = hx[0].shape[-1]
    cache_shape = (time, batch, hidden)
    for name, values in zip(("i", "g", "f", "o", "h", "c", "tanhc"), (i, g, f, o, h, c, tanhc)):
        if values is None or len(values) != numLayers:
            raise ValueError(f"{name} must contain one saved tensor per layer")
        if any(tuple(t.shape) != cache_shape or t.dtype != input.dtype for t in values):
            raise ValueError(f"{name} must contain same-dtype time-first [T, B, H] tensors")
    output_shape = (batch, time, hidden) if batchFirst else (time, batch, hidden)
    dy = input.new_zeros(output_shape) if dy is None else dy
    dh = torch.zeros_like(hx[0]) if dh is None else dh
    dc = torch.zeros_like(hx[1]) if dc is None else dc
    args = (input, hx, params, dy, dh, dc, hasBias, numLayers,
            dropout, train, bidirectional, batchFirst)
    results = backward_golden(*args)
    # VF training returns y/h_n/c_n followed by dx/dh0/dc0/parameter gradients.
    return (results[3], results[4], results[5], list(results[6:]))


class AclnnLstmBackwardTestSpec:
    golden = staticmethod(aclnn_lstm_backward_golden)
