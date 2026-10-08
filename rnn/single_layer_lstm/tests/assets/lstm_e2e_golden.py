# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK LSTM forward: CPU FP64 golden and same-dtype CUDA reference."""

import contextlib
import warnings

import torch

__spec__ = {
    "aclnnLSTM": "AclnnLstmTestSpec",
    "npu_vf_testkits.lstm": "VfLstmTestSpec"
}


def _wide(value):
    return value.detach().to(device="cpu", dtype=torch.float64)


def _fp64(args):
    x, hx, params, *attributes = args
    return (_wide(x), [_wide(t) for t in hx], [_wide(t) for t in params], *attributes)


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


def forward_golden(*args, **kwargs):
    return _forward(_fp64(args))


class _ForwardCuda:
    def __call__(
        self,
        input,
        hx,
        params,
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
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
        )
        with _backend(args):
            return _forward(args)


class VfLstmTestSpec:
    golden = staticmethod(forward_golden)
    third_party = {"torch": _ForwardCuda}
    tolerance = {
        name: {"standard": "cross_check", "level": "L2"}
        for name in ("float32", "float16", "bfloat16")
    }


def aclnn_lstm_golden(
    input, params, hx, batchSizes=None, hasBias=True, numLayers=1,
    dropout=0.0, train=True, bidirectional=False, batchFirst=False,
    output=None, hy=None, cy=None, iOut=None, jOut=None, fOut=None,
    oOut=None, hOut=None, cOut=None, tanhCOut=None, **kwargs,
):
    """CPU FP64 oracle in aclnnLSTMGetWorkspaceSize argument/output order.

    Dense, unidirectional 950 contract. Output buffers are placeholders, not
    reference inputs. Saved lists always use [T, B, H], even for batchFirst.
    Keep ideal FP64 results: the harness applies declared-dtype scoring.
    """
    if batchSizes is not None or bidirectional or float(dropout) != 0.0:
        raise ValueError("ACLNN golden requires dense unidirectional dropout=0")
    if int(numLayers) < 1 or len(hx) != 2:
        raise ValueError("Expected positive numLayers and h0/c0")
    stride = 4 if hasBias else 2
    if len(params) != stride * numLayers:
        raise ValueError("params must contain each layer's w_ih/w_hh and optional biases")
    x = _wide(input)
    if x.ndim != 3:
        raise ValueError("input must have rank three")
    if batchFirst:
        x = x.transpose(0, 1)
    time, batch, _ = x.shape
    if time == 0:
        raise ValueError("T must be positive")
    h0, c0 = map(_wide, hx)
    if h0.ndim != 3 or tuple(c0.shape) != tuple(h0.shape):
        raise ValueError("h0/c0 must share [numLayers, B, H]")
    hidden = h0.shape[-1]
    if tuple(h0.shape) != (numLayers, batch, hidden):
        raise ValueError("h0/c0 must share [numLayers, B, H]")
    saved = [[] for _ in range(7)]  # i, j, f, o, h, c, tanh(c)
    final_h, final_c = [], []
    for layer in range(numLayers):
        p = [_wide(t) for t in params[layer * stride:(layer + 1) * stride]]
        w_ih, w_hh = p[:2]
        if tuple(w_ih.shape) != (4 * hidden, x.shape[-1]) or tuple(w_hh.shape) != (4 * hidden, hidden):
            raise ValueError("Invalid layer weight shape")
        bias = torch.zeros(4 * hidden, dtype=torch.float64)
        if hasBias:
            if any(tuple(t.shape) != (4 * hidden,) for t in p[2:]):
                raise ValueError("Invalid bias shape")
            bias = p[2] + p[3]
        prev_h, prev_c = h0[layer], c0[layer]
        planes = [[] for _ in range(7)]
        for step in range(time):
            gi, gf, gj, go = (x[step] @ w_ih.T + prev_h @ w_hh.T + bias).chunk(4, -1)
            gi, gf, gj, go = gi.sigmoid(), gf.sigmoid(), gj.tanh(), go.sigmoid()
            prev_c = gf * prev_c + gi * gj
            tanhc = prev_c.tanh()
            prev_h = go * tanhc
            for plane, value in zip(planes, (gi, gj, gf, go, prev_h, prev_c, tanhc)):
                plane.append(value)
        x = torch.stack(planes[4])
        final_h.append(prev_h)
        final_c.append(prev_c)
        if train:
            for target, plane in zip(saved, planes):
                target.append(torch.stack(plane))
    y = x.transpose(0, 1) if batchFirst else x
    return (y, torch.stack(final_h), torch.stack(final_c), *saved)


class AclnnLstmTestSpec:
    golden = staticmethod(aclnn_lstm_golden)
