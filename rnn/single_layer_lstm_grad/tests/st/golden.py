# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK VF-shaped LSTM reference: CPU FP64 golden and same-dtype CUDA comparison."""
"""TTK LSTM backward: CPU FP64 golden and same-dtype CUDA reference."""

import contextlib
import os
import warnings

import torch

__spec__ = {"npu_vf_testkits.lstm_train": "VfLstmTrainTestSpec"}


_DTYPES = {str(dtype).removeprefix("torch."): dtype
           for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


def _seed_dtype(metadata):
    value = metadata.get("grad_seed_dtype")
    if value is None and metadata.get("tensor_dtypes"):
        value = metadata["tensor_dtypes"][0]
    if value is None:
        value = os.environ.get("NPU_VF_TESTKITS_SEED_DTYPE")
    name = str(value).removeprefix("torch.")
    if name not in _DTYPES:
        raise ValueError("Backward reference requires the row's declared grad_seed_dtype or tensor_dtypes")
    return _DTYPES[name]


def _fp64(args):
    x, hx, params, *attributes = args
    wide = lambda value: value.detach().to(device="cpu", dtype=torch.float64)
    return (wide(x), [wide(t) for t in hx], [wide(t) for t in params], *attributes)


def _backend(args):
    # CUDA ATen accepts H=0; cuDNN rejects it. Do not change device, dtype or TF32 policy.
    if args[0].device.type == "cuda" and args[1][0].shape[-1] == 0:
        warnings.warn("H=0 reference uses CUDA ATen with cuDNN disabled", RuntimeWarning, stacklevel=2)
        return torch.backends.cudnn.flags(
            enabled=False, benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=torch.backends.cudnn.allow_tf32)
    return contextlib.nullcontext()


def _forward(args):
    if len(args) != 9:
        raise ValueError("Expected the nine arguments of aten::lstm.input")
    if float(args[5]) != 0.0:
        raise ValueError("Cross-backend dropout masks are not synchronized; dropout must be zero")
    return tuple(torch._VF.lstm(*args))


def _train(args, storage):
    x, hx, params, *attributes = args
    leaf = lambda value: value.detach().clone().requires_grad_(True)
    leaves = [leaf(x), *(leaf(t) for t in hx), *(leaf(t) for t in params)]
    call = (leaves[0], leaves[1:3], leaves[3:], *attributes)
    with torch.enable_grad(), _backend(call):
        outputs = _forward(call)
        if not any(value.requires_grad for value in outputs):
            raise RuntimeError("Reference returned no autograd graph")
        seeds = []
        for value, phase in zip(outputs, (0.0, 1.3, 2.6)):
            ramp = torch.arange(value.numel(), dtype=torch.float64, device="cpu")
            ramp.mul_(0.017).add_(phase).cos_()
            seeds.append(ramp.to(storage).to(device=value.device, dtype=value.dtype).reshape(value.shape))
        gradients = torch.autograd.grad(outputs, leaves, grad_outputs=seeds)
    return tuple(value.detach() for value in outputs) + gradients


def backward_golden(*args, **kwargs):
    return _train(_fp64(args), _seed_dtype(kwargs))


class _BackwardCuda:
    def __call__(self, *args, **kwargs):
        if args[0].device.type != "cuda":
            raise ValueError("The third-party reference must run on CUDA")
        return _train(args, _seed_dtype(kwargs))


class VfLstmTrainTestSpec:
    golden = staticmethod(backward_golden)
    third_party = {"torch": _BackwardCuda}
    tolerance = {name: {"standard": "cross_check", "level": "L2"}
                 for name in ("float32", "float16", "bfloat16")}
