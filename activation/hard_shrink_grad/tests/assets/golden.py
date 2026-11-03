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
"""TestSpec definitions for HardShrinkGrad on GEIR/Kernel, ACLNN, and Torch paths."""

import numpy

__spec__ = {
    "hard_shrink_grad": "HardShrinkGradKernelTestSpec",
    "HardShrinkGrad": "HardShrinkGradKernelTestSpec",
    "aclnnHardshrinkBackward": "AclnnHardshrinkBackwardTestSpec",
    "torch.ops.aten.hardshrink_backward": "TorchHardshrinkBackwardTestSpec",
}

_TOLERANCE = {
    "float16": {"standard": "binary_equal", "level": "L2"},
    "float32": {"standard": "binary_equal", "level": "L2"},
    "bfloat16": {"standard": "binary_equal", "level": "L2"},
}


def _np_to_torch(arr):
    """numpy array to torch tensor, bit-exact for bfloat16 storage.

    bfloat16 has no native numpy dtype on the container side, so the 16-bit
    pattern is reinterpreted through an int16 view (same itemsize).
    """
    import torch

    if "bfloat16" in arr.dtype.name:
        return torch.from_numpy(arr.view(numpy.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _torch_to_np(t, like):
    """torch tensor to numpy array, bit-exact for bfloat16 storage.

    ``like`` supplies the original container dtype (including the
    bfloat16 extension dtype) for the 16-bit reinterpretation.
    """
    import torch

    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().view(like.dtype)
    return t.numpy()


def _hardshrink_grad_torch(grad, self, lambd):
    """ACLNN/Torch golden core on torch tensors.

    The dead-zone mask ``|self| <= lambd`` follows the implementation Cast
    chain: both operands are compared in the promoted dtype of the two
    inputs, and a bfloat16 compute path widens to float32 (a bfloat16 value
    equals its float32 image, so widening cannot flip a comparison).  The
    threshold follows the f32 attribute -> domain cast of the device path
    (double rounding for fp16 is intentional and matches the kernel's
    static_cast of the float32 attribute).  ``lambd`` is compared
    verbatim: a negative ``lambd`` makes the dead-zone comparison always
    false, so every gradient passes through (including at ±0).  NaN never
    satisfies the comparison, so a NaN self keeps its gradient value
    (passthrough).
    """
    import torch

    lam = float(lambd)
    domain = torch.promote_types(grad.dtype, self.dtype)
    if domain == torch.bfloat16:
        threshold = torch.tensor(lam, dtype=torch.float32).item()
        mask = self.to(torch.float32).abs() <= threshold
    else:
        threshold = torch.tensor(lam, dtype=torch.float32).to(domain).item()
        mask = self.to(domain).abs() <= threshold
    return torch.where(mask, torch.zeros_like(grad), grad)


def hard_shrink_grad_golden(grad_out, self, lambd=0.5, **kwargs):
    """Kernel/GEIR golden: numpy arrays in, numpy array out.

    ``lambd`` defaults to 0.5 because testcases may omit the attribute
    (operator default 0.5, same as PyTorch).  The reference is composed of
    torch ops (``abs``/``<=``/``where``); numpy arrays only bridge the
    container boundary.  With the same-dtype inputs of the kernel-path
    contract the promoted domain equals the input dtype and reproduces the
    kernel compute domain: fp16 compares in fp16, bfloat16 widens to
    float32, fp32 compares natively.  Inputs with broadcastable shapes
    combine per numpy broadcast rules.
    """
    del kwargs
    grad_t = _np_to_torch(grad_out)
    self_t = _np_to_torch(self)
    result = _hardshrink_grad_torch(grad_t, self_t, lambd)
    return [_torch_to_np(result, grad_out)]


def aclnn_hardshrink_backward_golden(
    gradOutput, self, lambd=0.5, gradInput=None, **kwargs
):
    """Parameters follow ``aclnnHardshrinkBackwardGetWorkspaceSize``."""

    del kwargs
    result = _hardshrink_grad_torch(gradOutput, self, lambd)
    if gradInput is not None:
        result = result.reshape(gradInput.shape).to(gradInput.dtype)
    return [result]


class HardshrinkBackwardCompose:
    """Third-party reference: hardshrink_backward as a torch composition.

    ``torch.ops.aten.hardshrink_backward`` diverges from this operator's
    public semantics on one boundary class: a bfloat16 threshold
    comparison rounds into the bfloat16 domain (the device widens
    operands to float32 and compares there); both implementations agree
    that a negative ``lambd`` passes gradients through.  The reference is
    therefore composed of primitive torch ops with the documented
    semantics.  The schema input named ``self``
    collides with the instance slot, so it arrives positionally via
    ``*args``; the remaining tensors arrive by name (``gradOutput`` /
    ``gradients`` / ``grad_out`` depending on the invoking path).
    """

    def __init__(self, lambd=0.5, **kwargs):
        self.lambd = lambd

    def __call__(self, *args, **kwargs):
        grad = kwargs.get("gradOutput", kwargs.get("gradients", kwargs.get("grad_out")))
        x = kwargs.get("self", kwargs.get("features"))
        if x is None and args:
            x = args[0]
        return [_hardshrink_grad_torch(grad, x, self.lambd)]


_THIRD_PARTY = {"torch": HardshrinkBackwardCompose}


class HardShrinkGradKernelTestSpec:
    """Shared GEIR/Kernel spec registered by CSV ``op_name``."""

    golden = staticmethod(hard_shrink_grad_golden)
    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnHardshrinkBackwardTestSpec:
    """ACLNN spec registered by CSV ``api_name``."""

    golden = staticmethod(aclnn_hardshrink_backward_golden)
    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchHardshrinkBackwardTestSpec:
    """Shared Torch Single/Graph spec registered by CSV ``api_name``."""

    def golden(grad_out, self, lambd=0.5, **kwargs):
        del kwargs
        return [_hardshrink_grad_torch(grad_out, self, lambd)]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE
