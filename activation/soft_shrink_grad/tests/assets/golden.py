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

"""SoftShrinkGrad 独立 Golden：Kernel、ACLNN、Torch。

The operator computes the softshrink backward gradient:
``y = gradOutput`` when ``|self| > lambd`` else ``0``, with NaN positions
passing ``gradOutput`` through (aligned with PyTorch ATen semantics).

Reference oracle: the user-layer ``torch.nn.functional.softshrink`` autograd
backward. Customers call the torch functional API, not the internal aten op;
its registered derivative is exactly this gradient, so the reference is
computed through the same user-layer path the delivery exposes.
"""

import torch

__spec__ = {
    "soft_shrink_grad": "SoftShrinkGradKernelSpec",
    "aclnnSoftshrinkBackward": "AclnnSoftshrinkBackwardSpec",
    "torch.nn.functional.softshrink": "TorchSoftshrinkSpec",
}


_L2 = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
}


def _softshrink_input_grad(grad_output, x, lambd=0.5):
    """Compute the input gradient through the user-layer torch API.

    ``torch.nn.functional.softshrink`` is the customer-facing entry whose
    autograd backward reaches this operator; TTK's scalar tensor is adapted
    before the call. Inputs are promoted to the common dtype so mixed-dtype
    rows keep the reference behavior of the underlying ATen kernel.
    """

    common = torch.promote_types(grad_output.dtype, x.dtype)
    # Third-party collectors and graph runners may invoke this reference under
    # an ambient no_grad context; the autograd path needs explicit recording.
    with torch.enable_grad():
        leaf = x.detach().to(common).requires_grad_(True)
        output = torch.nn.functional.softshrink(leaf, lambd=float(lambd))
        return torch.autograd.grad(
            output, leaf, grad_outputs=grad_output.detach().to(common)
        )[0]


def soft_shrink_grad_golden(input_grad, input_x, lambd=0.5, **kwargs):
    """Kernel/GEIR golden：参数名/顺序跟随 soft_shrink_grad def.cpp 的输入。"""

    del kwargs
    return [_softshrink_input_grad(input_grad, input_x, lambd)]


def aclnn_softshrink_backward_golden(
    gradOutput, self, lambd=0.5, gradInput=None, **kwargs
):
    """Parameters follow ``aclnnSoftshrinkBackwardGetWorkspaceSize``."""

    del kwargs
    result = _softshrink_input_grad(gradOutput, self, lambd)
    if gradInput is not None:
        result = result.reshape(gradInput.shape).to(gradInput.dtype)
    return [result]


class SoftShrinkGradGraph(torch.nn.Module):
    """Graph module composing the user-layer softshrink backward path."""

    def forward(self, grad_out, x, lambd=0.5):
        return _softshrink_input_grad(grad_out, x, lambd)


class SoftShrinkGradKernelThirdParty:
    """third_party (Kernel/GEIR): parameter names match soft_shrink_grad def.cpp
    (input_grad / input_x / lambd)."""

    def __call__(self, input_grad, input_x, lambd=0.5, **kwargs):
        del kwargs
        return [_softshrink_input_grad(input_grad, input_x, lambd)]


class SoftShrinkGradAclnnThirdParty:
    """third_party (ACLNN): parameter names match aclnnSoftshrinkBackward's
    header (gradOutput / self / lambd). ``self`` is declared as an explicit
    parameter: on a bound ``__call__`` the framework binds the pool entry named
    ``self`` by parameter name (aten-style reserved-name handling)."""

    def __call__(instance, gradOutput, self=None, lambd=0.5, **kwargs):
        del kwargs
        return [_softshrink_input_grad(gradOutput, self, lambd)]


class SoftShrinkGradTorchThirdParty:
    """third_party (E2E): parameter names match the aten schema
    (grad_output / self / lambd); ``self`` is declared as an explicit
    parameter, bound by name like the ACLNN adapter."""

    def __call__(instance, grad_output, self=None, lambd=0.5, **kwargs):
        del kwargs
        return [_softshrink_input_grad(grad_output, self, lambd)]


class SoftShrinkGradKernelSpec:
    """Shared GEIR/Kernel spec registered by CSV ``op_name``."""

    golden = staticmethod(soft_shrink_grad_golden)
    third_party = {"torch": SoftShrinkGradKernelThirdParty}
    tolerance = _L2


class AclnnSoftshrinkBackwardSpec:
    """ACLNN spec registered by CSV ``api_name``."""

    golden = staticmethod(aclnn_softshrink_backward_golden)
    third_party = {"torch": SoftShrinkGradAclnnThirdParty}
    tolerance = _L2


class TorchSoftshrinkSpec:
    """Shared Torch Single/Graph spec registered by CSV ``api_name``.

    The registration key is the user-layer ``torch.nn.functional.softshrink``:
    customers reach this operator through its autograd backward, so the E2E
    identity and the reference are expressed at the torch functional API
    layer, not the internal ``aten::softshrink_backward`` op.
    """

    def golden(grad_out, x, lambd=0.5, **kwargs):
        del kwargs
        return [_softshrink_input_grad(grad_out, x, lambd)]

    third_party = {"torch": SoftShrinkGradTorchThirdParty}
    torch_graph = SoftShrinkGradGraph
    tolerance = _L2
