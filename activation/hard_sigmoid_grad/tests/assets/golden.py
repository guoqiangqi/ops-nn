#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""HardSigmoidGrad 独立 Golden。

kernel/aclnn 路由：float64 开区间显式公式主参考（见 ops-nn PR #13155 定版）。
torch 路由：社区正向接口 torch.nn.functional.hardsigmoid，backward golden 走
TTK 内置 CPU forward+autograd 同构参考（用户层实现，规范禁用 aten 接口）。
浮点容差对齐测试标准（issue #95）：cross_check L1，third_party（torch）支撑
三方比对。
"""

import numpy as np
import torch

__spec__ = {
    "hard_sigmoid_grad": "HardSigmoidGradKernelSpec",
    "HardSigmoidGrad": "HardSigmoidGradKernelSpec",
    "aclnnHardsigmoidBackward": "HardSigmoidGradAclnnSpec",
    "torch.nn.functional.hardsigmoid": "HardSigmoidGradTorchSpec",
}

_DEFAULT_ALPHA = 1.0 / 6.0
_DEFAULT_BETA = 0.5

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _masked(grads, input_x, alpha, beta):
    """grads * alpha where 0 < alpha*input_x + beta < 1 (open interval, float64)."""
    alpha_d = np.float64(alpha)
    beta_d = np.float64(beta)
    x = np.asarray(input_x).astype(np.float64)
    grad = np.asarray(grads).astype(np.float64)
    inner = alpha_d * x + beta_d
    keep = (inner > 0.0) & (inner < 1.0)
    return np.where(keep, grad * alpha_d, 0.0)


def _to_np(t):
    """Normalize numpy / torch (CPU or NPU) input to a numpy ndarray."""
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    import torch

    if isinstance(t, torch.Tensor):
        # torch.Tensor.numpy() rejects bfloat16; widen on the device-agnostic path.
        return t.detach().to(torch.float32).cpu().numpy()
    return np.asarray(t)


def hard_sigmoid_grad_golden(
    grads, input_x, alpha=_DEFAULT_ALPHA, beta=_DEFAULT_BETA, **kwargs
):
    del kwargs
    import torch
    from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor

    is_torch = isinstance(grads, torch.Tensor)
    grad_t = grads if is_torch else numpy_to_torch_tensor(grads)
    x_t = (
        input_x if isinstance(input_x, torch.Tensor) else numpy_to_torch_tensor(input_x)
    )
    out_dtype = x_t.dtype
    y = _masked(
        grad_t.detach().to(torch.float32).cpu().numpy(),
        x_t.detach().to(torch.float32).cpu().numpy(),
        alpha,
        beta,
    )
    result = torch.from_numpy(y).to(out_dtype)
    return [result if is_torch else torch_to_numpy_tensor(result.detach().cpu())]


def aclnn_hard_sigmoid_grad_golden(gradOutput, self, out=None, **kwargs):
    del kwargs
    import torch

    out_dtype = torch.float32
    if isinstance(out, torch.Tensor):
        out_dtype = out.dtype
    elif out is not None:
        out_dtype = torch.from_numpy(np.asarray(out)).dtype
    y = _masked(_to_np(gradOutput), _to_np(self), _DEFAULT_ALPHA, _DEFAULT_BETA)
    result = torch.from_numpy(y).to(out_dtype)
    if out is not None:
        result = result.reshape(out.shape)
    return [result]


def _userlayer_backward(grad, x, alpha=_DEFAULT_ALPHA, beta=_DEFAULT_BETA):
    """User-layer backward: F.hardsigmoid + autograd, native dtype (no upcast).

    Non-default alpha/beta map through x' = 6*alpha*x + 6*(beta-0.5); the
    open interval 0 < alpha*x + beta < 1 equals x' in (-3, 3), and the chain
    rule yields grad * alpha * mask — the operator semantics element-wise.
    """
    import torch
    import torch.nn.functional as F

    alpha = float(alpha)
    beta = float(beta)
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if not x.is_floating_point():
        return torch.zeros_like(x)
    x_t = x.detach().clone().requires_grad_(True)
    if not torch.is_tensor(grad) and grad is not None:
        grad = torch.as_tensor(grad)
    transformed_x = torch.add(torch.mul(x_t, 6.0 * alpha), 6.0 * (beta - 0.5))
    out = F.hardsigmoid(transformed_x)
    if grad is None or grad.shape != out.shape:
        seed = torch.ones_like(out)
    else:
        seed = grad.detach().to(out.dtype).to(out.device)
    (grad_x,) = torch.autograd.grad(out, x_t, grad_outputs=seed)
    return grad_x


class _TorchHardSigmoidGrad:
    # bind_params never injects a "self"-named entry into kwargs: declare both
    # aclnn (gradOutput/self) and kernel (grads/input_x) parameter names.
    def __init__(self, *, alpha=_DEFAULT_ALPHA, beta=_DEFAULT_BETA):
        self.alpha = alpha
        self.beta = beta

    def __call__(instance, gradOutput=None, self=None, *args, **kwargs):
        grad = kwargs.get("grads")
        if grad is None:
            grad = kwargs.get("grad_output")
        if grad is None:
            grad = gradOutput
        x = kwargs.get("input_x")
        if x is None:
            x = kwargs.get("input")
        if x is None:
            x = self
        return [_userlayer_backward(grad, x, instance.alpha, instance.beta)]


class _HardSigmoidGradGraph(torch.nn.Module):
    def __init__(self, alpha=_DEFAULT_ALPHA, beta=_DEFAULT_BETA, **kwargs):
        super().__init__()
        del kwargs
        self.alpha = float(alpha)
        self.beta = float(beta)

    def forward(self, grad_output, source):
        out_dtype = source.dtype if isinstance(source, torch.Tensor) else torch.float32
        y = _masked(_to_np(grad_output), _to_np(source), self.alpha, self.beta)
        return torch.from_numpy(y).to(out_dtype)


class HardSigmoidGradKernelSpec:
    golden = staticmethod(hard_sigmoid_grad_golden)
    third_party = {"torch": _TorchHardSigmoidGrad}
    tolerance = _TOLERANCE


class HardSigmoidGradAclnnSpec:
    golden = staticmethod(aclnn_hard_sigmoid_grad_golden)
    third_party = {"torch": _TorchHardSigmoidGrad}
    tolerance = _TOLERANCE


class HardSigmoidGradTorchSpec:
    # No plugin golden: backward golden uses TTK's built-in CPU autograd path.
    third_party = {"torch": _TorchHardSigmoidGrad}
    torch_graph = _HardSigmoidGradGraph
    tolerance = _TOLERANCE
