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

import torch

__spec__ = {"mvnv2": "MvnV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)
_MIN_NORMAL_F32 = torch.finfo(torch.float32).tiny


def _normalize_axes(axes, ndim):
    """Resolve axes exactly as the operator contract requires."""
    if axes is None or (isinstance(axes, (list, tuple)) and len(axes) == 0):
        axes = _DEFAULT_AXES
    elif isinstance(axes, torch.Tensor):
        axes = axes.detach().cpu().reshape(-1).tolist()
    elif not isinstance(axes, (list, tuple)):
        axes = [int(axes)]

    resolved = set()
    for axis in axes:
        axis = int(axis)
        if axis < 0:
            axis += ndim
        if 0 <= axis < ndim:
            resolved.add(axis)
    return tuple(sorted(resolved))


def _to_torch(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _mvn_v2_torch(x, eps, axes, compute_dtype):
    """Compose MVNV2 from Torch reduction and elementwise operators."""
    x_tensor = _to_torch(x)
    output_dtype = x_tensor.dtype
    x_compute = x_tensor.to(compute_dtype)
    resolved_axes = _normalize_axes(axes, x_tensor.dim())
    if not resolved_axes:
        return torch.zeros_like(x_tensor)

    mean = torch.mean(x_compute, dim=resolved_axes, keepdim=True)
    residual = torch.sub(x_compute, mean)
    variance = torch.mean(
        torch.mul(residual, residual), dim=resolved_axes, keepdim=True
    )
    denominator = torch.add(torch.sqrt(variance), float(eps))
    denominator = torch.maximum(
        denominator,
        torch.tensor(_MIN_NORMAL_F32, dtype=compute_dtype, device=x_tensor.device),
    )
    return torch.div(residual, denominator).to(output_dtype)


def _customize_inputs(x, **kwargs):
    """Inject deterministic element-level values for dedicated ST cases."""
    name = str(kwargs.get("testcase_name", ""))
    tensor = _to_torch(x).clone()
    if name == "ttk_l1_fp32_tailr2_extreme":
        pairs = tensor.to(torch.float32).reshape(-1, 2)
        pairs[:, 0] = torch.finfo(torch.float32).max
        pairs[:, 1] = -torch.finfo(torch.float32).max
        return (pairs.reshape(tensor.shape).contiguous(),)
    if name == "ttk_l1_fp32_tailr2_subnormal":
        pairs = tensor.to(torch.float32).reshape(-1, 2)
        zero = torch.tensor(0.0, dtype=torch.float32, device=tensor.device)
        one = torch.tensor(1.0, dtype=torch.float32, device=tensor.device)
        pairs[:, 0] = torch.nextafter(zero, one)
        pairs[:, 1] = zero
        return (pairs.reshape(tensor.shape).contiguous(),)
    if name == "ttk_l1_fp32_subnormal_window":
        flat = tensor.to(torch.float32).reshape(-1)
        flat[0] = 1.2e-19
        flat[1] = 1.4e-19
        return (flat.reshape(tensor.shape).contiguous(),)
    if name == "ttk_l1_fp32_trailinga_underflow":
        result = tensor.to(torch.float32)
        row_delta = torch.linspace(
            -7.5e-27,
            7.5e-27,
            result.shape[1],
            dtype=torch.float32,
            device=tensor.device,
        )
        result[...] = 1.0e-25 + row_delta[None, :, None]
        return (result.contiguous(),)
    if name == "ttk_l1_fp32_meanlow_post":
        result = tensor.to(torch.float32)
        row_delta = torch.linspace(
            -1.0e-2, 1.0e-2, result.shape[0], dtype=torch.float32, device=tensor.device
        )
        result[...] = 1000.0 + row_delta[:, None]
        return (result.contiguous(),)
    if not name.startswith("infnan_") or tensor.numel() == 0:
        return (tensor,)

    flat = tensor.reshape(-1)
    specials = torch.tensor(
        [torch.nan, torch.inf, -torch.inf, 0.0, -0.0],
        dtype=tensor.dtype,
        device=tensor.device,
    )
    count = min(flat.numel(), specials.numel())
    flat[:count] = specials[:count]
    return (flat.reshape(tensor.shape).contiguous(),)


class MvnV2TestSpec:
    customize_inputs = staticmethod(_customize_inputs)

    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        del kwargs
        return [_mvn_v2_torch(x, eps, axes, torch.float64)]

    class ThirdPartyImpl:
        """Torch FP32 composition matching framework reduction precision."""

        def __init__(self, *, eps=1.0e-9, axes=None, **kwargs):
            del kwargs
            self.eps = eps
            self.axes = axes

        def __call__(self, x, **kwargs):
            del kwargs
            return [_mvn_v2_torch(x, self.eps, self.axes, torch.float32)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
