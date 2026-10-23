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

import math

import numpy as np
import torch

__spec__ = {"mvnv2": "MvnV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)
_MIN_NORMAL_F32 = torch.finfo(torch.float32).tiny


def _normalize_axes(axes, ndim):
    """Resolve axes exactly as the operator contract requires."""
    if axes is None:
        return tuple(axis for axis in _DEFAULT_AXES if axis < ndim)
    elif isinstance(axes, torch.Tensor):
        axes = axes.detach().cpu().reshape(-1).tolist()
    elif isinstance(axes, np.ndarray):
        axes = axes.reshape(-1).tolist()
    elif not isinstance(axes, (list, tuple)):
        axes = [int(axes)]

    if len(axes) == 0:
        return tuple(axis for axis in _DEFAULT_AXES if axis < ndim)

    resolved = set()
    for axis in axes:
        axis = int(axis)
        if axis < 0:
            axis += ndim
        if not 0 <= axis < ndim:
            raise ValueError(f"axis {axis} is out of range for rank {ndim}")
        resolved.add(axis)
    return tuple(sorted(resolved))


def _to_torch(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _mvn_v2_torch(x, eps, axes, compute_dtype):
    """Compose MVNV2 from Torch reduction and elementwise operators."""
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be a non-negative finite value, got {eps}")
    x_tensor = _to_torch(x)
    if not 1 <= x_tensor.dim() <= 8:
        raise ValueError(f"MVNV2 expects rank in [1, 8], got {x_tensor.dim()}")
    resolved_axes = _normalize_axes(axes, x_tensor.dim())
    if x_tensor.numel() == 0:
        return torch.empty_like(x_tensor)
    output_dtype = x_tensor.dtype
    x_compute = x_tensor.to(compute_dtype)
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


def _third_party_torch(x, eps, axes):
    """Independent Torch FP32 reference based on var_mean."""
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be a non-negative finite value, got {eps}")
    x_tensor = _to_torch(x)
    if not 1 <= x_tensor.dim() <= 8:
        raise ValueError(f"MVNV2 expects rank in [1, 8], got {x_tensor.dim()}")
    dims = _normalize_axes(axes, x_tensor.dim())
    if x_tensor.numel() == 0:
        return torch.empty_like(x_tensor)
    if not dims:
        return torch.zeros_like(x_tensor)

    x_compute = x_tensor.to(torch.float32)
    variance, mean = torch.var_mean(x_compute, dim=dims, correction=0, keepdim=True)
    residual = x_compute - mean
    denominator = torch.sqrt(variance) + float(eps)
    denominator = torch.clamp_min(denominator, _MIN_NORMAL_F32)
    return (residual / denominator).to(x_tensor.dtype)


class MvnV2TestSpec:
    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        name = str(kwargs.get("testcase_name", ""))
        if name.startswith(("mvnv2_l2_", "mvnv2_geir_l2_")):
            return [None]
        x_array = np.asarray(x)
        result = _mvn_v2_torch(x_array, eps, axes, torch.float64)
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """Torch FP32 composition matching framework reduction precision."""

        def __init__(self, *, eps=1.0e-9, axes=None, **kwargs):
            del kwargs
            self.eps = eps
            self.axes = axes

        def __call__(self, x, **kwargs):
            del kwargs
            return [_third_party_torch(x, self.eps, self.axes)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
