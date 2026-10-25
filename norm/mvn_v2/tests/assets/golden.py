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
from typing import ClassVar

import numpy as np

__spec__ = {"mvnv2": "MvnV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)


def _normalize_axes(axes, ndim):
    """Resolve axes exactly as the operator contract requires."""
    import torch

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
    import torch

    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _mvn_v2_torch(x, eps, axes, compute_dtype):
    """Compose MVNV2 from Torch reduction and elementwise operators."""
    import torch

    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be a non-negative finite value, got {eps}")
    x_tensor = _to_torch(x)
    if x_tensor.dim() != 4:
        raise ValueError(f"MVNV2 expects rank 4, got {x_tensor.dim()}")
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
    return torch.div(residual, denominator).to(output_dtype)


def _third_party_correctness_torch(x, eps, axes):
    """Independent Torch FP32 var_mean reference with small-value scaling."""
    import torch

    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be a non-negative finite value, got {eps}")
    x_tensor = _to_torch(x)
    if x_tensor.dim() != 4:
        raise ValueError(f"MVNV2 expects rank 4, got {x_tensor.dim()}")
    dims = _normalize_axes(axes, x_tensor.dim())
    if x_tensor.numel() == 0:
        return torch.empty_like(x_tensor)
    if not dims:
        return torch.zeros_like(x_tensor)

    x_compute = x_tensor.to(torch.float32)
    max_abs = torch.max(torch.abs(x_compute))
    one = torch.ones_like(max_abs)
    safe_abs = torch.maximum(
        max_abs, torch.full_like(max_abs, torch.finfo(torch.float32).tiny)
    )
    scaled = torch.minimum(
        torch.reciprocal(safe_abs), torch.full_like(max_abs, 2.0**126)
    )
    scale_factor = torch.where((max_abs > 0.0) & (max_abs < 2.0**-40), scaled, one)
    x_scaled = x_compute * scale_factor
    variance, mean = torch.var_mean(x_scaled, dim=dims, correction=0, keepdim=True)
    residual = x_scaled - mean
    denominator = torch.sqrt(variance) + float(eps) * scale_factor
    return (residual / denominator).to(x_tensor.dtype)


class MvnV2TestSpec:
    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        import torch

        del kwargs
        x_array = np.asarray(x)
        result = _mvn_v2_torch(x_array, eps, axes, torch.float64)
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """Correctness-only Torch reference; not a performance endpoint.

        TTK recreates this class inside every profiled invocation and provides no
        input-preparation hook. Consequently validation and dtype conversion must
        remain here for cross-check correctness. Performance acceptance uses the
        cast-free callable in tools/performance_reference.py instead.
        """

        def __init__(self, *, eps=1.0e-9, axes=None, **kwargs):
            del kwargs
            self.eps = eps
            self.axes = axes

        def __call__(self, x, **kwargs):
            del kwargs
            return [_third_party_correctness_torch(x, self.eps, self.axes)]

    third_party: ClassVar = {"torch": ThirdPartyImpl}
    tolerance: ClassVar = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
    }


def mvn_v2_onnx_golden(input_x, axes=None, **kwargs):
    """ONNX MeanVarianceNormalization semantics for semantic companion cases.

    TTK has no ONNX model route, so this remains unregistered. Real parser
    validation uses the bm -> ATC -> ACL model path.
    """
    import torch

    del kwargs
    x_tensor = _to_torch(input_x)
    if x_tensor.dim() != 4:
        raise ValueError(
            f"ONNX MeanVarianceNormalization expects rank 4 on the MVNV2 route, got {x_tensor.dim()}"
        )
    if axes is None:
        resolved_axes = _DEFAULT_AXES
    elif len(axes) == 0:
        resolved_axes = tuple(range(x_tensor.dim()))
    else:
        resolved_axes = _normalize_axes(axes, x_tensor.dim())
    output_dtype = x_tensor.dtype
    x_compute = x_tensor.to(torch.float64)
    mean = torch.mean(x_compute, dim=resolved_axes, keepdim=True)
    residual = torch.sub(x_compute, mean)
    variance = torch.mean(
        torch.mul(residual, residual), dim=resolved_axes, keepdim=True
    )
    result = torch.div(residual, torch.add(torch.sqrt(variance), 1.0e-9))
    return [result.to(output_dtype).detach().cpu().numpy()]
