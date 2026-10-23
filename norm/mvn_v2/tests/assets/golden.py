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

import numpy as np

__spec__ = {"mvnv2": "MvnV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)

# Same divisor floor the kernel applies (float32 minimum normal), so the degenerate
# var == 0 && eps == 0 case resolves identically on both sides.
_MIN_NORMAL_F32 = 1.1754943508222875e-38


def _normalize_axes(axes, ndim):
    """Resolve reduction axes to a sorted, de-duplicated, in-range list."""
    if axes is None:
        axes = _DEFAULT_AXES
    elif isinstance(axes, (list, tuple)) and len(axes) == 0:
        # An explicitly empty list falls back to the default axes, matching the
        # ascend910b/TBE baseline (`if not axis: axis = [0, 2, 3]`).
        axes = _DEFAULT_AXES
    elif not isinstance(axes, (list, tuple)):
        try:
            axes = _DEFAULT_AXES if np.isnan(axes) else [int(axes)]
        except (TypeError, ValueError):
            axes = _DEFAULT_AXES

    resolved = set()
    for axis in axes:
        try:
            axis = int(axis)
        except (TypeError, ValueError):
            continue
        if axis < 0:
            axis += ndim
        if 0 <= axis < ndim:
            resolved.add(axis)
    return sorted(resolved)


def mvn_v2_golden(x, eps, axes):
    """MVNV2 golden: y = (x - mean) / (sqrt(var) + eps)

    Computed in float64 with NumPy only. TTK kernel-mode workers preload
    numpy/torch/tbe/te, and importing TensorFlow after them crashes the worker,
    so the reference must stay framework free.

    Args:
        x: input tensor (numpy array or any array-like), 1-D to 8-D ND
        eps: numerical stability constant, added to std (not var). The operator
            contract requires eps >= 0 and tiling rejects negative values, so no
            reference value is defined for eps < 0; this function still evaluates
            the formula so that exception cases surface the tiling rejection
            instead of a golden generation error.
        axes: reduction axes (list of int), default [0, 2, 3]

    Returns:
        y: output ndarray, same shape and dtype as x
    """
    x_np = np.asarray(x)
    axes = _normalize_axes(axes, x_np.ndim)

    if not axes:
        return np.zeros_like(x_np)

    return _mvn_v2_numpy(x_np, eps, tuple(axes), x_np.dtype, np.float64)


def _mvn_v2_numpy(x_np, eps, axes, orig_np_dtype, compute_np_dtype):
    x_compute = x_np.astype(compute_np_dtype)
    mean = x_compute.mean(axis=axes, keepdims=True)
    var = ((x_compute - mean) ** 2).mean(axis=axes, keepdims=True)
    denom = np.sqrt(var) + compute_np_dtype(eps)
    # var == 0 with eps == 0 leaves a 0/0. The residual is also 0 in that case, so the
    # degenerate result is defined as 0, matching the kernel's divisor floor.
    denom = np.where(denom == 0, compute_np_dtype(_MIN_NORMAL_F32), denom)
    y_compute = (x_compute - mean) / denom
    return y_compute.astype(orig_np_dtype)


def _customize_inputs(x, **kwargs):
    """Inject deterministic element-level special values for dedicated ST cases."""
    name = str(kwargs.get("testcase_name", ""))
    if name == "ttk_l1_fp32_tailr2_extreme":
        arr = np.asarray(x, dtype=np.float32).copy().reshape(-1, 2)
        arr[:, 0] = np.finfo(np.float32).max
        arr[:, 1] = -np.finfo(np.float32).max
        return (np.ascontiguousarray(arr.reshape(np.asarray(x).shape)),)
    if name == "ttk_l1_fp32_tailr2_subnormal":
        arr = np.asarray(x, dtype=np.float32).copy().reshape(-1, 2)
        arr[:, 0] = np.nextafter(np.float32(0), np.float32(1))
        arr[:, 1] = np.float32(0)
        return (np.ascontiguousarray(arr.reshape(np.asarray(x).shape)),)
    if name == "ttk_l1_fp32_subnormal_window":
        arr = np.asarray(x, dtype=np.float32).copy().reshape(-1)
        arr[0] = np.float32(1.2e-19)
        arr[1] = np.float32(1.4e-19)
        return (np.ascontiguousarray(arr.reshape(np.asarray(x).shape)),)
    if name == "ttk_l1_fp32_trailinga_underflow":
        arr = np.asarray(x, dtype=np.float32).copy()
        row_delta = np.linspace(-7.5e-27, 7.5e-27, arr.shape[1], dtype=np.float32)
        arr[...] = np.float32(1.0e-25) + row_delta[None, :, None]
        return (np.ascontiguousarray(arr),)
    if name == "ttk_l1_fp32_meanlow_post":
        arr = np.asarray(x, dtype=np.float32).copy()
        row_delta = np.linspace(-1.0e-2, 1.0e-2, arr.shape[0], dtype=np.float32)
        arr[...] = np.float32(1000.0) + row_delta[:, None]
        return (np.ascontiguousarray(arr),)
    if not name.startswith("infnan_"):
        return (x,)
    arr = np.asarray(x)
    if arr.size == 0:
        return (x,)
    flat = arr.reshape(-1).copy()
    specials = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0], dtype=flat.dtype)
    count = min(flat.size, specials.size)
    flat[:count] = specials[:count]
    return (np.ascontiguousarray(flat).reshape(arr.shape),)


def mvn_v2_tensorflow(x, eps=1.0e-9, axes=None, **kwargs):
    del kwargs
    return [mvn_v2_golden(x, eps, axes)]


class MvnV2TestSpec:
    customize_inputs = staticmethod(_customize_inputs)

    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        del kwargs
        return [mvn_v2_golden(x, eps, axes)]

    # mix_tolerance (rtol + atol + matched_ratio) is declared instead of stat_rel_err because a
    # normalized output always contains near-zero elements, where a pure relative maximum is
    # dominated by fp32/fp16 rounding noise. The parameters come from the TTK table
    # (float16 rtol=atol=2**-9, float32 rtol=2**-10 atol=2**-16, required_matched_ratio=0.99);
    # declaring them here would override that table. Do not add "threshold": it is
    # stat_rel_err-only and mix_tolerance rejects it.
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
