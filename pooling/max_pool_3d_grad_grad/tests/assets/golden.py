#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


__golden__ = {
    "kernel": {"max_pool_3d_grad_grad": "max_pool_3d_grad_grad_golden"},
}


def _parse_spatial(values, name):
    values = tuple(int(v) for v in values)
    if len(values) == 1:
        out = (values[0],) * 3
    elif len(values) == 3:
        out = values
    elif len(values) == 5:
        if values[0] != 1 or values[4] != 1:
            raise ValueError(f"{name} must not pool N/C axes")
        out = values[1:4]
    else:
        raise ValueError(f"{name} length must be 1, 3 or 5")
    if any(v <= 0 for v in out):
        raise ValueError(f"{name} spatial values must be positive")
    return out


def max_pool_3d_grad_grad_golden(
    orig_x, orig_y, grads, *, ksize, strides, pads, data_format="NDHWC", **kwargs
):
    """Golden function for max_pool_3d_grad_grad.

    Parameters follow the SE section 6 REG_OP prototype without output ``y``:
    ``orig_x``, ``orig_y``, ``grads``, then keyword-only attributes
    ``ksize``, ``strides``, ``pads`` and ``data_format``. All Tensor inputs are
    ``numpy.ndarray`` objects in logical NDHWC order.

    Args:
        **kwargs: TTK metadata including input/output dtypes, original shapes,
            formats, original formats, SoC versions and testcase name.

    Returns:
        numpy.ndarray: FP16 ``y`` with the same shape as ``orig_y``. A matched
        window gathers the first D-H-W ``grads`` value; an unmatched/NaN target
        returns the fixed-order FP16 sum of valid window gradients.
    """
    if data_format != "NDHWC":
        raise ValueError("only logical NDHWC is supported")
    orig_x = np.asarray(orig_x)
    orig_y = np.asarray(orig_y)
    grads = np.asarray(grads)
    dtype_names = (orig_x.dtype.name, orig_y.dtype.name, grads.dtype.name)
    if any(dtype_name != "float16" for dtype_name in dtype_names):
        raise TypeError("this delivery supports float16 only")
    if orig_x.ndim != 5 or orig_y.ndim != 5 or grads.ndim != 5:
        raise ValueError("all tensors must be rank 5")
    if orig_x.shape != grads.shape:
        raise ValueError("orig_x and grads must have the same shape")
    if any(dim <= 0 for dim in orig_x.shape + orig_y.shape):
        raise ValueError("empty tensors are not supported")

    kd, kh, kw = _parse_spatial(ksize, "ksize")
    sd, sh, sw = _parse_spatial(strides, "strides")
    pads = tuple(int(v) for v in pads)
    if len(pads) != 6 or any(v < 0 for v in pads):
        raise ValueError("pads must contain 6 non-negative integers")

    n_size, d_size, h_size, w_size, c_size = orig_x.shape
    same = any(v != 0 for v in pads)

    def out_and_pad(in_size, kernel, stride):
        if same:
            out_size = (in_size + stride - 1) // stride
            total = max((out_size - 1) * stride + kernel - in_size, 0)
            return out_size, total // 2, total - total // 2
        out_size = (in_size - kernel + 1 + stride - 1) // stride
        return out_size, 0, 0

    do, pad_front, _ = out_and_pad(d_size, kd, sd)
    ho, pad_top, _ = out_and_pad(h_size, kh, sh)
    wo, pad_left, _ = out_and_pad(w_size, kw, sw)
    expected = (n_size, do, ho, wo, c_size)
    if orig_y.shape != expected:
        raise ValueError(f"orig_y shape must be {expected}, got {orig_y.shape}")

    result = np.zeros_like(orig_y)
    sentinel = np.float16(-65504.0)
    zero = np.float16(0.0)

    for n in range(n_size):
        for od in range(do):
            d0 = od * sd - pad_front
            for oh in range(ho):
                h0 = oh * sh - pad_top
                for ow in range(wo):
                    w0 = ow * sw - pad_left
                    for c in range(c_size):
                        target = orig_y[n, od, oh, ow, c]
                        found = False
                        selected = zero
                        window_sum = zero
                        for zd in range(kd):
                            di = d0 + zd
                            for yh in range(kh):
                                hi = h0 + yh
                                for xw in range(kw):
                                    wi = w0 + xw
                                    d_bad = di < 0 or di >= d_size
                                    h_bad = hi < 0 or hi >= h_size
                                    w_bad = wi < 0 or wi >= w_size
                                    pad_hits = int(d_bad) + int(h_bad) + int(w_bad)
                                    if pad_hits == 0:
                                        xv = orig_x[n, di, hi, wi, c]
                                        gv = grads[n, di, hi, wi, c]
                                        window_sum = np.float16(window_sum + gv)
                                    else:
                                        xv = sentinel if pad_hits == 1 else np.float16(-np.inf)
                                        gv = zero
                                    if (not found) and bool(xv == target):
                                        found = True
                                        selected = gv
                        result[n, od, oh, ow, c] = selected if found else window_sum
    return result
