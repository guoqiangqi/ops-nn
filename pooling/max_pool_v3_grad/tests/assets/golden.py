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

"""MaxPoolV3Grad golden.

Mirrors the shared MaxPoolGrad SIMT kernel
(pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_simt.h):

  maxVal = -inf; maxIdx = hStart * W + wStart
  for h, w in window (row-major, window clipped to the real input):
      if val > maxVal or isnan(val):
          maxIdx, maxVal = h * W + w, val
  out_grad[maxIdx] += grad[window]

NaN therefore propagates: a NaN always wins the comparison, so a window that
contains NaN routes its gradient to the *last* NaN in scan order.  Ties between
non-NaN values are resolved first-wins because the comparison is strict.
orig_output is unused, exactly as in the kernel, which recomputes the argmax
from orig_input.
"""

__spec__ = {"max_pool_v3_grad": "MaxPoolV3GradKernelSpec"}

import ast

import numpy as np


_MISSING = object()


def _parse(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _attr(params, name, default=_MISSING):
    if name in params:
        return _parse(params[name])
    for key in (
        "attributes",
        "attrs",
        "other_compilation_params",
        "other_runtime_params",
    ):
        values = _parse(params.get(key))
        if isinstance(values, dict) and name in values:
            return _parse(values[name])
    if default is not _MISSING:
        return default
    raise RuntimeError("Required attribute [{}] is missing.".format(name))


def _tensor(value):
    array = np.asarray(value)
    if array.dtype == np.object_ and hasattr(value, "tolist"):
        array = np.asarray(value.tolist())
    return array


def _spatial(value, data_format):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[1])
    axes = (2, 3) if data_format == "NCHW" else (1, 2)
    return int(value[axes[0]]), int(value[axes[1]])


def _pads(value):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0]), int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[0]), int(value[1]), int(value[1])
    return tuple(int(item) for item in value[:4])


def _pool_params(input_nhwc, output_nhwc, params, data_format):
    input_h, input_w = input_nhwc.shape[1:3]
    output_h, output_w = output_nhwc.shape[1:3]
    kernel_h, kernel_w = _spatial(_attr(params, "ksize"), data_format)
    stride_h, stride_w = _spatial(_attr(params, "strides"), data_format)
    mode = str(_attr(params, "padding_mode", "CALCULATED")).upper()

    if bool(_attr(params, "global_pooling", False)):
        return input_h, input_w, 1, 1, 0, 0, output_h, output_w
    if mode == "SAME":
        pad_top = max((output_h - 1) * stride_h + kernel_h - input_h, 0) // 2
        pad_left = max((output_w - 1) * stride_w + kernel_w - input_w, 0) // 2
    elif mode == "VALID":
        pad_top, pad_left = 0, 0
    else:
        pad_top, _, pad_left, _ = _pads(_attr(params, "pads", [0, 0, 0, 0]))
    return kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w


def _compute_dtypes(dtype):
    """Return (compare dtype, accumulate dtype, lowest compare value, is float)."""
    if np.issubdtype(dtype, np.floating) or dtype.kind == "V":
        # float16/float32 widen exactly to float32, so comparisons are unchanged.
        # bfloat16 arrives as an ml_dtypes extension type and widens exactly too.
        return np.float32, np.float32, np.float32(-np.inf), True
    if np.issubdtype(dtype, np.unsignedinteger):
        return np.uint64, np.uint64, np.uint64(0), False
    return np.int64, np.int64, np.int64(np.iinfo(np.int64).min), False


def _as_compute(array, compute_dtype):
    try:
        return array.astype(compute_dtype)
    except TypeError:
        return np.asarray(array.tolist(), dtype=compute_dtype)


def _max_pool_grad_reference(orig_input, grad, pool_params):
    kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w = (
        pool_params
    )
    batch, input_h, input_w, channels = orig_input.shape
    if 0 in (batch, input_h, input_w, channels, output_h, output_w):
        return np.zeros_like(orig_input)

    compute_dtype, accum_dtype, lowest, is_float = _compute_dtypes(orig_input.dtype)
    values = _as_compute(orig_input, compute_dtype)

    rows = np.arange(output_h)
    cols = np.arange(output_w)
    h_start = np.maximum(rows * stride_h - pad_top, 0)
    h_end = np.minimum(rows * stride_h - pad_top + kernel_h, input_h)
    w_start = np.maximum(cols * stride_w - pad_left, 0)
    w_end = np.minimum(cols * stride_w - pad_left + kernel_w, input_w)

    # Windows that lie entirely outside the real input never write a gradient.
    window_ok = (h_start < h_end)[:, None] & (w_start < w_end)[None, :]

    shape = (batch, output_h, output_w, channels)
    best_val = np.full(shape, lowest, dtype=compute_dtype)
    init_idx = (
        np.clip(h_start, 0, input_h - 1)[:, None] * input_w
        + np.clip(w_start, 0, input_w - 1)[None, :]
    )
    best_idx = (
        np.broadcast_to(init_idx[None, :, :, None], shape).astype(np.int64).copy()
    )

    for offset_h in range(kernel_h):
        row = h_start + offset_h
        row_ok = row < h_end
        row_clipped = np.clip(row, 0, input_h - 1)
        plane = values[:, row_clipped]
        for offset_w in range(kernel_w):
            col = w_start + offset_w
            col_ok = col < w_end
            col_clipped = np.clip(col, 0, input_w - 1)
            window = plane[:, :, col_clipped]

            better = window > best_val
            if is_float:
                better |= np.isnan(window)
            take = better & (row_ok[:, None] & col_ok[None, :])[None, :, :, None]

            flat = (row_clipped[:, None] * input_w + col_clipped[None, :])[
                None, :, :, None
            ]
            best_idx = np.where(take, flat, best_idx)
            best_val = np.where(take, window, best_val)

    result = np.zeros(batch * input_h * input_w * channels, dtype=accum_dtype)
    selected = np.broadcast_to(window_ok[None, :, :, None], shape)
    batch_axis = np.arange(batch)[:, None, None, None]
    channel_axis = np.arange(channels)[None, None, None, :]
    linear = (batch_axis * (input_h * input_w) + best_idx) * channels + channel_axis
    np.add.at(
        result,
        linear[selected],
        _as_compute(grad, accum_dtype)[selected],
    )

    result = result.reshape(batch, input_h, input_w, channels)
    return result.astype(orig_input.dtype, copy=False)


def _golden(orig_input, orig_output, grad, params):
    input_tensor, output_tensor, grad_tensor = (
        _tensor(orig_input),
        _tensor(orig_output),
        _tensor(grad),
    )
    data_format = str(_attr(params, "data_format", "NCHW")).upper()
    if data_format == "NCHW":
        input_nhwc, output_nhwc, grad_nhwc = (
            np.transpose(input_tensor, [0, 2, 3, 1]),
            np.transpose(output_tensor, [0, 2, 3, 1]),
            np.transpose(grad_tensor, [0, 2, 3, 1]),
        )
    else:
        input_nhwc, output_nhwc, grad_nhwc = input_tensor, output_tensor, grad_tensor
    if 0 in input_nhwc.shape:
        return np.zeros_like(input_tensor)

    pool_params = _pool_params(input_nhwc, output_nhwc, params, data_format)
    result = _max_pool_grad_reference(input_nhwc, grad_nhwc, pool_params)
    if data_format == "NCHW":
        result = np.transpose(result, [0, 3, 1, 2])
    return np.ascontiguousarray(result).astype(input_tensor.dtype, copy=False)


class MaxPoolV3GradKernelSpec:
    @staticmethod
    def golden(orig_input, orig_output, grad, **kwargs):
        return [_golden(orig_input, orig_output, grad, kwargs)]

    class ThirdPartyImpl:
        def __init__(self, **kwargs):
            self.params = kwargs

        def __call__(self, orig_input, orig_output, grad, **kwargs):
            return [_golden(orig_input, orig_output, grad, self.params)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
