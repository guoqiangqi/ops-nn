#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK input and golden plugin for DynamicQuantUpdateScatter."""

import numpy as np

try:
    import ml_dtypes  # noqa: F401 - registers bfloat16 with NumPy
except ImportError:
    ml_dtypes = None


__golden__ = {"kernel": {"dynamic_quant_update_scatter": "dynamic_quant_update_scatter_golden"}}
__input__ = {"kernel": {"dynamic_quant_update_scatter": "dynamic_quant_update_scatter_input"}}


QUANT_MAX = np.float32(127.0)
QUANT_EPSILON = np.float32(1.0e-12)


def _normalized_axis(axis, rank):
    normalized = axis + rank if axis < 0 else axis
    if normalized <= 0 or normalized >= rank - 1:
        raise ValueError("axis must be an inner dimension")
    return normalized


def _logical_layout(var, var_scale, updates, axis):
    rank = var.ndim
    normalized = _normalized_axis(axis, rank)
    if updates.ndim != rank or var_scale.ndim != rank:
        raise ValueError("var, var_scale and updates must have the same rank")

    batch_var = var.shape[0]
    batch_updates = updates.shape[0]
    head = int(np.prod(var.shape[1:normalized], dtype=np.int64))
    axis_size = var.shape[normalized]
    update_axis_size = updates.shape[normalized]
    row_length = updates.shape[-1]
    merged_tail = int(np.prod(updates.shape[normalized + 1 :], dtype=np.int64))
    if merged_tail % row_length != 0:
        raise ValueError("merged tail must be divisible by the original last dimension")
    quant_rows = merged_tail // row_length

    var_view = var.reshape(batch_var, head, axis_size, quant_rows, row_length)
    scale_view = var_scale.reshape(batch_var, head, axis_size, quant_rows, 1)
    updates_view = updates.reshape(batch_updates, head, update_axis_size, quant_rows, row_length)
    return normalized, var_view, scale_view, updates_view


def dynamic_quant_update_scatter_input(
    var, var_scale, indices, updates, smooth_scales=None, reduce="update", axis=0, **kwargs
):
    """Create valid non-overlapping indices while preserving generated tensor data."""
    normalized = _normalized_axis(axis, var.ndim)
    update_axis_size = updates.shape[normalized]
    max_start = var.shape[normalized] - update_axis_size
    if max_start < 0:
        raise ValueError("updates scatter dimension exceeds var")

    batch_updates = updates.shape[0]
    generated = np.zeros_like(indices)
    if indices.ndim == 2:
        generated[:, 0] = np.arange(batch_updates, dtype=np.int64) % var.shape[0]
        generated[:, 1] = np.arange(batch_updates, dtype=np.int64) % (max_start + 1)
    else:
        generated[...] = np.arange(batch_updates, dtype=np.int64) % (max_start + 1)
    generated = generated.astype(indices.dtype, copy=False)
    return [var, var_scale, generated, updates, smooth_scales]


def dynamic_quant_update_scatter_reference(
    var, var_scale, indices, updates, smooth_scales=None, reduce="update", axis=0
):
    """Return in-place var and var_scale results using FP32 quantization arithmetic."""
    if reduce not in ("update", "none", ""):
        raise ValueError("unsupported reduce value")

    var_out = np.array(var, copy=True)
    scale_out = np.array(var_scale, dtype=np.float32, copy=True)
    _, var_view, scale_view, updates_view = _logical_layout(var_out, scale_out, updates, axis)

    index_values = np.asarray(indices)
    smooth = None
    if smooth_scales is not None:
        smooth = np.asarray(smooth_scales).astype(np.float32, copy=False).reshape(-1)
        if smooth.size != updates.shape[-1]:
            raise ValueError("smooth_scales length must equal updates last dimension")

    batch_updates, head, update_axis_size, quant_rows, _ = updates_view.shape
    for batch_index in range(batch_updates):
        if index_values.ndim == 2:
            output_batch = int(index_values[batch_index, 0])
            output_axis_start = int(index_values[batch_index, 1])
        else:
            output_batch = batch_index
            output_axis_start = int(index_values[batch_index])

        for head_index in range(head):
            for update_axis_index in range(update_axis_size):
                output_axis = output_axis_start + update_axis_index
                for quant_index in range(quant_rows):
                    row = updates_view[batch_index, head_index, update_axis_index, quant_index].astype(
                        np.float32, copy=False
                    )
                    if smooth is not None:
                        row = row * smooth
                    amax = np.max(np.abs(row), initial=np.float32(0.0)).astype(np.float32)
                    output_scale = np.float32(amax / QUANT_MAX)
                    denominator = np.maximum(amax, QUANT_EPSILON)
                    quantized = np.rint(row * (QUANT_MAX / denominator))
                    quantized = np.clip(quantized, -127, 127).astype(np.int8)
                    var_view[output_batch, head_index, output_axis, quant_index] = quantized
                    scale_view[output_batch, head_index, output_axis, quant_index, 0] = output_scale

    return [var_out, scale_out]


def dynamic_quant_update_scatter_golden(
    var, var_scale, indices, updates, smooth_scales=None, reduce="update", axis=0, **kwargs
):
    return dynamic_quant_update_scatter_reference(var, var_scale, indices, updates, smooth_scales, reduce, axis)

