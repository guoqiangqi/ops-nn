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
"""Torch CPU input and golden plugin for DeepNormGrad."""

import numpy as np
import ml_dtypes  # noqa: F401 - registers bfloat16 with NumPy


__golden__ = {"kernel": {"deep_norm_grad": "deep_norm_grad_golden"}}
__input__ = {"kernel": {"deep_norm_grad": "deep_norm_grad_input"}}

VL_FP32 = 64
DICHOTOMY_ADD_COEFF = 2


def _flatten_shape(x, gamma):
    cols = int(np.prod(gamma.shape, dtype=np.int64))
    if cols == 0:
        return 0, 0
    rows = x.size // cols
    return rows, cols


def _get_power_split(count):
    power = VL_FP32
    while power <= count // 2:
        power *= 2
    return power


def _reduce_sum_vl(values):
    work = np.asarray(values, dtype=np.float32).reshape(-1)
    if work.size == 0:
        return np.float32(0.0)
    while work.size > 1:
        if work.size % 2 != 0:
            work = np.append(work, np.float32(0.0))
        work = (work[0::2] + work[1::2]).astype(np.float32)
    return work[0]


def _reduce_sum_regbase_1d(values):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    reduce_num = int(values.size)
    if reduce_num == 0:
        return np.float32(0.0)
    if reduce_num <= VL_FP32:
        return _reduce_sum_vl(values[:reduce_num])
    if reduce_num <= VL_FP32 + VL_FP32:
        folded = np.zeros((VL_FP32,), dtype=np.float32)
        folded += values[:VL_FP32]
        folded[: reduce_num - VL_FP32] += values[VL_FP32:reduce_num]
        return _reduce_sum_vl(folded)

    fold_point = _get_power_split(reduce_num)
    fold_loops = (fold_point + VL_FP32 - 1) // VL_FP32
    tail = reduce_num - fold_point
    tail_ceil_loops = (tail + VL_FP32 - 1) // VL_FP32
    tail_full_loops = tail // VL_FP32
    tmp = np.zeros((max(fold_loops, 2 * VL_FP32),), dtype=np.float32)
    for r in range(tail_full_loops):
        offset = r * VL_FP32
        summed = (
            values[offset : offset + VL_FP32]
            + values[fold_point + offset : fold_point + offset + VL_FP32]
        )
        tmp[r] = _reduce_sum_vl(summed)
    tail_remain = tail - tail_full_loops * VL_FP32
    if tail_remain != 0:
        offset = tail_full_loops * VL_FP32
        folded = np.array(
            values[offset : offset + VL_FP32], dtype=np.float32, copy=True
        )
        folded[:tail_remain] += values[
            fold_point + offset : fold_point + offset + tail_remain
        ]
        tmp[tail_full_loops] = _reduce_sum_vl(folded)
    for r in range(fold_loops - tail_ceil_loops):
        offset = tail_ceil_loops + r
        tmp[offset] = _reduce_sum_vl(values[offset * VL_FP32 : (offset + 1) * VL_FP32])

    if reduce_num <= VL_FP32 * VL_FP32 * DICHOTOMY_ADD_COEFF:
        return _reduce_sum_vl(tmp[: fold_point // VL_FP32])

    last_num = fold_point // VL_FP32 - VL_FP32
    folded = np.array(tmp[:VL_FP32], dtype=np.float32, copy=True)
    folded[:last_num] += tmp[VL_FP32 : VL_FP32 + last_num]
    return _reduce_sum_vl(folded)


def _reduce_sum_regbase(values, axis):
    values = np.asarray(values, dtype=np.float32)
    return np.apply_along_axis(_reduce_sum_regbase_1d, axis, values).astype(np.float32)


def _reduce_sum_rows(values):
    values = np.asarray(values, dtype=np.float32)
    result = np.zeros(values.shape[1:], dtype=np.float32)
    for row in values:
        result = (result + row).astype(np.float32)
    return result


def _is_row_constant(values):
    return np.all(values == values[:, :1], axis=1, keepdims=True)


def _dtype_name(dtype):
    text = str(dtype)
    if text in ("bfloat16", "ml_dtypes.bfloat16"):
        return "bfloat16"
    return np.dtype(dtype).name


def _fp32(x):
    return np.asarray(x).astype(np.float32)


def deep_norm_grad_input(
    dy, x, gx, gamma, mean, rstd, alpha=0.3, epsilon=1e-6, **kwargs
):
    """Generate forward-consistent mean and rstd while preserving TTK random inputs."""
    rows, cols = _flatten_shape(x, gamma)
    alpha32 = np.float32(alpha)
    x_sum = _fp32(x).reshape(rows, cols) * alpha32
    x_sum = x_sum + _fp32(gx).reshape(rows, cols)
    mean32 = np.mean(x_sum, axis=-1, keepdims=True, dtype=np.float32)
    x_centered = x_sum - mean32
    variance32 = np.mean(
        x_centered * x_centered, axis=-1, keepdims=True, dtype=np.float32
    )
    rstd32 = np.reciprocal(
        np.sqrt(variance32 + np.float32(epsilon), dtype=np.float32), dtype=np.float32
    )
    mean = mean32.reshape(mean.shape).astype(np.float32, copy=False)
    rstd = rstd32.reshape(rstd.shape).astype(np.float32, copy=False)
    return [dy, x, gx, gamma, mean, rstd]


def deep_norm_grad_golden(dy, x, gx, gamma, mean, rstd, alpha=0.3, **kwargs):
    """Compute dx, dgx, dbeta and dgamma with device-aligned FP32 order."""
    rows, cols = _flatten_shape(x, gamma)
    output_dtype = x.dtype
    if x.size == 0 or cols == 0:
        return [
            np.zeros(x.shape, dtype=output_dtype),
            np.zeros(gx.shape, dtype=output_dtype),
            np.zeros(gamma.shape, dtype=np.float32),
            np.zeros(gamma.shape, dtype=np.float32),
        ]

    alpha32 = np.float32(alpha)
    inv_cols32 = np.float32(1.0 / float(cols))
    dy32 = _fp32(dy).reshape(rows, cols)
    x32 = _fp32(x).reshape(rows, cols)
    gx32 = _fp32(gx).reshape(rows, cols)
    gamma32 = _fp32(gamma).reshape(1, cols)
    mean32 = _fp32(mean).reshape(rows, 1)
    rstd32 = _fp32(rstd).reshape(rows, 1)

    x_sum = x32 * alpha32
    x_sum = x_sum + gx32
    x_centered = x_sum - mean32
    tmp = dy32 * gamma32
    tmp_norm = tmp * rstd32
    product = rstd32 * rstd32
    product = product * rstd32
    product = product * x_centered
    product = product * tmp
    pd_var = _reduce_sum_regbase(product, axis=1).reshape(rows, 1) * np.float32(
        -inv_cols32
    )
    pd_mean = _reduce_sum_regbase(tmp_norm, axis=1).reshape(rows, 1) * np.float32(
        -inv_cols32
    )
    if _dtype_name(output_dtype) != "float16":
        pd_mean = np.where(
            _is_row_constant(tmp_norm), -tmp_norm[:, :1], pd_mean
        ).astype(np.float32)
    dgx = tmp_norm + x_centered * pd_var
    dgx = dgx + pd_mean
    dx = dgx * alpha32

    normalized = x_centered * rstd32
    dbeta = _reduce_sum_rows(dy32).reshape(gamma.shape)
    dgamma = _reduce_sum_rows(dy32 * normalized).reshape(gamma.shape)

    return [
        dx.reshape(x.shape).astype(output_dtype, copy=False),
        dgx.reshape(gx.shape).astype(output_dtype, copy=False),
        dbeta.astype(np.float32, copy=False),
        dgamma.astype(np.float32, copy=False),
    ]
