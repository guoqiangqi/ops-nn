#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK input and golden plugin for DeepNormGrad."""

import numpy as np
import ml_dtypes  # noqa: F401 - registers bfloat16 with NumPy


__golden__ = {"kernel": {"deep_norm_grad": "deep_norm_grad_golden"}}
__input__ = {"kernel": {"deep_norm_grad": "deep_norm_grad_input"}}


def _flatten_shape(x, gamma):
    cols = int(np.prod(gamma.shape, dtype=np.int64))
    rows = x.size // cols
    return rows, cols


def deep_norm_grad_input(dy, x, gx, gamma, mean, rstd, alpha=0.3, **kwargs):
    """Generate forward-consistent mean and rstd while preserving TTK random inputs."""
    rows, cols = _flatten_shape(x, gamma)
    x32 = x.astype(np.float32).reshape(rows, cols)
    gx32 = gx.astype(np.float32).reshape(rows, cols)
    hidden = np.float32(alpha) * x32 + gx32
    mean32 = np.mean(hidden, axis=-1, keepdims=True, dtype=np.float32)
    variance32 = np.mean((hidden - mean32) * (hidden - mean32), axis=-1, keepdims=True, dtype=np.float32)
    rstd32 = np.float32(1.0) / np.sqrt(variance32 + np.float32(1e-5))
    mean = mean32.reshape(mean.shape).astype(np.float32, copy=False)
    rstd = rstd32.reshape(rstd.shape).astype(np.float32, copy=False)
    return [dy, x, gx, gamma, mean, rstd]


def deep_norm_grad_golden(dy, x, gx, gamma, mean, rstd, alpha=0.3, **kwargs):
    """Compute dx, dgx, dbeta and dgamma with FP32 intermediate accumulation."""
    rows, cols = _flatten_shape(x, gamma)
    output_dtype = x.dtype
    dy32 = dy.astype(np.float32).reshape(rows, cols)
    x32 = x.astype(np.float32).reshape(rows, cols)
    gx32 = gx.astype(np.float32).reshape(rows, cols)
    gamma32 = gamma.astype(np.float32).reshape(1, cols)
    mean32 = mean.astype(np.float32, copy=False).reshape(rows, 1)
    rstd32 = rstd.astype(np.float32, copy=False).reshape(rows, 1)

    normalized = (np.float32(alpha) * x32 + gx32 - mean32) * rstd32
    tmp = dy32 * gamma32
    avg_tmp = np.mean(tmp, axis=-1, keepdims=True, dtype=np.float32)
    avg_tmp_norm = np.mean(tmp * normalized, axis=-1, keepdims=True, dtype=np.float32)
    dgx = rstd32 * (tmp - avg_tmp - normalized * avg_tmp_norm)
    dx = np.float32(alpha) * dgx
    dbeta = np.sum(dy32, axis=0, dtype=np.float32).reshape(gamma.shape)
    dgamma = np.sum(dy32 * normalized, axis=0, dtype=np.float32).reshape(gamma.shape)

    return [
        dx.reshape(x.shape).astype(output_dtype, copy=False),
        dgx.reshape(gx.shape).astype(output_dtype, copy=False),
        dbeta.astype(np.float32, copy=False),
        dgamma.astype(np.float32, copy=False),
    ]
