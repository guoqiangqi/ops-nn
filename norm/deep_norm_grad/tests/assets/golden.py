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
import torch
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
    x32 = torch.as_tensor(
        np.asarray(x).astype(np.float32), dtype=torch.float32
    ).reshape(rows, cols)
    gx32 = torch.as_tensor(
        np.asarray(gx).astype(np.float32), dtype=torch.float32
    ).reshape(rows, cols)
    hidden = torch.tensor(float(alpha), dtype=torch.float32) * x32 + gx32
    mean32 = torch.mean(hidden, dim=-1, keepdim=True, dtype=torch.float32)
    variance32 = torch.mean(
        (hidden - mean32) * (hidden - mean32), dim=-1, keepdim=True, dtype=torch.float32
    )
    rstd32 = torch.rsqrt(variance32 + torch.tensor(1e-5, dtype=torch.float32))
    mean = mean32.numpy().reshape(mean.shape).astype(np.float32, copy=False)
    rstd = rstd32.numpy().reshape(rstd.shape).astype(np.float32, copy=False)
    return [dy, x, gx, gamma, mean, rstd]


def deep_norm_grad_golden(dy, x, gx, gamma, mean, rstd, alpha=0.3, **kwargs):
    """Compute dx, dgx, dbeta and dgamma with FP32 intermediate accumulation."""
    rows, cols = _flatten_shape(x, gamma)
    output_dtype = x.dtype
    if x.size == 0 or cols == 0:
        return [
            np.zeros(x.shape, dtype=output_dtype),
            np.zeros(gx.shape, dtype=output_dtype),
            np.zeros(gamma.shape, dtype=np.float32),
            np.zeros(gamma.shape, dtype=np.float32),
        ]

    dy32 = torch.as_tensor(
        np.asarray(dy).astype(np.float32), dtype=torch.float32
    ).reshape(rows, cols)
    x32 = torch.as_tensor(
        np.asarray(x).astype(np.float32), dtype=torch.float32
    ).reshape(rows, cols)
    gx32 = torch.as_tensor(
        np.asarray(gx).astype(np.float32), dtype=torch.float32
    ).reshape(rows, cols)
    gamma32 = torch.as_tensor(
        np.asarray(gamma).astype(np.float32), dtype=torch.float32
    ).reshape(1, cols)
    mean32 = torch.as_tensor(
        np.asarray(mean).astype(np.float32), dtype=torch.float32
    ).reshape(rows, 1)
    rstd32 = torch.as_tensor(
        np.asarray(rstd).astype(np.float32), dtype=torch.float32
    ).reshape(rows, 1)

    normalized = (
        torch.tensor(float(alpha), dtype=torch.float32) * x32 + gx32 - mean32
    ) * rstd32
    tmp = dy32 * gamma32
    avg_tmp = torch.mean(tmp, dim=-1, keepdim=True, dtype=torch.float32)
    avg_tmp_norm = torch.mean(
        tmp * normalized, dim=-1, keepdim=True, dtype=torch.float32
    )
    dgx = rstd32 * (tmp - avg_tmp - normalized * avg_tmp_norm)
    dx = torch.tensor(float(alpha), dtype=torch.float32) * dgx
    dbeta = torch.sum(dy32, dim=0, dtype=torch.float32).reshape(gamma.shape)
    dgamma = torch.sum(dy32 * normalized, dim=0, dtype=torch.float32).reshape(
        gamma.shape
    )

    return [
        dx.numpy().reshape(x.shape).astype(output_dtype, copy=False),
        dgx.numpy().reshape(gx.shape).astype(output_dtype, copy=False),
        dbeta.numpy().astype(np.float32, copy=False),
        dgamma.numpy().astype(np.float32, copy=False),
    ]
