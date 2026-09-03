#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""INTrainingUpdateV2 TTK kernel-level golden plugin.

Implements the spec.yaml math_semantics formula verbatim in NumPy FP32:

    r              = x.size // sum.size
    current_mean   = sum / r
    raw            = square_sum / r - current_mean^2
    current_var    = maximum(raw, +0)   # NaN propagates (GT/NE Select semantics)
    y              = (gamma_eff * (x - current_mean)) / sqrt(current_var + eps) + beta_eff
    unbiased       = +0 if r == 1 else current_var * r / (r - 1)
    batch_mean     = momentum * current_mean + (1 - momentum) * mean   (mean given)
    batch_variance = momentum * unbiased  + (1 - momentum) * variance  (variance given)

x may be float16 (cast up for compute, cast back once at the end); all
statistics/affine/state tensors and the two statistic outputs stay float32.
"""

import numpy as np

__golden__ = {
    "kernel": {"in_training_update_v2": "in_training_update_v2_golden"},
}


def in_training_update_v2_golden(
    x,
    sum,
    square_sum,
    gamma=None,
    beta=None,
    mean=None,
    variance=None,
    momentum=0.1,
    epsilon=1e-5,
    **kwargs,
):
    x_f32 = x.astype(np.float32)
    sum_f32 = np.asarray(sum, dtype=np.float32)
    sq_f32 = np.asarray(square_sum, dtype=np.float32)

    r = np.float32(x_f32.size // sum_f32.size)
    current_mean = sum_f32 / r
    raw = sq_f32 / r - current_mean * current_mean
    current_variance = np.maximum(raw, np.float32(0.0))

    gamma_eff = (
        np.asarray(gamma, dtype=np.float32) if gamma is not None else np.float32(1.0)
    )
    beta_eff = (
        np.asarray(beta, dtype=np.float32) if beta is not None else np.float32(0.0)
    )

    y_f32 = (
        gamma_eff
        * (x_f32 - current_mean)
        / np.sqrt(current_variance + np.float32(epsilon))
        + beta_eff
    )
    y = y_f32.astype(x.dtype)

    if r == np.float32(1.0):
        unbiased = np.zeros_like(current_variance, dtype=np.float32)
    else:
        unbiased = (current_variance * r / (r - np.float32(1.0))).astype(np.float32)

    if mean is not None and variance is not None:
        mom = np.float32(momentum)
        mean_f32 = np.asarray(mean, dtype=np.float32)
        var_f32 = np.asarray(variance, dtype=np.float32)
        batch_mean = (mom * current_mean + (np.float32(1.0) - mom) * mean_f32).astype(
            np.float32
        )
        batch_variance = (mom * unbiased + (np.float32(1.0) - mom) * var_f32).astype(
            np.float32
        )
    else:
        batch_mean = current_mean.astype(np.float32)
        batch_variance = unbiased.astype(np.float32)

    return [y, batch_mean, batch_variance]
