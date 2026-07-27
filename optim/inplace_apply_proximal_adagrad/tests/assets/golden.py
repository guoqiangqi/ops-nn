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

"""
InplaceApplyProximalAdagrad golden reference implementation.

Reference: TensorFlow tf.raw_ops.ApplyProximalAdagrad
Formula: Proximal Adagrad five-step update (FOBOS closed-form)
  S1: accum' = accum + grad^2
  S2: eta = lr / sqrt(accum')
  S3: prox = var - eta * grad
  S4: (if l1 > 0) t = max(|prox| - eta*l1, 0); prox_hat = sign(prox) * t
      (if l1 = 0) prox_hat = prox  (fast path)
  S5: var' = prox_hat / (1 + l2 * eta)

FP16/BF16 paths: compute in FP32 domain, cast back.
"""

import numpy as np


def inplace_apply_proximal_adagrad_golden(var, accum, lr, l1, l2, grad):
    """Proximal Adagrad golden reference.

    Args:
        var: numpy array, model parameters
        accum: numpy array, gradient squared accumulator
        lr: scalar or 1-element array, learning rate (> 0)
        l1: scalar or 1-element array, L1 regularization strength (>= 0)
        l2: scalar or 1-element array, L2 regularization strength (>= 0)
        grad: numpy array, current step gradient

    Returns:
        (var_out, accum_out): tuple of numpy arrays
    """
    var = np.array(var, dtype=np.float32)
    accum = np.array(accum, dtype=np.float32)
    lr = np.array(lr, dtype=np.float32)
    l1 = np.array(l1, dtype=np.float32)
    l2 = np.array(l2, dtype=np.float32)
    grad = np.array(grad, dtype=np.float32)

    if var.size == 0:
        return var.copy(), accum.copy()

    lr_val = float(lr.flat[0]) if lr.size > 0 else 0.0
    l1_val = float(l1.flat[0]) if l1.size > 0 else 0.0
    l2_val = float(l2.flat[0]) if l2.size > 0 else 0.0

    # S1: accum' = accum + grad^2
    accum_new = accum + grad ** 2

    # S2: eta = lr / sqrt(accum')
    eta = lr_val / np.sqrt(accum_new)

    # S3: prox = var - eta * grad
    prox = var - eta * grad

    # S4: FOBOS proximal projection
    if l1_val > 0:
        t = np.maximum(np.abs(prox) - eta * l1_val, 0.0)
        prox_hat = np.sign(prox) * t
    else:
        prox_hat = prox

    # S5: L2 scaling
    var_new = prox_hat / (1.0 + l2_val * eta)

    return var_new, accum_new
