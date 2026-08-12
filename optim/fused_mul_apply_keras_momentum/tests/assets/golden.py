#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')

import numpy as np
import torch
import tensorflow as tf

__spec__ = {"fused_mul_apply_keras_momentum": "FusedMulApplyKerasMomentumTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Competitor: tf.raw_ops.ResourceApplyKerasMomentum.
    Computes directly in the original dtype without precision promotion.
    Note: fused Mul (grad=x1*x2) is applied before calling the competitor API.
    """

    def __call__(self, var, accum, lr, x1, momentum, x2,
                 use_locking=False, use_nesterov=False, **kwargs):
        tf_dtype = tf.dtypes.as_dtype(var.dtype)
        grad = (x1.astype(np.float32) * float(np.asarray(x2).flat[0])).astype(var.dtype)
        var_v = tf.Variable(tf.convert_to_tensor(var, dtype=tf_dtype))
        accum_v = tf.Variable(tf.convert_to_tensor(accum, dtype=tf_dtype))
        tf.raw_ops.ResourceApplyKerasMomentum(
            var=var_v.handle, accum=accum_v.handle,
            lr=tf.constant(np.asarray(lr).flat[0], dtype=tf_dtype),
            grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
            momentum=tf.constant(np.asarray(momentum).flat[0], dtype=tf_dtype),
            use_nesterov=use_nesterov)
        return [var_v.numpy().astype(var.dtype, copy=False),
                accum_v.numpy().astype(accum.dtype, copy=False)]


class FusedMulApplyKerasMomentumTestSpec:
    """TestSpec for fused_mul_apply_keras_momentum (kernel mode).

    Competitor: tf.raw_ops.ResourceApplyKerasMomentum.
    Fused Mul (grad=x1*x2) is applied before calling the competitor API.
    For FP16 inputs: ALL inputs promoted to FP32 BEFORE computation,
    results cast back to original dtype.
    """

    def golden(var, accum, lr, x1, momentum, x2,
               use_locking=False, use_nesterov=False, **kwargs):
        input_dtype = var.dtype

        if "float16" in str(input_dtype):
            var = var.astype(np.float32)
            accum = accum.astype(np.float32)
            lr = lr.astype(np.float32)
            x1 = x1.astype(np.float32)
            momentum = momentum.astype(np.float32)
            x2 = x2.astype(np.float32)

        grad = x1 * float(np.asarray(x2).flat[0])

        var_v = tf.Variable(tf.convert_to_tensor(var, dtype=tf.float32))
        accum_v = tf.Variable(tf.convert_to_tensor(accum, dtype=tf.float32))
        tf.raw_ops.ResourceApplyKerasMomentum(
            var=var_v.handle, accum=accum_v.handle,
            lr=tf.constant(np.asarray(lr).flat[0], dtype=tf.float32),
            grad=tf.convert_to_tensor(grad, dtype=tf.float32),
            momentum=tf.constant(np.asarray(momentum).flat[0], dtype=tf.float32),
            use_nesterov=use_nesterov)

        return [var_v.numpy().astype(input_dtype, copy=False),
                accum_v.numpy().astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
