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

__spec__ = {"inplace_apply_power_sign": "InplaceApplyPowerSignTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Competitor: tf.raw_ops.ResourceApplyPowerSign.
    Computes directly in the original dtype without precision promotion.
    """

    def __call__(self, var, m, lr, logbase, sign_decay, beta, grad,
                 use_locking=False, **kwargs):
        tf_dtype = tf.dtypes.as_dtype(var.dtype)
        var_v = tf.Variable(tf.convert_to_tensor(var, dtype=tf_dtype))
        m_v = tf.Variable(tf.convert_to_tensor(m, dtype=tf_dtype))
        tf.raw_ops.ResourceApplyPowerSign(
            var=var_v.handle, m=m_v.handle,
            lr=tf.constant(np.asarray(lr).flat[0], dtype=tf_dtype),
            logbase=tf.constant(np.asarray(logbase).flat[0], dtype=tf_dtype),
            sign_decay=tf.constant(np.asarray(sign_decay).flat[0], dtype=tf_dtype),
            beta=tf.constant(np.asarray(beta).flat[0], dtype=tf_dtype),
            grad=tf.convert_to_tensor(grad, dtype=tf_dtype))
        return [var_v.numpy().astype(var.dtype, copy=False),
                m_v.numpy().astype(var.dtype, copy=False)]


class InplaceApplyPowerSignTestSpec:
    """TestSpec for inplace_apply_power_sign (kernel mode).

    Competitor: tf.raw_ops.ResourceApplyPowerSign.
    For FP16/BF16 inputs: ALL inputs promoted to FP32 BEFORE computation,
    results cast back to original dtype.
    """

    def golden(var, m, lr, logbase, sign_decay, beta, grad,
               use_locking=False, **kwargs):
        input_dtype = var.dtype

        if "float16" in str(input_dtype) or "bfloat16" in str(input_dtype):
            var = var.astype(np.float32)
            m = m.astype(np.float32)
            lr = lr.astype(np.float32)
            logbase = logbase.astype(np.float32)
            sign_decay = sign_decay.astype(np.float32)
            beta = beta.astype(np.float32)
            grad = grad.astype(np.float32)

        var_v = tf.Variable(tf.convert_to_tensor(var, dtype=tf.float32))
        m_v = tf.Variable(tf.convert_to_tensor(m, dtype=tf.float32))
        tf.raw_ops.ResourceApplyPowerSign(
            var=var_v.handle, m=m_v.handle,
            lr=tf.constant(np.asarray(lr).flat[0], dtype=tf.float32),
            logbase=tf.constant(np.asarray(logbase).flat[0], dtype=tf.float32),
            sign_decay=tf.constant(np.asarray(sign_decay).flat[0], dtype=tf.float32),
            beta=tf.constant(np.asarray(beta).flat[0], dtype=tf.float32),
            grad=tf.convert_to_tensor(grad, dtype=tf.float32))

        return [var_v.numpy().astype(input_dtype, copy=False),
                m_v.numpy().astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
