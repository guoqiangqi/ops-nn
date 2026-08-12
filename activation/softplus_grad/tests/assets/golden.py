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

__spec__ = {"softplus_grad": "SoftplusGradTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Competitor: tf.raw_ops.SoftplusGrad.
    Computes directly in the original dtype without precision promotion.
    """

    def __call__(self, gradients, features, **kwargs):
        tf_dtype = tf.dtypes.as_dtype(gradients.dtype)
        result = tf.raw_ops.SoftplusGrad(
            gradients=tf.convert_to_tensor(gradients, dtype=tf_dtype),
            features=tf.convert_to_tensor(features, dtype=tf_dtype))
        return [result.numpy().astype(gradients.dtype, copy=False)]


class SoftplusGradTestSpec:
    """TestSpec for softplus_grad (kernel mode).

    Competitor: tf.raw_ops.SoftplusGrad.
    Supports numpy broadcast between gradients and features.
    For FP16/BF16 inputs: ALL inputs promoted to FP32 BEFORE computation,
    results cast back to original dtype.
    """

    def golden(gradients, features, **kwargs):
        input_dtype = gradients.dtype

        if "float16" in str(input_dtype) or "bfloat16" in str(input_dtype):
            gradients = gradients.astype(np.float32)
            features = features.astype(np.float32)

        result = tf.raw_ops.SoftplusGrad(
            gradients=tf.convert_to_tensor(gradients, dtype=tf.float32),
            features=tf.convert_to_tensor(features, dtype=tf.float32))

        return [result.numpy().astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
