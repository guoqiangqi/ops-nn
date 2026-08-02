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

import numpy as np

__golden__ = {
    "kernel": {
        "max_pool_grad_grad_with_argmax": "max_pool_grad_grad_with_argmax_golden"
    }
}


def max_pool_grad_grad_with_argmax_golden(
    x, grad, argmax, *, ksize, strides, padding, output_dtypes=None, **kwargs
):
    """
    Golden function for max_pool_grad_grad_with_argmax.
    All the parameters (names and order) follow @max_pool_grad_grad_with_argmax_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    Uses TensorFlow's tf.raw_ops.MaxPoolGradGradWithArgmax as the reference implementation.

    Args:
        x: numpy.ndarray, shape (N, H, W, C), original max pooling input (NHWC)
        grad: numpy.ndarray, same shape as x, second-order gradient
        argmax: numpy.ndarray, shape (N, Ho, Wo, C), pooling argmax indices (int32/int64)
        ksize: list of 4 ints, pooling window size (ksize[0]=1, ksize[3]=1)
        strides: list of 4 ints, window strides (strides[0]=1, strides[3]=1)
        padding: str, "SAME" or "VALID"
        output_dtypes: list of output dtypes (optional)
        **kwargs: metadata from TTK

    Returns:
        y: numpy.ndarray, second-order gradient output, same shape as argmax
    """
    import tensorflow as tf

    input_dtype = x.dtype
    if input_dtype.name == "bfloat16":
        x = x.astype("float32")
        grad = grad.astype("float32")
        compute_dtype = tf.float32
    elif input_dtype == np.float16:
        compute_dtype = tf.float16
    elif input_dtype == np.float32:
        compute_dtype = tf.float32
    elif input_dtype == np.float64:
        compute_dtype = tf.float64
    else:
        compute_dtype = tf.float32
        x = x.astype("float32")
        grad = grad.astype("float32")

    x_t = tf.convert_to_tensor(x, dtype=compute_dtype)
    grad_t = tf.convert_to_tensor(grad, dtype=compute_dtype)
    argmax_t = tf.convert_to_tensor(argmax)

    y_t = tf.raw_ops.MaxPoolGradGradWithArgmax(
        input=x_t,
        grad=grad_t,
        argmax=argmax_t,
        ksize=ksize,
        strides=strides,
        padding=padding,
        include_batch_in_index=False,
    )

    y = y_t.numpy()

    if (
        input_dtype.name == "bfloat16"
        or input_dtype != np.float32
        and input_dtype != np.float64
    ):
        y = y.astype(input_dtype, copy=False)

    return y
