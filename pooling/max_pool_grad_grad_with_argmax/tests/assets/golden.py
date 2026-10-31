#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TensorFlow competitor Golden for the Kernel and GEIR test paths.

The Kernel and GEIR paths pass ``numpy.ndarray`` inputs to ``golden`` and share
the ``max_pool_grad_grad_with_argmax`` registration key.  ``MaxPoolGradGradWithArgmax``
only collects ``grad`` values by ``argmax`` indices, so the reference keeps the
exact TensorFlow semantics of ``tf.raw_ops.MaxPoolGradGradWithArgmax`` without any
forward pooling step.
"""

import numpy as np
import tensorflow as tf

__spec__ = {"max_pool_grad_grad_with_argmax": "MaxPoolGradGradWithArgmaxTestSpec"}


def _canonical_pool_window(values, name):
    """Convert a scalar/2D/4D pooling attribute to TensorFlow NHWC form."""
    values = tuple(int(value) for value in values)
    if len(values) == 2:
        spatial_h, spatial_w = values
    elif len(values) == 4:
        if values[0] != 1 or values[3] != 1:
            raise ValueError(f"{name} must not pool N/C axes")
        spatial_h, spatial_w = values[1], values[2]
    else:
        raise ValueError(f"{name} length must be 2 or 4")
    if spatial_h <= 0 or spatial_w <= 0:
        raise ValueError(f"{name} spatial values must be positive")
    return [1, spatial_h, spatial_w, 1]


def _tensorflow_max_pool_grad_grad_with_argmax(
    x, grad, argmax, *, ksize, strides, padding
):
    """Run the same-name TensorFlow RawOp on CPU and preserve input dtype."""
    x_tensor = tf.convert_to_tensor(x)
    grad_tensor = tf.convert_to_tensor(grad)
    argmax_tensor = tf.convert_to_tensor(argmax, dtype=tf.int64)
    if x_tensor.dtype != grad_tensor.dtype:
        raise TypeError("x and grad must have the same dtype")
    if (
        x_tensor.shape.rank != 4
        or grad_tensor.shape.rank != 4
        or argmax_tensor.shape.rank != 4
    ):
        raise ValueError("x, grad and argmax must be rank 4")
    output = tf.raw_ops.MaxPoolGradGradWithArgmax(
        input=tf.cast(x_tensor, tf.float32),
        grad=tf.cast(grad_tensor, tf.float32),
        argmax=argmax_tensor,
        ksize=_canonical_pool_window(ksize, "ksize"),
        strides=_canonical_pool_window(strides, "strides"),
        padding=padding,
        include_batch_in_index=False,
    )
    return tf.cast(output, x_tensor.dtype)


class MaxPoolGradGradWithArgmaxTestSpec:
    """Kernel/GEIR TestSpec using TensorFlow MaxPoolGradGradWithArgmax on CPU."""

    @staticmethod
    def golden(x, grad, argmax, *, ksize, strides, padding, **kwargs):
        """Return a one-slot list containing the NumPy Golden output."""
        del kwargs
        result = _tensorflow_max_pool_grad_grad_with_argmax(
            x,
            grad,
            argmax,
            ksize=ksize,
            strides=strides,
            padding=padding,
        )
        return [np.ascontiguousarray(result.numpy())]

    class ThirdPartyImpl:
        """TensorFlow provider implementation used by optional cross-checks."""

        def __init__(self, *, ksize, strides, padding, **kwargs):
            del kwargs
            self.ksize = ksize
            self.strides = strides
            self.padding = padding

        def __call__(self, x, grad, argmax, **kwargs):
            del kwargs
            return [
                _tensorflow_max_pool_grad_grad_with_argmax(
                    x,
                    grad,
                    argmax,
                    ksize=self.ksize,
                    strides=self.strides,
                    padding=self.padding,
                )
            ]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }
