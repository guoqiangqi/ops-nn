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
import tensorflow as tf

__spec__ = {"mvnv2": "MvnV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)


def _normalize_axes(axes, ndim):
    """Resolve reduction axes to a sorted, de-duplicated, in-range list.

    The long-tail GEIR cases feed axes that tf.reduce_mean rejects: repeated
    dims ("dim N appears multiple times in the list of dims") and a scalar NaN
    attribute on 0-D input ("Cannot convert nan"). None/NaN fall back to the
    default axes, negatives are mapped, out-of-range entries are dropped, and
    duplicates are collapsed -- matching the host tiling, which marks reduced
    dims with a boolean mask and is therefore duplicate-insensitive.
    """
    if axes is None:
        axes = _DEFAULT_AXES
    elif not isinstance(axes, (list, tuple)):
        try:
            axes = _DEFAULT_AXES if np.isnan(axes) else [int(axes)]
        except (TypeError, ValueError):
            axes = _DEFAULT_AXES
    resolved = set()
    for a in axes:
        try:
            ai = int(a)
        except (TypeError, ValueError):
            continue
        if ai < 0:
            ai += ndim
        if 0 <= ai < ndim:
            resolved.add(ai)
    return sorted(resolved)


def mvn_v2_golden(x, eps, axes):
    """MVNV2 golden: y = (x - mean) / (sqrt(var) + eps)

    Args:
        x: input tensor (numpy array or TensorFlow tensor), 1-D to 8-D ND
        eps: numerical stability constant (float >= 0), added to std (not var)
        axes: reduction axes (list of int), default [0, 2, 3]

    Returns:
        y: output tensor, same shape and dtype as x
    """
    return_numpy = isinstance(x, np.ndarray)
    x_tensor = tf.convert_to_tensor(x)
    orig_dtype = x_tensor.dtype

    axes = _normalize_axes(axes, len(x_tensor.shape))

    # No reduction axes (0-D input, or every axis dropped as out-of-range):
    # x is its own mean and variance is zero, so the output is all zeros.
    if not axes:
        y = tf.zeros_like(x_tensor)
        return y.numpy() if return_numpy else y

    # Always accumulate in float64: this is the ground-truth reference, and a
    # float32 mean/var loses precision on the long-tail cases that reduce tens
    # of millions of large-magnitude elements (e.g. constant fp16 65504 over a
    # 37M reduction drifts the mean, turning a true 0 output into ~-1). The
    # result is cast back to the input dtype, so normal cases are unaffected.
    compute_dtype = tf.float64
    x_compute = tf.cast(x_tensor, compute_dtype)
    try:
        mean = tf.reduce_mean(x_compute, axis=axes, keepdims=True)
        var = tf.reduce_mean(tf.square(x_compute - mean), axis=axes, keepdims=True)
        y_compute = (x_compute - mean) / (tf.sqrt(var) + tf.cast(eps, compute_dtype))
        y = tf.cast(y_compute, orig_dtype)
    except tf.errors.UnimplementedError:
        # TF CPU has no Sub/broadcast kernel for rank-8 keepdims results whose
        # size-1 dims are non-contiguous (e.g. reduce axes {0,2,3,6} on an 8-D
        # tensor). numpy broadcasting is fully general and the math is identical,
        # so fall back to it for these edge shapes.
        y = tf.convert_to_tensor(
            _mvn_v2_numpy(
                x_tensor.numpy(),
                eps,
                tuple(axes),
                orig_dtype.as_numpy_dtype,
                compute_dtype.as_numpy_dtype,
            )
        )
    return y.numpy() if return_numpy else y


def _mvn_v2_numpy(x_np, eps, axes, orig_np_dtype, compute_np_dtype):
    xc = x_np.astype(compute_np_dtype)
    mean = xc.mean(axis=axes, keepdims=True)
    var = ((xc - mean) ** 2).mean(axis=axes, keepdims=True)
    yc = (xc - mean) / (np.sqrt(var) + compute_np_dtype(eps))
    return yc.astype(orig_np_dtype)


def mvn_v2_tensorflow(x, eps=1.0e-9, axes=None, **kwargs):
    del kwargs
    return [mvn_v2_golden(x, eps, axes)]


class MvnV2TestSpec:
    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        del kwargs
        return [mvn_v2_golden(x, eps, axes)]

    third_party = {"tf": mvn_v2_tensorflow}
    tolerance = {
        "float16": {"standard": "stat_rel_err", "threshold": 1.0e-3},
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-4},
    }
