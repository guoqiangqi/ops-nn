# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import copy

import ml_dtypes
import numpy as np
import tensorflow as tf

__golden__ = {
    "kernel": {
        "sparse_apply_ftrl_v2": "sparse_apply_ftrl_v2_golden"
    }
}

__input__ = {
    "kernel": {
        "sparse_apply_ftrl_v2": "sparse_apply_ftrl_v2_input"
    }
}


def sparse_apply_ftrl_v2_golden(
    var, accum, linear,
    grad, indices,
    lr, l1, l2, l2_shrinkage, lr_power,
    *, use_locking=False,
    **kwargs,
):
    """
    Kernel golden for sparse_apply_ftrl_v2 via tf.raw_ops.ResourceSparseApplyFtrlV2.

    Strategy:
      - float32: direct TF call
      - float16: cast to fp32 → TF compute → cast back to fp16
      - bfloat16: upcast via ml_dtypes → fp32 TF → downcast to bf16

    Input parameter constraints are enforced by sparse_apply_ftrl_v2_input.

    Parameters follow @sparse_apply_ftrl_v2_def.cpp definition order.

    Returns a tuple of numpy.ndarray: (var_out, accum_out, linear_out)
    """
    var          = copy.deepcopy(var)
    accum        = copy.deepcopy(accum)
    linear       = copy.deepcopy(linear)
    lr           = copy.deepcopy(lr)
    l1           = copy.deepcopy(l1)
    l2           = copy.deepcopy(l2)
    l2_shrinkage = copy.deepcopy(l2_shrinkage)
    lr_power     = copy.deepcopy(lr_power)
    grad         = copy.deepcopy(grad)
    indices      = copy.deepcopy(indices)

    orig_dtype = var.dtype

    if indices.size == 0:
        return (var.copy(), accum.copy(), linear.copy())

    def to_idx(arr):
        return tf.constant(arr, dtype=tf.int32 if arr.dtype == np.int32 else tf.int64)

    # ─── bfloat16 path ───
    if orig_dtype.itemsize == 2 and orig_dtype != np.dtype('float16'):
        def to_f32(arr):
            if arr.size == 0:
                return np.float32(0.0)
            return arr.view(ml_dtypes.bfloat16).astype(np.float32)

        def to_scalar(arr):
            f32_arr = to_f32(arr)
            return float(f32_arr.flat[0]) if f32_arr.size > 0 else 0.0

        var_f32    = to_f32(var)
        accum_f32  = to_f32(accum)
        linear_f32 = to_f32(linear)
        lr_f32     = to_scalar(lr)
        l1_f32     = to_scalar(l1)
        l2_f32     = to_scalar(l2)
        l2s_f32    = to_scalar(l2_shrinkage)
        lrp_f32    = to_scalar(lr_power)
        grad_f32   = to_f32(grad)
        idx_t      = to_idx(indices)

        v_var    = tf.Variable(var_f32, dtype=tf.float32, name="var")
        v_accum  = tf.Variable(accum_f32, dtype=tf.float32, name="accum")
        v_linear = tf.Variable(linear_f32, dtype=tf.float32, name="linear")

        tf.raw_ops.ResourceSparseApplyFtrlV2(
            var=v_var.handle,
            accum=v_accum.handle,
            linear=v_linear.handle,
            lr=tf.constant(lr_f32, dtype=tf.float32),
            l1=tf.constant(l1_f32, dtype=tf.float32),
            l2=tf.constant(l2_f32, dtype=tf.float32),
            l2_shrinkage=tf.constant(l2s_f32, dtype=tf.float32),
            lr_power=tf.constant(lrp_f32, dtype=tf.float32),
            grad=grad_f32,
            indices=idx_t,
            use_locking=use_locking,
            multiply_linear_by_lr=False,
        )

        return (v_var.read_value().numpy().astype(orig_dtype),
                v_accum.read_value().numpy().astype(orig_dtype),
                v_linear.read_value().numpy().astype(orig_dtype))

    # ─── float16 path ───
    if orig_dtype == np.dtype('float16'):
        def to_scalar(arr):
            f32_arr = arr.astype(np.float32)
            return float(f32_arr.flat[0]) if f32_arr.size > 0 else 0.0

        var_f32    = var.astype(np.float32)
        accum_f32  = accum.astype(np.float32)
        linear_f32 = linear.astype(np.float32)
        lr_f32     = to_scalar(lr)
        l1_f32     = to_scalar(l1)
        l2_f32     = to_scalar(l2)
        l2s_f32    = to_scalar(l2_shrinkage)
        lrp_f32    = to_scalar(lr_power)
        grad_f32   = grad.astype(np.float32)
        idx_t      = to_idx(indices)

        v_var    = tf.Variable(var_f32, dtype=tf.float32, name="var")
        v_accum  = tf.Variable(accum_f32, dtype=tf.float32, name="accum")
        v_linear = tf.Variable(linear_f32, dtype=tf.float32, name="linear")

        tf.raw_ops.ResourceSparseApplyFtrlV2(
            var=v_var.handle,
            accum=v_accum.handle,
            linear=v_linear.handle,
            lr=tf.constant(lr_f32, dtype=tf.float32),
            l1=tf.constant(l1_f32, dtype=tf.float32),
            l2=tf.constant(l2_f32, dtype=tf.float32),
            l2_shrinkage=tf.constant(l2s_f32, dtype=tf.float32),
            lr_power=tf.constant(lrp_f32, dtype=tf.float32),
            grad=grad_f32,
            indices=idx_t,
            use_locking=use_locking,
            multiply_linear_by_lr=False,
        )

        return (v_var.read_value().numpy().astype(np.float16),
                v_accum.read_value().numpy().astype(np.float16),
                v_linear.read_value().numpy().astype(np.float16))

    # ─── float32 path ───
    compute_dtype = tf.float32

    var_c    = tf.constant(var, dtype=compute_dtype)
    accum_c  = tf.constant(accum, dtype=compute_dtype)
    linear_c = tf.constant(linear, dtype=compute_dtype)
    lr_c     = tf.reshape(tf.constant(lr, dtype=compute_dtype), [])
    l1_c     = tf.reshape(tf.constant(l1, dtype=compute_dtype), [])
    l2_c     = tf.reshape(tf.constant(l2, dtype=compute_dtype), [])
    l2s_c    = tf.reshape(tf.constant(l2_shrinkage, dtype=compute_dtype), [])
    lrp_c    = tf.reshape(tf.constant(lr_power, dtype=compute_dtype), [])
    grad_c   = tf.constant(grad, dtype=compute_dtype)
    idx_c    = to_idx(indices)

    v_var    = tf.Variable(var_c, name="var")
    v_accum  = tf.Variable(accum_c, name="accum")
    v_linear = tf.Variable(linear_c, name="linear")

    tf.raw_ops.ResourceSparseApplyFtrlV2(
        var=v_var.handle,
        accum=v_accum.handle,
        linear=v_linear.handle,
        lr=lr_c,
        l1=l1_c,
        l2=l2_c,
        l2_shrinkage=l2s_c,
        lr_power=lrp_c,
        grad=grad_c,
        indices=idx_c,
        use_locking=use_locking,
        multiply_linear_by_lr=False,
    )

    return (v_var.read_value().numpy().astype(orig_dtype),
            v_accum.read_value().numpy().astype(orig_dtype),
            v_linear.read_value().numpy().astype(orig_dtype))


def _constrain(arr, fn):
    """dtype-aware constraint: bf16→fp32 via tf.cast→clamp→bf16, other via fp32."""
    dt = arr.dtype
    is_bf16 = (dt.itemsize == 2 and dt != np.dtype('float16'))
    if is_bf16:
        bf16 = arr.view(ml_dtypes.bfloat16)
        f32  = tf.cast(tf.constant(bf16, dtype=tf.bfloat16), tf.float32).numpy()
        f32  = fn(f32)
        bf16 = tf.cast(tf.constant(f32, dtype=tf.float32), tf.bfloat16).numpy()
        return bf16.view(dt)
    else:
        return fn(arr.astype(np.float32)).astype(dt)


def sparse_apply_ftrl_v2_input(var, accum, linear, grad, indices,
                               lr, l1, l2, l2_shrinkage, lr_power, **kwargs):
    """
    Custom input generator: enforce valid parameter ranges for Ftrl semantics.

    Constraints:
      - indices: unique, within [0, N)
      - lr > 0, l1 >= 0, l2 >= 0, l2_shrinkage >= 0
      - lr_power <= 0
      - accum >= 0 (squared gradient accumulator, prevents NaN in pow/sqrt)
    """
    N = var.shape[0]
    M = indices.shape[0]

    if M > 0 and N > 0 and M <= N:
        indices = np.random.choice(N, size=M, replace=False).astype(indices.dtype)

    lr           = _constrain(lr,           lambda x: np.maximum(np.abs(x), 1e-6))
    l1           = _constrain(l1,           np.abs)
    l2           = _constrain(l2,           np.abs)
    l2_shrinkage = _constrain(l2_shrinkage, np.abs)
    lr_power     = _constrain(lr_power,     lambda x: -np.abs(x))
    accum        = _constrain(accum,        np.abs)

    return [var, accum, linear, grad, indices, lr, l1, l2, l2_shrinkage, lr_power]
