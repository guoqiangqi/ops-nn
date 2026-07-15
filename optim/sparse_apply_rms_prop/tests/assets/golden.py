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
        "sparse_apply_rms_prop": "sparse_apply_rms_prop_golden"
    }
}

__input__ = {
    "kernel": {
        "sparse_apply_rms_prop": "sparse_apply_rms_prop_input"
    }
}


def _constrain(arr, fn):
    """dtype-aware constraint: bf16->fp32 via tf.cast->clamp->bf16, other via fp32."""
    dt = arr.dtype
    is_bf16 = (dt.itemsize == 2 and dt != np.dtype('float16'))
    if is_bf16:
        bf16 = arr.view(ml_dtypes.bfloat16)
        f32 = tf.cast(tf.constant(bf16, dtype=tf.bfloat16), tf.float32).numpy()
        f32 = fn(f32)
        bf16 = tf.cast(tf.constant(f32, dtype=tf.float32), tf.bfloat16).numpy()
        return bf16.view(dt)
    else:
        return fn(arr.astype(np.float32)).astype(dt)


def sparse_apply_rms_prop_input(var, ms, mom, lr, rho, momentum, epsilon, grad, indices, **kwargs):
    """
    Custom input generator: enforce valid parameter ranges for RMSProp semantics.

    Constraints:
      - indices: unique, within [0, N)
      - ms >= 0 (mean square accumulator, prevents NaN in sqrt)
      - lr > 0, rho in (0, 1], epsilon > 0, momentum >= 0
    """
    N = var.shape[0]
    M = indices.shape[0]

    if M > 0 and N > 0 and M <= N:
        indices = np.random.choice(N, size=M, replace=False).astype(indices.dtype)

    lr       = _constrain(lr,       lambda x: np.maximum(np.abs(x), 1e-6))
    rho      = _constrain(rho,      lambda x: np.clip(np.abs(x), 0.01, 1.0))
    momentum = _constrain(momentum, np.abs)
    epsilon  = _constrain(epsilon,  lambda x: np.maximum(np.abs(x), 1e-8))
    ms       = _constrain(ms,       np.abs)

    return [var, ms, mom, lr, rho, momentum, epsilon, grad, indices]


def sparse_apply_rms_prop_golden(
    var, ms, mom,
    lr, rho, momentum, epsilon, grad, indices,
    *, use_locking=False,
    **kwargs,
):
    """
    Kernel golden for sparse_apply_rms_prop via tf.raw_ops.ResourceSparseApplyRMSProp.

    Strategy:
      - float32: direct TF call
      - float16: cast to fp32 -> TF compute -> cast back to fp16
      - bfloat16: upcast via ml_dtypes -> fp32 TF -> downcast to bf16

    Parameters follow @sparse_apply_rms_prop_def.cpp definition order.

    Returns a tuple of numpy.ndarray: (var_out, ms_out, mom_out)
    """
    var      = copy.deepcopy(var)
    ms       = copy.deepcopy(ms)
    mom      = copy.deepcopy(mom)
    lr       = copy.deepcopy(lr)
    rho      = copy.deepcopy(rho)
    momentum = copy.deepcopy(momentum)
    epsilon  = copy.deepcopy(epsilon)
    grad     = copy.deepcopy(grad)
    indices  = copy.deepcopy(indices)

    orig_dtype = var.dtype

    if indices.size == 0:
        return (var.copy(), ms.copy(), mom.copy())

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

        var_f32      = to_f32(var)
        ms_f32       = to_f32(ms)
        mom_f32      = to_f32(mom)
        lr_f32       = to_scalar(lr)
        rho_f32      = to_scalar(rho)
        momentum_f32 = to_scalar(momentum)
        epsilon_f32  = to_scalar(epsilon)
        grad_f32     = to_f32(grad)
        idx_t        = to_idx(indices)

        v_var = tf.Variable(var_f32, dtype=tf.float32, name="var")
        v_ms  = tf.Variable(ms_f32, dtype=tf.float32, name="ms")
        v_mom = tf.Variable(mom_f32, dtype=tf.float32, name="mom")

        tf.raw_ops.ResourceSparseApplyRMSProp(
            var=v_var.handle,
            ms=v_ms.handle,
            mom=v_mom.handle,
            lr=tf.constant(lr_f32, dtype=tf.float32),
            rho=tf.constant(rho_f32, dtype=tf.float32),
            momentum=tf.constant(momentum_f32, dtype=tf.float32),
            epsilon=tf.constant(epsilon_f32, dtype=tf.float32),
            grad=grad_f32,
            indices=idx_t,
            use_locking=use_locking,
        )

        return (v_var.read_value().numpy().astype(orig_dtype),
                v_ms.read_value().numpy().astype(orig_dtype),
                v_mom.read_value().numpy().astype(orig_dtype))

    # ─── float16 path ───
    if orig_dtype == np.dtype('float16'):
        def to_scalar(arr):
            f32_arr = arr.astype(np.float32)
            return float(f32_arr.flat[0]) if f32_arr.size > 0 else 0.0

        var_f32      = var.astype(np.float32)
        ms_f32       = ms.astype(np.float32)
        mom_f32      = mom.astype(np.float32)
        lr_f32       = to_scalar(lr)
        rho_f32      = to_scalar(rho)
        momentum_f32 = to_scalar(momentum)
        epsilon_f32  = to_scalar(epsilon)
        grad_f32     = grad.astype(np.float32)
        idx_t        = to_idx(indices)

        v_var = tf.Variable(var_f32, dtype=tf.float32, name="var")
        v_ms  = tf.Variable(ms_f32, dtype=tf.float32, name="ms")
        v_mom = tf.Variable(mom_f32, dtype=tf.float32, name="mom")

        tf.raw_ops.ResourceSparseApplyRMSProp(
            var=v_var.handle,
            ms=v_ms.handle,
            mom=v_mom.handle,
            lr=tf.constant(lr_f32, dtype=tf.float32),
            rho=tf.constant(rho_f32, dtype=tf.float32),
            momentum=tf.constant(momentum_f32, dtype=tf.float32),
            epsilon=tf.constant(epsilon_f32, dtype=tf.float32),
            grad=grad_f32,
            indices=idx_t,
            use_locking=use_locking,
        )

        return (v_var.read_value().numpy().astype(np.float16),
                v_ms.read_value().numpy().astype(np.float16),
                v_mom.read_value().numpy().astype(np.float16))

    # ─── float32 path ───
    compute_dtype = tf.float32

    var_c    = tf.constant(var, dtype=compute_dtype)
    ms_c     = tf.constant(ms, dtype=compute_dtype)
    mom_c    = tf.constant(mom, dtype=compute_dtype)
    lr_c     = tf.reshape(tf.constant(lr, dtype=compute_dtype), [])
    rho_c    = tf.reshape(tf.constant(rho, dtype=compute_dtype), [])
    momentum_c = tf.reshape(tf.constant(momentum, dtype=compute_dtype), [])
    epsilon_c  = tf.reshape(tf.constant(epsilon, dtype=compute_dtype), [])
    grad_c   = tf.constant(grad, dtype=compute_dtype)
    idx_c    = to_idx(indices)

    v_var = tf.Variable(var_c, name="var")
    v_ms  = tf.Variable(ms_c, name="ms")
    v_mom = tf.Variable(mom_c, name="mom")

    tf.raw_ops.ResourceSparseApplyRMSProp(
        var=v_var.handle,
        ms=v_ms.handle,
        mom=v_mom.handle,
        lr=lr_c,
        rho=rho_c,
        momentum=momentum_c,
        epsilon=epsilon_c,
        grad=grad_c,
        indices=idx_c,
        use_locking=use_locking,
    )

    return (v_var.read_value().numpy().astype(orig_dtype),
            v_ms.read_value().numpy().astype(orig_dtype),
            v_mom.read_value().numpy().astype(orig_dtype))
