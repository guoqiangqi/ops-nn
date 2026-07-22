#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic TensorFlow Golden for TTK comparison.

This probe deliberately computes in fp32, matching the Ascend C kernel's
half/bfloat16 widening path.  It is not the production Golden: TensorFlow's
FTRL kernel still owns its Power implementation and evaluation order.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np


__golden__ = {
    "kernel": {
        "inplace_apply_ftrl": "inplace_apply_ftrl_tensorflow_golden",
    }
}


def _fp32_scalar(value):
    return np.float32(np.asarray(value).reshape(-1)[0])


def inplace_apply_ftrl_tensorflow_golden(
    var,
    accum,
    linear,
    grad,
    lr,
    l1,
    l2,
    lr_power,
    **kwargs,
):
    """Run TensorFlow ResourceApplyFtrl and return all three mutated tensors."""
    import tensorflow as tf

    output_dtype = np.asarray(var).dtype
    var_ref = tf.Variable(np.asarray(var, dtype=np.float32), dtype=tf.float32)
    accum_ref = tf.Variable(np.asarray(accum, dtype=np.float32), dtype=tf.float32)
    linear_ref = tf.Variable(np.asarray(linear, dtype=np.float32), dtype=tf.float32)

    tf.raw_ops.ResourceApplyFtrl(
        var=var_ref.handle,
        accum=accum_ref.handle,
        linear=linear_ref.handle,
        grad=tf.constant(np.asarray(grad, dtype=np.float32), dtype=tf.float32),
        lr=tf.constant(_fp32_scalar(lr), dtype=tf.float32),
        l1=tf.constant(_fp32_scalar(l1), dtype=tf.float32),
        l2=tf.constant(_fp32_scalar(l2), dtype=tf.float32),
        lr_power=tf.constant(_fp32_scalar(lr_power), dtype=tf.float32),
        use_locking=bool(kwargs.get("use_locking", False)),
        multiply_linear_by_lr=bool(kwargs.get("multiply_linear_by_lr", False)),
    )

    return [
        var_ref.numpy().astype(output_dtype, copy=False),
        accum_ref.numpy().astype(output_dtype, copy=False),
        linear_ref.numpy().astype(output_dtype, copy=False),
    ]
