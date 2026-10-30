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
"""Public TensorFlow MomentumOptimizer reference; no final dtype downcast."""

from typing import ClassVar
import numpy
import tensorflow as tf

__spec__ = {"fused_mul_apply_momentum": "FusedMulApplyMomentumTestSpec"}
_L1 = {
    name: {"standard": "cross_check", "level": "L1"} for name in ("float16", "float32")
}


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return numpy.asarray(value)


def _compute(var, accum, lr, x1, momentum, x2, use_nesterov, device):
    var, accum, lr, x1, momentum, x2 = map(_numpy, (var, accum, lr, x1, momentum, x2))
    if var.size == 0:
        return [var.copy(), accum.copy()]
    graph = tf.Graph()
    with graph.as_default(), tf.device(device):
        variable = tf.compat.v1.get_variable("var", initializer=var, use_resource=False)
        grad = tf.multiply(tf.constant(x1), tf.constant(x2.reshape(())))
        optimizer = tf.compat.v1.train.MomentumOptimizer(
            tf.constant(lr.reshape(())),
            tf.constant(momentum.reshape(())),
            use_nesterov=bool(use_nesterov),
            use_locking=False,
        )
        train = optimizer.apply_gradients([(grad, variable)])
        slot = optimizer.get_slot(variable, "momentum")
        initialize = tf.compat.v1.global_variables_initializer()
        seed = slot.assign(tf.constant(accum))
    config = tf.compat.v1.ConfigProto(
        allow_soft_placement=False,
        intra_op_parallelism_threads=1,
        inter_op_parallelism_threads=1,
    )
    config.gpu_options.allow_growth = True
    if device == "/CPU:0":
        config.device_count["GPU"] = 0
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        session.run(initialize)
        session.run(seed)
        session.run(train)
        return session.run([variable, slot])


class _TensorFlowMomentum:
    def __init__(self, *, use_nesterov=False, **kwargs):
        self.use_nesterov = use_nesterov

    def __call__(self, var, accum, lr, x1, momentum, x2, **kwargs):
        return _compute(
            var,
            accum,
            lr,
            x1,
            momentum,
            x2,
            kwargs.get("use_nesterov", self.use_nesterov),
            "/GPU:0",
        )


class FusedMulApplyMomentumTestSpec:
    @staticmethod
    def golden(var, accum, lr, x1, momentum, x2, use_nesterov=False, **kwargs):
        return _compute(var, accum, lr, x1, momentum, x2, use_nesterov, "/CPU:0")

    third_party: ClassVar = {"tf": _TensorFlowMomentum}
    tolerance: ClassVar = _L1
