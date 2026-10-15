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

"""E2E golden for tf.raw_ops.ApplyAdagradDA / ResourceApplyAdagradDA.

CPU TensorFlow has no fp16 kernel for this op, so the golden is the numpy
formula (cross-validated against the TF fp32 CPU golden, MATCH). Inputs are
promoted to fp32 for computation and cast back with round-to-nearest-even,
mirroring the kernel's fp16 path (cast to fp32, compute, CAST_RINT back).

Kernel formula (optim/inplace_apply_adagrad_da/op_kernel/arch35):
    ga_out  = ga + grad
    gga_out = gga + grad^2
    l1T     = (l1 > 0) ? l1 * T : 0
    tmp     = (l1 > 0) ? relu(ga_out - l1T) - relu(-ga_out - l1T) : ga_out
    denom   = l2 * T * lr + sqrt(gga_out)     # no epsilon, matches TF
    var_out = -lr * tmp / denom               # assignment semantics

The V1 (ApplyAdagradDA) entry mirrors optim/apply_adagrad/tests/assets: it is
registered for future TF1.15 / graph-mode environments; TF2 eager cannot
construct the ref tensors the V1 raw op requires, so the e2e CSV only drives
the Resource variant.
"""
import numpy as np

__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyAdagradDA": "inplace_apply_adagrad_da_tf_ref_golden",
        "tf.raw_ops.ResourceApplyAdagradDA": "inplace_apply_adagrad_da_tf_resource_golden",
    }
}


def _to_numpy(x):
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


def _inplace_apply_adagrad_da_golden(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    del use_locking, kwargs
    var_a = _to_numpy(var)
    ga_a = _to_numpy(gradient_accumulator)
    gga_a = _to_numpy(gradient_squared_accumulator)
    grad_a = _to_numpy(grad)
    lr_v = float(np.asarray(_to_numpy(lr)).reshape(-1)[0])
    l1_v = float(np.asarray(_to_numpy(l1)).reshape(-1)[0])
    l2_v = float(np.asarray(_to_numpy(l2)).reshape(-1)[0])
    t_v = int(np.asarray(_to_numpy(global_step)).reshape(-1)[0])

    out_dtype = var_a.dtype
    var_f = var_a.astype(np.float32)
    ga_f = ga_a.astype(np.float32)
    gga_f = gga_a.astype(np.float32)
    grad_f = grad_a.astype(np.float32)

    ga_out = ga_f + grad_f
    gga_out = gga_f + grad_f * grad_f
    if l1_v > 0.0:
        l1_t = l1_v * t_v
        tmp = np.maximum(ga_out - l1_t, 0.0) - np.maximum(-ga_out - l1_t, 0.0)
    else:
        tmp = ga_out
    denom = l2_v * t_v * lr_v + np.sqrt(gga_out)
    var_out = -lr_v * tmp / denom

    return [
        var_out.astype(out_dtype),
        ga_out.astype(out_dtype),
        gga_out.astype(out_dtype),
    ]


def inplace_apply_adagrad_da_tf_ref_golden(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    return _inplace_apply_adagrad_da_golden(
        var, gradient_accumulator, gradient_squared_accumulator, grad,
        lr, l1, l2, global_step, use_locking, **kwargs
    )


def inplace_apply_adagrad_da_tf_resource_golden(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    return _inplace_apply_adagrad_da_golden(
        var, gradient_accumulator, gradient_squared_accumulator, grad,
        lr, l1, l2, global_step, use_locking, **kwargs
    )
