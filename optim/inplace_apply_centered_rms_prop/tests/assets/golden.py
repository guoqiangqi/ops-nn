#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
inplace_apply_centered_rms_prop 独立 Golden：raw、ACLNN、Torch、TensorFlow、ONNX。
"""

import numpy as np
import torch

__spec__ = {
    "inplace_apply_centered_rms_prop": "InplaceApplyCenteredRMSPropKernelSpec",
}

_L2 = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
}


def _to_numpy(arr):
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _to_f32(arr):
    return _to_numpy(arr).astype(np.float32)


def _scalar_to_float(val):
    if isinstance(val, torch.Tensor):
        val = val.item()
    if isinstance(val, (int, float)):
        return float(val)
    arr = _to_numpy(val)
    if arr.dtype == np.float16:
        arr = arr.astype(np.float32)
    return float(arr.flat[0])


def _compute(var, mg, ms, mom, lr, rho, momentum, epsilon, grad):
    var_arr = _to_numpy(var)
    orig_dtype = var_arr.dtype

    if var_arr.size == 0:
        return (
            var_arr.astype(orig_dtype),
            _to_numpy(mg).astype(orig_dtype),
            _to_numpy(ms).astype(orig_dtype),
            _to_numpy(mom).astype(orig_dtype),
        )

    var_f = _to_f32(var)
    mg_f = _to_f32(mg)
    ms_f = _to_f32(ms)
    mom_f = _to_f32(mom)
    grad_f = _to_f32(grad)

    lr_val = _scalar_to_float(lr)
    rho_val = _scalar_to_float(rho)
    momentum_val = _scalar_to_float(momentum)
    epsilon_val = _scalar_to_float(epsilon)

    var_t = torch.from_numpy(var_f)
    mg_t = torch.from_numpy(mg_f)
    ms_t = torch.from_numpy(ms_f)
    mom_t = torch.from_numpy(mom_f)
    grad_t = torch.from_numpy(grad_f)

    mg_out = rho_val * mg_t + (1.0 - rho_val) * grad_t
    ms_out = rho_val * ms_t + (1.0 - rho_val) * grad_t * grad_t
    denom = ms_out - mg_out * mg_out + epsilon_val
    mom_out = momentum_val * mom_t + lr_val * grad_t / torch.sqrt(denom)
    var_out = var_t - mom_out

    return (
        var_out.numpy().astype(orig_dtype),
        mg_out.numpy().astype(orig_dtype),
        ms_out.numpy().astype(orig_dtype),
        mom_out.numpy().astype(orig_dtype),
    )


def inplace_apply_centered_rms_prop_golden(var, mg, ms, mom, lr, rho, momentum, epsilon, grad, **kwargs):
    del kwargs
    return list(_compute(var, mg, ms, mom, lr, rho, momentum, epsilon, grad))


class _TorchResourceApplyCenteredRMSProp:
    def __call__(self, **kwargs):
        var = kwargs.get("var")
        mg = kwargs.get("mg")
        ms = kwargs.get("ms")
        mom = kwargs.get("mom")
        lr = kwargs.get("lr")
        rho = kwargs.get("rho")
        momentum = kwargs.get("momentum")
        epsilon = kwargs.get("epsilon")
        grad = kwargs.get("grad")
        return list(_compute(var, mg, ms, mom, lr, rho, momentum, epsilon, grad))


class _TensorFlowResourceApplyCenteredRMSProp:
    def __call__(self, **kwargs):
        import tensorflow as tf

        var_np = _to_numpy(kwargs.get("var"))
        orig_dtype = var_np.dtype

        var_v = tf.Variable(_to_f32(kwargs.get("var")))
        mg_v = tf.Variable(_to_f32(kwargs.get("mg")))
        ms_v = tf.Variable(_to_f32(kwargs.get("ms")))
        mom_v = tf.Variable(_to_f32(kwargs.get("mom")))
        grad_t = tf.constant(_to_f32(kwargs.get("grad")))

        tf.raw_ops.ResourceApplyCenteredRMSProp(
            var=var_v, mg=mg_v, ms=ms_v, mom=mom_v,
            lr=tf.constant(_scalar_to_float(kwargs.get("lr")), dtype=tf.float32),
            rho=tf.constant(_scalar_to_float(kwargs.get("rho")), dtype=tf.float32),
            momentum=tf.constant(_scalar_to_float(kwargs.get("momentum")), dtype=tf.float32),
            epsilon=tf.constant(_scalar_to_float(kwargs.get("epsilon")), dtype=tf.float32),
            grad=grad_t,
        )

        return [
            var_v.numpy().astype(orig_dtype),
            mg_v.numpy().astype(orig_dtype),
            ms_v.numpy().astype(orig_dtype),
            mom_v.numpy().astype(orig_dtype),
        ]


class InplaceApplyCenteredRMSPropKernelSpec:
    golden = staticmethod(inplace_apply_centered_rms_prop_golden)
    third_party = {
        "torch": _TorchResourceApplyCenteredRMSProp,
        "tf": _TensorFlowResourceApplyCenteredRMSProp,
    }
    tolerance = _L2
