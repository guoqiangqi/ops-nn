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

"""TTK plugin for ApplyAdamWithAmsgrad.

The golden path is intentionally Torch CPU composition.  Kernel CSV can only
carry ND tensors, so the non-contiguous scenario builds a Torch non-contiguous
view, checks its stride state, then feeds the logical ND values to TTK.
"""

import numpy as np
import torch


__spec__ = {"apply_adam_with_amsgrad": "ApplyAdamWithAmsgradTestSpec"}


def _to_torch(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dtype=torch.float32)


def _scalar(x):
    return _to_torch(x).reshape(-1)[0]


def _set_scalars(
    inputs,
    beta1_power=None,
    beta2_power=None,
    lr=None,
    beta1=None,
    beta2=None,
    epsilon=None,
):
    values = (beta1_power, beta2_power, lr, beta1, beta2, epsilon)
    for offset, value in enumerate(values, start=4):
        if value is not None:
            inputs[offset][...] = np.asarray([value], dtype=np.float32)


def _fill_base(inputs):
    shape = inputs[0].shape
    if inputs[0].size == 0:
        return
    numel = inputs[0].size
    base = np.linspace(-0.5, 0.5, numel, dtype=np.float32).reshape(shape)
    inputs[0][...] = base
    inputs[1][...] = np.linspace(-0.2, 0.3, numel, dtype=np.float32).reshape(shape)
    inputs[2][...] = np.linspace(0.01, 0.35, numel, dtype=np.float32).reshape(shape)
    inputs[3][...] = np.linspace(0.02, 0.50, numel, dtype=np.float32).reshape(shape)
    inputs[10][...] = np.linspace(-1.0, 1.0, numel, dtype=np.float32).reshape(shape)


def _non_contiguous_values(shape, offset):
    if len(shape) < 2 or np.prod(shape, dtype=np.int64) == 0:
        return np.empty(shape, dtype=np.float32)
    rev = tuple(reversed(shape))
    base = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(rev)
    view = base.permute(tuple(reversed(range(len(shape)))))
    if view.is_contiguous():
        raise RuntimeError("expected a non-contiguous Torch view")
    return (view * 0.01 + offset).numpy().astype(np.float32, copy=True)


def customize_inputs(
    var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, **kwargs
):
    inputs = [
        var,
        m,
        v,
        vhat,
        beta1_power,
        beta2_power,
        lr,
        beta1,
        beta2,
        epsilon,
        grad,
    ]
    name = kwargs.get("testcase_name", "")
    _fill_base(inputs)

    if name == "special_non_contiguous_source":
        for idx, offset in ((0, -0.3), (1, 0.1), (2, 0.2), (3, 0.3), (10, -0.1)):
            inputs[idx][...] = _non_contiguous_values(inputs[idx].shape, offset)
    elif name == "special_grad_inf_nan":
        grad.flat[0] = np.inf
        if grad.size > 1:
            grad.flat[1] = -np.inf
        if grad.size > 2:
            grad.flat[2] = np.nan
    elif name == "special_state_inf_nan":
        vhat.flat[0] = np.inf
        if v.size > 1:
            v.flat[1] = np.nan
        if vhat.size > 2:
            vhat.flat[2] = np.nan
    elif name == "special_scalar_nan_inf":
        _set_scalars(
            inputs,
            beta1_power=0.9,
            beta2_power=np.inf,
            lr=np.nan,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
        )
    elif name == "special_all_zero_state":
        for idx in (0, 1, 2, 3, 10):
            inputs[idx].fill(0.0)
        _set_scalars(
            inputs,
            beta1_power=0.9,
            beta2_power=0.999,
            lr=0.001,
            beta1=0.9,
            beta2=0.999,
            epsilon=0.0,
        )
    elif name == "special_beta_powers_one":
        _set_scalars(
            inputs,
            beta1_power=1.0,
            beta2_power=1.0,
            lr=0.001,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
        )
    return tuple(inputs)


def apply_adam_with_amsgrad_golden(
    var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, **kwargs
):
    beta1_power_t = _scalar(beta1_power)
    beta2_power_t = _scalar(beta2_power)
    lr_t0 = _scalar(lr)
    beta1_t = _scalar(beta1)
    beta2_t = _scalar(beta2)
    epsilon_t = _scalar(epsilon)

    var_t = _to_torch(var)
    m_t0 = _to_torch(m)
    v_t0 = _to_torch(v)
    vhat_t0 = _to_torch(vhat)
    grad_t = _to_torch(grad)

    one = torch.tensor(1.0, dtype=torch.float32)
    denom = one - beta1_power_t
    if bool(denom == 0):
        denom = one
    alpha = lr_t0 * torch.sqrt(one - beta2_power_t) / denom
    m_t = m_t0 + (one - beta1_t) * (grad_t - m_t0)
    v_t = v_t0 + (one - beta2_t) * (grad_t * grad_t - v_t0)
    vhat_t = torch.maximum(vhat_t0, v_t)
    out = var_t - (m_t * alpha) / (torch.sqrt(vhat_t) + epsilon_t)
    return [out.numpy().astype(np.float32, copy=False)]


class ApplyAdamWithAmsgradTestSpec:
    golden = apply_adam_with_amsgrad_golden
    customize_inputs = customize_inputs


__golden__ = {"kernel": {"apply_adam_with_amsgrad": "apply_adam_with_amsgrad_golden"}}
