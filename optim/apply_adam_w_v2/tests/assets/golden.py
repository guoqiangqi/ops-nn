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
        "apply_adam_w_v2": "apply_adam_w_v2_golden"
    }
}


def _single_tensor_adamw(param, exp_avg, exp_avg_sq, grad, step_t, max_exp_avg_sq,
                         lr, beta1, beta2, weight_decay, eps, amsgrad, maximize):
    import torch
    dtype1 = param.dtype
    dtype2 = grad.dtype

    lr = np.float32(lr)
    beta1 = np.float32(beta1)
    beta2 = np.float32(beta2)
    weight_decay = np.float32(weight_decay)
    eps = np.float32(eps)

    if dtype1 != dtype2:
        grad = grad.to(dtype1)
        max_exp_avg_sq = max_exp_avg_sq.to(dtype1)
    if maximize:
        grad = -grad

    step = step_t + 1
    step = step.item()

    param = param * (1 - lr * weight_decay)

    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step

    step_size = lr / bias_correction1
    bias_correction2_sqrt = np.sqrt(bias_correction2)
    if amsgrad:
        torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
        denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt) + eps
    else:
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt) + eps

    param.addcdiv_(exp_avg, denom, value=-step_size)

    if dtype1 != dtype2:
        max_exp_avg_sq = max_exp_avg_sq.to(dtype2)
    return param.numpy(), exp_avg.numpy(), exp_avg_sq.numpy(), max_exp_avg_sq.numpy()


def apply_adam_w_v2_golden(var, m, v, grad, step, max_grad_norm,
                           lr: float = 0.1,
                           beta1: float = 0.1,
                           beta2: float = 0.1,
                           weight_decay: float = 0.1,
                           eps: float = 1e-8,
                           amsgrad: bool = False,
                           maximize: bool = False,
                           **kwargs):
    '''
    Golden function for apply_adam_w_v2.
    All the parameters (names and order) follow @apply_adam_w_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    var_dtype, m_dtype, v_dtype = var.dtype, m.dtype, v.dtype
    grad_dtype, step_dtype, max_grad_norm_dtype = grad.dtype, step.dtype, max_grad_norm.dtype

    if var_dtype.name in ("bfloat16", "float16"):
        var, m, v = var.astype(np.float32), m.astype(np.float32), v.astype(np.float32)
        grad, max_grad_norm = grad.astype(np.float32), max_grad_norm.astype(np.float32)
    elif grad_dtype.name in ("bfloat16", "float16"):
        grad, max_grad_norm = grad.astype(np.float32), max_grad_norm.astype(np.float32)

    if "int64" in step_dtype.name:
        step = step.astype(np.float32)

    var_tensor, m_tensor, v_tensor = torch.tensor(var).clone(), torch.tensor(m).clone(), torch.tensor(v).clone()
    grad_tensor, max_grad_norm_tensor = torch.tensor(grad).clone(), torch.tensor(max_grad_norm).clone()

    res_var, res_m, res_v, res_max_grad_norm = _single_tensor_adamw(
        var_tensor, m_tensor, v_tensor, grad_tensor,
        step, max_grad_norm_tensor, lr,
        beta1, beta2, weight_decay, eps,
        amsgrad, maximize)

    if var_dtype.name in ("bfloat16", "float16"):
        res_var, res_m, res_v = res_var.astype(var_dtype), res_m.astype(var_dtype), res_v.astype(var_dtype)
        res_max_grad_norm = res_max_grad_norm.astype(var_dtype)
    elif grad_dtype.name in ("bfloat16", "float16"):
        res_max_grad_norm = res_max_grad_norm.astype(grad_dtype)

    return res_var, res_m, res_v, res_max_grad_norm
