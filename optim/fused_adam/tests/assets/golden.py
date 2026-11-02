#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {"kernel": {"fused_adam": "fused_adam_golden"}}


def _to_tensor_list(x):
    """动态输入（tensor list）兼容处理：统一转成 list。"""
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _scalar_value(tensor):
    """取单元素张量的标量值（grad_scale/found_inf 为 (1,) 张量）。"""
    if tensor is None:
        return None
    return float(np.asarray(tensor, dtype=np.float32).reshape(-1)[0])


def fused_adam_golden(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, grad_scale, found_inf, *,
                      lr=0.001, beta1=0.9, beta2=0.999, weight_decay=0.0, eps=1e-08, amsgrad=False, maximize=False,
                      **kwargs):
    '''
    Golden function for fused_adam.
    All the parameters (names and order) follow @fused_adam_def.cpp without outputs.
    params/grads/exp_avgs/exp_avg_sqs/max_exp_avg_sqs/state_steps 为 tensor list（list of numpy.ndarray）；
    grad_scale/found_inf 为可选的单元素张量（(1,)），未传入时为 None。

    计算公式与 tests/ut/op_kernel/adam_data/gen_data.py 保持一致（fp32 精度计算）：
      1. 梯度缩放: g = grads / grad_scale（grad_scale 存在时）
      2. maximize: g2 = -g2；weight decay: g2 += p * weight_decay
      3. 一阶矩: m = beta1 * m + (1 - beta1) * g2
      4. 二阶矩: v = beta2 * v + (1 - beta2) * g2 * g2
      5. 偏置修正: step = state_steps + 1（kernel 内部对 state_steps +1）
      6. 分母: amsgrad ? max(max_exp_avg_sqs, v) : v，denom = sqrt(x)/sqrt(1-beta2^step) + eps
      7. 参数更新: p = p - (lr/(1-beta1^step)) * m / denom
    found_inf == 1 时 kernel 跳过更新（本 golden 同步不更新参数）。

    Returns:
        (params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs) 五个输出 tensor list
    '''
    params = _to_tensor_list(params)
    grads = _to_tensor_list(grads)
    exp_avgs = _to_tensor_list(exp_avgs)
    exp_avg_sqs = _to_tensor_list(exp_avg_sqs)
    max_exp_avg_sqs = _to_tensor_list(max_exp_avg_sqs)
    state_steps = _to_tensor_list(state_steps)

    grad_scale_value = _scalar_value(grad_scale)
    found_inf_value = _scalar_value(found_inf)
    skip_update = found_inf_value is not None and found_inf_value == 1.0

    out_params = []
    out_grads = []
    out_exp_avgs = []
    out_exp_avg_sqs = []
    out_max_exp_avg_sqs = []
    for i in range(len(params)):
        orig_dtype = np.asarray(params[i]).dtype
        p = np.asarray(params[i], dtype=np.float32)
        g = np.asarray(grads[i], dtype=np.float32)
        m = np.asarray(exp_avgs[i], dtype=np.float32)
        v = np.asarray(exp_avg_sqs[i], dtype=np.float32)
        mx = np.asarray(max_exp_avg_sqs[i], dtype=np.float32)
        step = float(np.asarray(state_steps[i], dtype=np.float32).reshape(-1)[0]) + 1.0

        if grad_scale_value is not None:
            g = g / grad_scale_value
        if not skip_update:
            g2 = g.copy()
            if maximize:
                g2 = -g2
            if weight_decay != 0.0:
                g2 = g2 + p * weight_decay
            m = beta1 * m + (1.0 - beta1) * g2
            v = beta2 * v + (1.0 - beta2) * g2 * g2
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2_sqrt = np.sqrt(1.0 - beta2 ** step)
            step_size = lr / bias_correction1
            if amsgrad:
                mx = np.maximum(mx, v)
                denom = np.sqrt(mx) / bias_correction2_sqrt + eps
            else:
                denom = np.sqrt(v) / bias_correction2_sqrt + eps
            p = p - step_size * m / denom

        out_params.append(p.astype(orig_dtype, copy=False))
        out_grads.append(g.astype(orig_dtype, copy=False))
        out_exp_avgs.append(m.astype(orig_dtype, copy=False))
        out_exp_avg_sqs.append(v.astype(orig_dtype, copy=False))
        out_max_exp_avg_sqs.append(mx.astype(orig_dtype, copy=False))

    return (out_params, out_grads, out_exp_avgs, out_exp_avg_sqs, out_max_exp_avg_sqs)
