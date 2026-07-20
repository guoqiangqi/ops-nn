#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""golden_plugin.py — TTK kernel-mode golden for apply_adam_with_amsgrad.

TTK kernel 模式通过 `--plugin` 静态解析 `__golden__`，运行时以
`golden_func(*input_arrays, **kwargs)` 调用；input_arrays 按 _def.cpp 输入注册
顺序（11 个）逐个为 numpy 数组，const 标量（beta1_power/.../epsilon）已由 TTK 从
attributes 填入其 (1,) 张量后一并位置传入。唯一注册输出为 var（inplace 索引 0），
故返回 [var_t]（长度 == output_dtypes 长度 == 1）。

数学语义（fp32-only，复现 op_kernel/arch35/apply_adam_with_amsgrad_kernel.h）：
    lr_t   = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
    m_t    = m + (1 - beta1) * (grad - m)
    v_t    = v + (1 - beta2) * (grad^2 - v)
    vhat_t = max(vhat, v_t)
    var_t  = var - lr_t * m_t / (sqrt(vhat_t) + epsilon)   # kernel 顺序：先乘 lr_t 再除
"""
import numpy as np


def _s(x):
    """标量 (1,) 张量/标量 -> python float。"""
    return float(np.asarray(x).reshape(-1)[0])


def __golden_apply_adam_with_amsgrad(var, m, v, vhat,
                                     beta1_power, beta2_power, lr, beta1, beta2, epsilon,
                                     grad, **kwargs):
    beta1_power = _s(beta1_power); beta2_power = _s(beta2_power); lr = _s(lr)
    beta1 = _s(beta1); beta2 = _s(beta2); epsilon = _s(epsilon)

    var = np.asarray(var, dtype=np.float32)
    m = np.asarray(m, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    vhat = np.asarray(vhat, dtype=np.float32)
    grad = np.asarray(grad, dtype=np.float32)

    one_minus_b1 = np.float32(1.0 - beta1)
    one_minus_b2 = np.float32(1.0 - beta2)
    denom = 1.0 - beta1_power
    if denom == 0.0:
        denom = 1.0
    lr_t = np.float32(lr * np.sqrt(1.0 - beta2_power) / denom)
    eps = np.float32(epsilon)

    m_t = (m + one_minus_b1 * (grad - m)).astype(np.float32)
    v_t = (v + one_minus_b2 * (grad * grad - v)).astype(np.float32)
    vhat_t = np.maximum(vhat, v_t).astype(np.float32)
    num = (m_t * lr_t).astype(np.float32)
    den = (np.sqrt(vhat_t) + eps).astype(np.float32)
    var_t = (var - num / den).astype(np.float32)
    return [var_t]


__golden__ = {
    "kernel": {
        "apply_adam_with_amsgrad": "__golden_apply_adam_with_amsgrad"
    }
}
