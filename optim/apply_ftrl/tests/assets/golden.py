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
#
# apply_ftrl (V1) CPU golden —— ttk Kernel 流程自定义 golden 插件。
#
# 任务性质：atvoss/DAG -> RegBase 手写 kernel 改写，功能/接口/dtype/精度语义不变。
# 本 golden 严格对齐 op_kernel/arch35/apply_ftrl_dag.h 的计算顺序与 spec.yaml
# math_semantics.formula（V1，**无 l2_shrinkage**；accum/accum_new 直接取幂，**不取 abs**）。
#
# 数值稳定性（spec.numerical_stability.internal_fp32_compute）：
#   全 dtype（fp32/fp16/bf16）内部全程 float32 计算（对齐 DAG T=float），
#   fp16/bf16 输入先 Cast->fp32，末尾再 Cast 回原 dtype 输出。
#
# 输入顺序（op_host/apply_ftrl_def.cpp）：
#   var, accum, linear, grad, lr, l1, l2, lr_power
# 输出（in-place 写回 var/accum/linear，output_inplace_indexes=(0,1,2)）：
#   [var_out, accum_out, linear_out]

import numpy as np


# ttk Kernel 流程 golden 插件注册（op_name = "apply_ftrl"）。
__golden__ = {"kernel": {"apply_ftrl": "apply_ftrl_golden"}}


def _scalar_f32(x):
    """把 0-D / size-1 标量张量取出为 python float，再落到 float32。"""
    return np.float32(float(np.asarray(x).astype(np.float32).flat[0]))


def apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
    """
    FTRL-proximal (V1) 权重更新 golden，内部全程 float32，计算顺序严格对齐原 DAG。

    公式（逐元素）：
        accum_new       = accum + grad * grad
        index           = -lr_power
        accum_new_power = accum_new ** index
        accum_power     = accum ** index
        linear_new      = linear + grad - (accum_new_power - accum_power) * var / lr
        quadratic       = accum_new_power / lr + 2 * l2
        sign(linear_new)= (linear_new > 0) - (linear_new < 0)
        var_out         = (|linear_new| > l1) ? (sign*l1 - linear_new) / quadratic : 0
        accum_out       = accum_new
        linear_out      = linear_new

    返回：[var_out, accum_out, linear_out]（均为原 dtype）。
    """
    input_dtype = var.dtype

    # 空 tensor（N=0）直接返回，不产生计算（spec boundary B2 / returns_empty）。
    if np.asarray(var).size == 0:
        return [
            np.asarray(var).astype(input_dtype),
            np.asarray(accum).astype(input_dtype),
            np.asarray(linear).astype(input_dtype),
        ]

    # 张量输入统一升 float32（fp16/bf16 -> fp32；fp32 保持）。
    var_f = np.asarray(var).astype(np.float32)
    accum_f = np.asarray(accum).astype(np.float32)
    linear_f = np.asarray(linear).astype(np.float32)
    grad_f = np.asarray(grad).astype(np.float32)

    # 标量输入（0-D）升 float32，逐元素复用（scalar broadcast，非张量间广播）。
    lr_f = _scalar_f32(lr)
    l1_f = _scalar_f32(l1)
    l2_f = _scalar_f32(l2)
    lrp_f = _scalar_f32(lr_power)

    # 1) grad^2 -> accum_new（对齐 OpGradSquare / OpAccumNew）
    grad_sq = (grad_f * grad_f).astype(np.float32)
    accum_new = (accum_f + grad_sq).astype(np.float32)

    # 2) index = lr_power * (-1)（对齐 OpIndex，Muls by -1）
    index = (lrp_f * np.float32(-1.0)).astype(np.float32)

    # 3) 幂：直接对 accum_new / accum 取幂（**不取 abs**，与 DAG OpAccNewPower/OpAccPower 一致）
    accum_new_power = np.power(accum_new, index).astype(np.float32)
    accum_power = np.power(accum_f, index).astype(np.float32)

    # 4) linear_new = linear + grad - (accum_new_power - accum_power) * var / lr
    acc_sub = (accum_new_power - accum_power).astype(np.float32)
    acc_s_mul_var = (acc_sub * var_f).astype(np.float32)
    acc_s_mul_var_div_lr = (acc_s_mul_var / lr_f).astype(np.float32)
    grad_sub = (grad_f - acc_s_mul_var_div_lr).astype(np.float32)
    linear_new = (linear_f + grad_sub).astype(np.float32)

    # 5) sign(linear_new) = (linear_new > 0) - (linear_new < 0)（对齐 DAG Compare/Select 组合，0 处取 0）
    sign_pos = (linear_new > np.float32(0.0)).astype(np.float32)
    sign_neg = (linear_new < np.float32(0.0)).astype(np.float32)
    sign_linear = (sign_pos - sign_neg).astype(np.float32)

    # 6) quadratic = accum_new_power / lr + 2 * l2
    acc_new_power_div = (accum_new_power / lr_f).astype(np.float32)
    quadratic = (acc_new_power_div + np.float32(2.0) * l2_f).astype(np.float32)

    # 7) var_out = (|linear_new| > l1) ? (sign*l1 - linear_new) / quadratic : 0（严格 >，边界取 0 分支）
    x = (sign_linear * l1_f - linear_new).astype(np.float32)
    var_select_true = (x / quadratic).astype(np.float32)
    mask = np.abs(linear_new) > l1_f
    var_out = np.where(mask, var_select_true, np.float32(0.0)).astype(np.float32)

    # 输出 Cast 回原 dtype（fp16/bf16 末尾降精度；fp32 恒等）。
    return [
        var_out.astype(input_dtype),
        accum_new.astype(input_dtype),
        linear_new.astype(input_dtype),
    ]
