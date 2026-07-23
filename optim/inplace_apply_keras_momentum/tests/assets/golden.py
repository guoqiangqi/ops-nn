#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in
# compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
InplaceApplyKerasMomentum golden function using TensorFlow.

直接调用 tf.raw_ops.ResourceApplyKerasMomentum 作为 golden reference，
对标 TensorFlow 框架原生实现。

Golden 公式（Keras Momentum 语义，由 TF op 内部实现）:
    标准模式:
        accum_new = momentum * accum - lr * grad
        var_new   = var + accum_new
    Nesterov 模式:
        accum_new = momentum * accum - lr * grad
        var_new   = var + momentum * accum_new - lr * grad

输入（5 个，位置参数顺序与 CSV input_shapes 一致）:
    var, accum, lr, grad, momentum
    - var/accum/grad: FP32/FP16/BF16, ND, 三者 shape 一致
    - lr/momentum:    FP32 固定, 标量 (shape=())

输出（2 个，与 output_shapes 顺序一致）:
    var_out, accum_out  （与输入 var/accum 同 shape 同 dtype，inplace 语义）

实现要点:
    - 直接调用 tf.raw_ops.ResourceApplyKerasMomentum（TF 原生算子）
    - 在 var 原始 dtype 下计算（FP16/BF16 原生精度，不升 FP32）
    - TF op 要求 var/accum/lr/grad/momentum 同 dtype，lr/momentum 从 FP32 转 var dtype
    - BF16-as-void 输入先转 FP32 再由 TF 转 BF16（无损往返）
    - use_locking 传递给 TF op（不影响数值，仅控制并发）

用法: TTK kernel mode 通过 --plugin 参数加载本文件。
      golden 函数由 ttk 框架以 golden_func(*input_arrays, **kwargs) 形式调用，
      其中 input_arrays 为 5 个输入 numpy 数组，kwargs 含 use_nesterov/use_locking
      及若干 context 信息（short_soc_version/testcase_name 等，由 **kwargs 吸收）。
"""

import numpy as np
import tensorflow as tf

__golden__ = {
    "kernel": {
        "inplace_apply_keras_momentum": "inplace_apply_keras_momentum_golden"
    }
}


def _resolve_tf_dtype(np_arr):
    """从 numpy 数组推断 TF dtype，处理 BF16-as-void。"""
    arr = np.asarray(np_arr)
    dt_str = str(arr.dtype)
    if "bfloat16" in dt_str:
        return tf.bfloat16
    if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
        return tf.bfloat16
    if "float16" in dt_str:
        return tf.float16
    if "float64" in dt_str:
        return tf.float64
    return tf.float32


def _to_bridge_numpy(arr, tf_dtype):
    """将任意 dtype 的 numpy 数组转为中间 numpy dtype，供 TF Variable/constant 创建。

    BF16-as-void: 转 float32（BF16 ⊂ FP32，无损）。
    float64 (Promote mode): 保持 float64。
    其他: 转 float32（FP16/BF16 ⊂ FP32，无损）。
    """
    a = np.asarray(arr)
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        u16 = a.view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        f32 = u32.view(np.float32).copy()
        if tf_dtype == tf.float64:
            return f32.astype(np.float64)
        return f32
    if tf_dtype == tf.float64:
        return np.asarray(a, dtype=np.float64)
    return np.asarray(a, dtype=np.float32)


def inplace_apply_keras_momentum_golden(var, accum, lr, grad, momentum,
                                        *, use_nesterov=False, use_locking=False,
                                        **kwargs):
    """
    InplaceApplyKerasMomentum golden 实现（TensorFlow 原生算子）。

    参数:
        var: numpy array, 待更新变量（FP32/FP16/BF16）
        accum: numpy array, 动量累加器（同 var dtype/shape）
        lr: numpy array (scalar), 学习率（CSV 中为 FP32）
        grad: numpy array, 梯度（同 var dtype/shape）
        momentum: numpy array (scalar), 动量系数（CSV 中为 FP32）
        use_nesterov: bool, 是否使用 Nesterov 动量（来自 CSV attributes）
        use_locking: bool, 是否加锁（传递给 TF op，不影响数值）
        **kwargs: 吸收 ttk 传入的 context 信息（testcase_name/soc_version 等）

    返回:
        (var_out, accum_out): 两个 numpy array，与输入 var/accum 同 shape 同 dtype
    """
    tf_dtype = _resolve_tf_dtype(var)

    # TF op 要求 var/accum/lr/grad/momentum 同 dtype
    # 先转中间 numpy dtype（float32 或 float64），再由 TF 转 target dtype
    var_v = tf.Variable(_to_bridge_numpy(var, tf_dtype), dtype=tf_dtype)
    accum_v = tf.Variable(_to_bridge_numpy(accum, tf_dtype), dtype=tf_dtype)
    lr_t = tf.constant(_to_bridge_numpy(lr, tf_dtype), dtype=tf_dtype)
    grad_t = tf.constant(_to_bridge_numpy(grad, tf_dtype), dtype=tf_dtype)
    mom_t = tf.constant(_to_bridge_numpy(momentum, tf_dtype), dtype=tf_dtype)

    # 直接调用 TensorFlow 原生算子（in-place 更新 Variable）
    tf.raw_ops.ResourceApplyKerasMomentum(
        var=var_v.handle,
        accum=accum_v.handle,
        lr=lr_t,
        grad=grad_t,
        momentum=mom_t,
        use_locking=bool(use_locking),
        use_nesterov=bool(use_nesterov),
    )

    return var_v.numpy(), accum_v.numpy()
