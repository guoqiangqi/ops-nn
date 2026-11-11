#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
InplaceApplyAddSign（旧名 ApplyAddSign）kernel golden。

== 实现策略 ==

NumPy 按 spec 公式计算真值；对标竞品 API
``tf.raw_ops.ResourceApplyAddSign``（spec ``reference_oracle`` 钉定的参考
实现，TF2 eager 经变量句柄执行）经 ``third_party`` 声明式引用
（由比对框架在独立环境执行三方比对），本文件不直接调用竞品框架。

== 公式 ==

    m_out   = beta * m + (1 - beta) * grad
              （求值用稳定结合序 grad + beta * (m - grad)，代数等价）
    sgn_g   = sign(grad)    # sign(NaN)=0（对齐设备 AscendC::Sign 比较选择语义；
                            # numpy.sign 对 NaN 返回 NaN，须显式改写）
    sgn_m   = sign(m_out)
    var_out = var - lr * (alpha + sign_decay * sgn_g * sgn_m) * grad

精度口径：按收到的输入精度计算（比对框架提升精度后调用），输出即
真值，不回投原生 dtype；输出 dtype 的表示精度差由容差吸收。
bfloat16 无 NumPy 原生对应，按提升语义升 float32 计算，位级转换
留在框架侧。

== 输入顺序（与 CSV input_dtypes 一致）==

    [0] var        : tensor, fp16/fp32/bf16, shape=S
    [1] m          : tensor, 同 dtype, shape=S
    [2] lr         : 标量 tensor, 同 dtype, rank=0 或 (1,)
    [3] alpha      : 标量 tensor, 同 dtype, rank=0 或 (1,)
    [4] sign_decay : 标量 tensor, 同 dtype, rank=0 或 (1,)
    [5] beta       : 标量 tensor, 同 dtype, rank=0 或 (1,)
    [6] grad       : tensor, 同 dtype, shape=S

== 输出 ==

    [var_out, m_out]：双输出，与 var/m 同 shape。

本算子由 ApplyAddSign 更名而来，新旧算子名及各通路 API 键均注册至
同一 TestSpec；golden 不承担 shape/dtype 校验职责（属算子宿主层）。
"""

import numpy as np

__spec__ = {
    "inplace_apply_add_sign": "ApplyAddSignTestSpec",
    "InplaceApplyAddSign": "ApplyAddSignTestSpec",
    "apply_add_sign": "ApplyAddSignTestSpec",
    "tf.raw.ops.ResourceApplyAddSign": "ApplyAddSignTestSpec",
    "tf.raw_ops.ResourceApplyAddSign": "ApplyAddSignTestSpec",
    # TF plugin-op 官方 API 身份（npu_device.gen_npu_ops.*）——TF 通路看护
    # 用例 api_name 投影键注册（注册面别名，计算与容差零变更）
    "npu_device.gen_npu_ops.inplace_apply_add_sign": "ApplyAddSignTestSpec",
}

# 计算类浮点算子: 三方比对标准 cross_check——TTK 将 level L1 解为 mare/mere/rmse
# 三比值预设并叠加逐 dtype small_value 表（level 系比对核心消费的判据选择器，
# 不消费下方数值键）。tolerance 数值键逐 dtype 镜像算子规格 numerical_tolerance
# 口径（bfloat16 4e-03 / float16 1e-03 / float32 1e-05，metric max_relative），
# 作为规格侧精度口径在 golden 侧的承载，不改变比对判据。
_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1", "tolerance": 1e-05},
    "float16": {"standard": "cross_check", "level": "L1", "tolerance": 1e-03},
    "bfloat16": {"standard": "cross_check", "level": "L1", "tolerance": 4e-03},
}


def _to_numpy(x):
    """torch.Tensor / tf.EagerTensor / numpy 数组 / python 标量统一转 numpy。

    保留收到精度（比对框架提升后的 dtype 原样进入计算）；
    torch bfloat16 无 numpy 对应，先在 torch 侧升 float32。
    """
    if hasattr(x, "detach"):  # torch.Tensor
        t = x.detach().cpu()
        if str(t.dtype) == "torch.bfloat16":
            import torch

            t = t.to(torch.float32)
        return t.numpy()
    if hasattr(x, "numpy"):  # tf.EagerTensor
        try:
            return x.numpy()
        except Exception:
            pass
    return np.asarray(x)


def _sign(x):
    """sign(x): +1 / 0 / -1；sign(NaN)=0（对齐设备 AscendC::Sign 比较选择语义
    Select(+1,Select(-1,0,x<0),x>0)，IEEE 无序比较 NaN 两侧皆假→0，README 约束节
    同款声明；numpy.sign 对 NaN 返回 NaN，须显式改写）。"""
    return np.where(np.isnan(x), np.array(0.0, dtype=x.dtype), np.sign(x))


def _apply_add_sign_numpy(var, m, lr, alpha, sign_decay, beta, grad):
    """NumPy 真值实现：按收到精度计算，输出不回投原生 dtype。

    m_out   = grad + beta * (m - grad)   [ = beta*m + (1-beta)*grad 稳定结合序 ]
    var_out = var - lr * (alpha + sign_decay * sign(grad) * sign(m_out)) * grad
    """
    v = _to_numpy(var)
    mm = _to_numpy(m)
    g = _to_numpy(grad)

    compute_dtype = v.dtype
    if compute_dtype.name == "bfloat16":
        compute_dtype = np.float32
    v = np.asarray(v, dtype=compute_dtype)
    mm = np.asarray(mm, dtype=compute_dtype)
    g = np.asarray(g, dtype=compute_dtype)
    lr_s = np.asarray(_to_numpy(lr), dtype=compute_dtype)
    alpha_s = np.asarray(_to_numpy(alpha), dtype=compute_dtype)
    sd_s = np.asarray(_to_numpy(sign_decay), dtype=compute_dtype)
    beta_s = np.asarray(_to_numpy(beta), dtype=compute_dtype)

    # 稳定结合序（代数等价 beta*m + (1-beta)*grad = grad + beta*(m-grad)）：
    # naive 序在大幅值域的两路大数乘积相消点失真（beta=m=grad=2^120 时 BF16 路
    # 实测 NaN / FP32 路 3e38→0.0 而精确值可表示）；稳定序先做 m-grad 消主项，
    # 两域均恢复精确值。
    m_out = g + beta_s * (mm - g)
    sign_gm = _sign(g) * _sign(m_out)
    var_out = v - lr_s * (alpha_s + sd_s * sign_gm) * g
    return var_out, m_out


def apply_add_sign_golden(var, m, lr, alpha, sign_decay, beta, grad, **kwargs):
    """golden 入口：kernel/GEIR 通路 numpy 进出；aclnn/e2e 通路 torch.Tensor 进出。

    标量输入接受 rank=0 或 (1,)；attrs（如 use_locking，不影响计算）经
    **kwargs 透传；空 Tensor 无计算直通（shape 保持）。
    """
    del kwargs

    was_torch = hasattr(var, "detach")
    v = _to_numpy(var)
    mm = _to_numpy(m)

    if v.size == 0:
        var_out, m_out = np.array(v), np.array(mm)
    else:
        var_out, m_out = _apply_add_sign_numpy(
            var, m, lr, alpha, sign_decay, beta, grad
        )

    if was_torch:
        import torch

        device = var.device
        return [
            torch.from_numpy(var_out).to(device),
            torch.from_numpy(m_out).to(device),
        ]
    return [var_out, m_out]


class _ResourceApplyAddSignReference:
    """TensorFlow 参考实现：经 tf.Variable 句柄执行 tf.raw_ops.ResourceApplyAddSign。

    Resource 变体按 TF2 eager 语义以资源句柄入参、原地更新 var/m 且无返回值；
    此处以输入张量构造变量、执行后回读，产出与比对链契约一致的
    [var_out, m_out] 双输出。标量入参按该 API 约束以真 0-d 张量传入
    （rank-1 单元素形态先行 reshape）。
    """

    def __call__(
        self, var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs
    ):
        del kwargs
        import tensorflow as tf

        def to_scalar(value):
            tensor = tf.convert_to_tensor(value)
            if tensor.shape.rank is not None and tensor.shape.rank > 0:
                tensor = tf.reshape(tensor, [])
            return tensor

        var_variable = tf.Variable(tf.convert_to_tensor(var))
        m_variable = tf.Variable(tf.convert_to_tensor(m))
        tf.raw_ops.ResourceApplyAddSign(
            var=var_variable.handle,
            m=m_variable.handle,
            lr=to_scalar(lr),
            alpha=to_scalar(alpha),
            sign_decay=to_scalar(sign_decay),
            beta=to_scalar(beta),
            grad=tf.convert_to_tensor(grad),
            use_locking=bool(use_locking),
        )
        return [var_variable.numpy(), m_variable.numpy()]


class ApplyAddSignTestSpec:
    """InplaceApplyAddSign（旧名 ApplyAddSign）TestSpec。

    - 注册键：GE snake_case / GE 类型名 / 旧名 / e2e(TF) api 双形态
      （点分 tf.raw.ops.* 与下划线 tf.raw_ops.* 并存——e2e 件 api_name 下划线
      形态经 TTK SpecLoader 精确匹配命中注册键）；
    - golden 参数名与顺序 = spec inputs / GE 原型（var, m, lr, alpha,
      sign_decay, beta, grad，不含输出）；
    - 三方比对来源经 third_party 声明式引用（独立环境执行）：绑定
      tf.raw_ops.ResourceApplyAddSign（spec reference_oracle 钉定的参考
      实现；资源变体经变量句柄在 TF2 eager 可执行，原地更新 var/m 后回读，
      产出 [var_out, m_out] 双输出，与比对链契约适配）。
    """

    golden = staticmethod(apply_add_sign_golden)
    third_party = {"tf": _ResourceApplyAddSignReference}
    tolerance = _TOLERANCE
