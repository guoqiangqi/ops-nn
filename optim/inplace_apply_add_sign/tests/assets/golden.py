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

"""InplaceApplyAddSign 算子测试规范：golden 真值、三方标杆与精度标准。

数学语义（与 TF ResourceApplyAddSign 对齐）：

    m_out   = beta * m + (1 - beta) * grad
    var_out = var - (lr * (alpha + sign_decay * sign(grad) * sign(m_out))) * grad

golden 在调用方传入的精度上计算（框架按用例 dtype 提升输入后调用），
结果以同一精度返回；三方标杆为 TensorFlow ResourceApplyAddSign。
"""

__spec__ = {
    "inplace_apply_add_sign": "InplaceApplyAddSignKernelSpec",
    "InplaceApplyAddSign": "InplaceApplyAddSignKernelSpec",
    "tf.raw_ops.ResourceApplyAddSign": "InplaceApplyAddSignTfSpec",
}

_L2 = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
}

_L1 = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(x):
    """torch.Tensor / numpy 数组 / python 标量统一转 torch 张量，保持传入精度。"""
    import torch

    if isinstance(x, torch.Tensor):
        return x
    import numpy as np

    if isinstance(x, np.ndarray):
        if x.dtype.name == "bfloat16":
            # numpy 无原生 bf16 承载，按 int16 位视图还原位型
            return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).view(
                torch.bfloat16
            )
        return torch.from_numpy(np.ascontiguousarray(x))
    return torch.as_tensor(x)


def _to_numpy(t):
    """torch 张量转 numpy；bf16 无 numpy 原生承载，交回调用框架按位型处理。"""
    import torch

    if t.dtype == torch.bfloat16:
        return t
    return t.detach().cpu().numpy()


def _compute(var, m, lr, alpha, sign_decay, beta, grad):
    """核心公式，在传入精度上按 kernel 结合序计算。

    m_out   = beta * m + (1 - beta) * grad
    var_out = var - (lr * (alpha + sign_decay * sign(grad) * sign(m_out))) * grad
    """
    import torch

    v = _to_torch(var)
    mm = _to_torch(m)
    g = _to_torch(grad)
    lr_s = _to_torch(lr)
    alpha_s = _to_torch(alpha)
    sd_s = _to_torch(sign_decay)
    beta_s = _to_torch(beta)

    m_out = beta_s * mm + (1.0 - beta_s) * g
    sign_term = torch.sign(g) * torch.sign(m_out)
    update = alpha_s + sd_s * sign_term
    var_out = v - (lr_s * update) * g
    return var_out, m_out


def kernel_golden(var, m, lr, alpha, sign_decay, beta, grad, **kwargs):
    """Kernel/GEIR 流程：numpy 入参，torch 计算后转回 numpy（保持提升精度）。"""
    var_out, m_out = _compute(var, m, lr, alpha, sign_decay, beta, grad)
    return [_to_numpy(var_out), _to_numpy(m_out)]


def tf_golden(var, m, lr, alpha, sign_decay, beta, grad, use_locking=False, **kwargs):
    """TF E2E 流程：torch.Tensor 入参，返回同精度真值。"""
    del use_locking, kwargs
    var_out, m_out = _compute(var, m, lr, alpha, sign_decay, beta, grad)
    return [var_out, m_out]


def _get_args(args, kwargs):
    """从位置参数或 kwargs 中按别名取 7 个入参（kwargs 优先，按名绑定稳定）。"""
    names = ("var", "m", "lr", "alpha", "sign_decay", "beta", "grad")
    vals = []
    for i, name in enumerate(names):
        if name in kwargs:
            vals.append(kwargs[name])
        elif i < len(args):
            vals.append(args[i])
        else:
            raise ValueError(f"Missing argument: {name}")
    return vals


def _xpu_to_numpy(x):
    """torch.Tensor / tf 张量 / numpy 统一转 numpy。"""
    import numpy as np

    if hasattr(x, "detach"):
        import torch

        t = x.detach().cpu()
        if t.dtype == torch.bfloat16:
            return t.to(torch.float32).numpy()
        return t.numpy()
    if hasattr(x, "numpy"):
        try:
            return x.numpy()
        except Exception:
            pass
    return np.asarray(x)


class _TfRawAddSign:
    """TensorFlow ResourceApplyAddSign 参考实现（独立进程执行，资源句柄语义）。"""

    def __call__(instance, *args, **kwargs):
        import numpy as np
        import tensorflow as tf

        var, m, lr, alpha, sign_decay, beta, grad = _get_args(args, kwargs)

        v_np = _xpu_to_numpy(var).astype(np.float32)
        m_np = _xpu_to_numpy(m).astype(np.float32)
        g_np = _xpu_to_numpy(grad).astype(np.float32)
        lr_np = float(np.asarray(_xpu_to_numpy(lr), dtype=np.float64).reshape(-1)[0])
        alpha_np = float(
            np.asarray(_xpu_to_numpy(alpha), dtype=np.float64).reshape(-1)[0]
        )
        sd_np = float(
            np.asarray(_xpu_to_numpy(sign_decay), dtype=np.float64).reshape(-1)[0]
        )
        beta_np = float(
            np.asarray(_xpu_to_numpy(beta), dtype=np.float64).reshape(-1)[0]
        )
        ori_dtype = np.asarray(_xpu_to_numpy(var)).dtype

        var_var = tf.Variable(v_np, dtype=tf.float32)
        m_var = tf.Variable(m_np, dtype=tf.float32)

        tf.raw_ops.ResourceApplyAddSign(
            var=var_var.handle,
            m=m_var.handle,
            lr=tf.constant(lr_np, dtype=tf.float32),
            alpha=tf.constant(alpha_np, dtype=tf.float32),
            sign_decay=tf.constant(sd_np, dtype=tf.float32),
            beta=tf.constant(beta_np, dtype=tf.float32),
            grad=tf.constant(g_np, dtype=tf.float32),
            use_locking=False,
        )

        return [var_var.numpy().astype(ori_dtype), m_var.numpy().astype(ori_dtype)]


class InplaceApplyAddSignKernelSpec:
    """Kernel/GEIR 通路测试规范。"""

    golden = staticmethod(kernel_golden)
    third_party = {
        "tf": _TfRawAddSign,
    }
    tolerance = _L2


class InplaceApplyAddSignTfSpec:
    """TF E2E 通路测试规范。"""

    golden = staticmethod(tf_golden)
    third_party = {
        "tf": _TfRawAddSign,
    }
    tolerance = _L1
