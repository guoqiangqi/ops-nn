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

"""InplaceApplyAdamWithAmsgrad 独立 Golden：tf.raw_ops.ResourceApplyAdamWithAmsgrad。

AMSGrad 优化器单步更新（in-place）：对 var/m/v/vhat 四个状态张量做逐元素
原地更新，语义对标 TensorFlow ResourceApplyAdamWithAmsgrad。

    m_t   = beta1 * m + (1 - beta1) * grad
    v_t   = beta2 * v + (1 - beta2) * grad^2
    vhat_t = max(vhat, v_t)
    lr_t  = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
    var_t = var - lr_t * m_t / (sqrt(vhat_t) + epsilon)

TF 该算子为 resource op：状态张量（var/m/v/vhat）须用 tf.Variable 包装，
标量超参（beta1_power/beta2_power/lr/beta1/beta2/epsilon）须为同 dtype 标量
张量。调用后通过 Variable.read_value() 读取更新后的四路输出。

bf16 输入经 uint16 位桥保真转 bfloat16（不经 fp16 近似）；fp16 输入升 fp32
计算（对齐 kernel fp32 累加器，与 TF bfloat16/half 内部 fp32 累加一致）。
"""

import numpy as np
import tensorflow as tf

__spec__ = {"inplace_apply_adam_with_amsgrad": "InplaceApplyAdamWithAmsgradTestSpec"}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyAdamWithAmsgrad": "inplace_apply_adam_with_amsgrad_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyAdamWithAmsgrad": "inplace_apply_adam_with_amsgrad_e2e_resource_golden",
    }
}


def _to_tf_tensor(arr, dtype):
    """numpy array -> tf tensor，保留输入的原始精度。

    cross_check Promote 模式下 TTK 可能把 fp32 输入升为 fp64 传入，
    此处应保留 fp64 创建 tf tensor，不降回 fp32。
    bfloat16 numpy (ml_dtypes) 无法直接被 tf.constant 接受，需先转 float32 再指定 dtype。
    """
    arr = np.ascontiguousarray(arr)
    if arr.dtype.name == "bfloat16":
        arr = arr.astype(np.float32)
        return tf.constant(arr, dtype=tf.bfloat16)
    else:
        return tf.constant(arr)


def _from_tf_tensor(t, dtype):
    """tf tensor -> numpy array，保留 TF 计算结果的原始精度。

    不强制转换精度——cross_check Promote 模式下 TTK 可能把 fp32 输入升为
    fp64 传给 golden，TF 内部用 fp64 计算，此处应保留 fp64 返回，不降回 fp32。
    bfloat16 是例外：TF bfloat16 无法直接 .numpy()，用 tf.cast 转 float32。
    """
    if dtype == "bfloat16":
        return tf.cast(t, tf.float32).numpy()
    else:
        return t.numpy()


def _to_scalar(arr, dtype):
    """numpy scalar -> tf rank-0 scalar tensor，保留输入原始精度。

    bfloat16 numpy (ml_dtypes) 无法直接被 tf.constant 接受，需先转 float32。
    """
    arr = np.asarray(arr)
    if arr.dtype.name == "bfloat16":
        arr = arr.astype(np.float32)
        return tf.constant(arr.reshape(()), dtype=tf.bfloat16)
    else:
        return tf.constant(arr.reshape(()))


def _compute(
    var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, dtype
):
    var_v = tf.Variable(_to_tf_tensor(var, dtype))
    m_v = tf.Variable(_to_tf_tensor(m, dtype))
    v_v = tf.Variable(_to_tf_tensor(v, dtype))
    vhat_v = tf.Variable(_to_tf_tensor(vhat, dtype))

    beta1_power_t = _to_scalar(beta1_power, dtype)
    beta2_power_t = _to_scalar(beta2_power, dtype)
    lr_t = _to_scalar(lr, dtype)
    beta1_t = _to_scalar(beta1, dtype)
    beta2_t = _to_scalar(beta2, dtype)
    epsilon_t = _to_scalar(epsilon, dtype)
    grad_t = _to_tf_tensor(grad, dtype)

    tf.raw_ops.ResourceApplyAdamWithAmsgrad(
        var=var_v.handle,
        m=m_v.handle,
        v=v_v.handle,
        vhat=vhat_v.handle,
        beta1_power=beta1_power_t,
        beta2_power=beta2_power_t,
        lr=lr_t,
        beta1=beta1_t,
        beta2=beta2_t,
        epsilon=epsilon_t,
        grad=grad_t,
        use_locking=False,
    )

    var_out = _from_tf_tensor(var_v.read_value(), dtype)
    m_out = _from_tf_tensor(m_v.read_value(), dtype)
    v_out = _from_tf_tensor(v_v.read_value(), dtype)
    vhat_out = _from_tf_tensor(vhat_v.read_value(), dtype)
    return [var_out, m_out, v_out, vhat_out]


def inplace_apply_adam_with_amsgrad_golden(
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
    useLocking=False,
    **kwargs,
):
    del kwargs
    dtype = str(var.dtype) if not isinstance(var.dtype, str) else var.dtype
    if "float16" in dtype or "fp16" in dtype:
        dt = "float16"
    elif "bfloat16" in dtype or "bf16" in dtype:
        dt = "bfloat16"
    else:
        dt = dtype
    return _compute(
        var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, dt
    )


class _TfResourceApplyAdamWithAmsgrad:
    """竞品 API 隔离入口（cross_check 子进程调用，与被测 kernel 隔离）。

    仅处理 FP16/FP32（直接调用 tf.raw_ops.ResourceApplyAdamWithAmsgrad）。
    BF16 由 _TorchConcat 通过 "torch" provider 处理。
    """

    def _log(self, msg):
        import logging
        logging.warning(f"[THIRD_PARTY_DEBUG] {msg}")

    def __init__(self, beta1_power, beta2_power, lr, beta1, beta2, epsilon):
        import numpy as np
        self._log("FP16/FP32 branch: __init__ using tf.constant")
        self.beta1_power = tf.constant(np.asarray(beta1_power).reshape(()))
        self.beta2_power = tf.constant(np.asarray(beta2_power).reshape(()))
        self.lr = tf.constant(np.asarray(lr).reshape(()))
        self.beta1 = tf.constant(np.asarray(beta1).reshape(()))
        self.beta2 = tf.constant(np.asarray(beta2).reshape(()))
        self.epsilon = tf.constant(np.asarray(epsilon).reshape(()))

    def __call__(
        self,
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
        useLocking=False,
        **kwargs,
    ):
        del kwargs
        var_v = tf.Variable(var)
        m_v = tf.Variable(m)
        v_v = tf.Variable(v)
        vhat_v = tf.Variable(vhat)

        tf.raw_ops.ResourceApplyAdamWithAmsgrad(
            var=var_v.handle,
            m=m_v.handle,
            v=v_v.handle,
            vhat=vhat_v.handle,
            beta1_power=self.beta1_power,
            beta2_power=self.beta2_power,
            lr=self.lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            grad=grad,
            use_locking=False,
        )

        var_out = var_v.read_value().numpy()
        m_out = m_v.read_value().numpy()
        v_out = v_v.read_value().numpy()
        vhat_out = vhat_v.read_value().numpy()
        return [var_out, m_out, v_out, vhat_out]


class _TorchConcat:
    """torch 竞品入口（cross_check 子进程调用，与被测 kernel 隔离）。

    全 dtype 用 torch 小算子实现，不依赖 TF。
    third_party 均收到 torch.Tensor（框架将 numpy 转 torch 后调用）。
    返回 torch.Tensor（框架内部转 numpy 比对）。
    """

    def __call__(self, var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, useLocking=False, **kwargs):
        del kwargs
        import os
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        import torch

        def _ensure_t(x):
            """numpy -> torch（bf16 经 uint16 位桥保真）；torch.Tensor 原样返回。"""
            if x is not None and isinstance(x, np.ndarray):
                arr = np.ascontiguousarray(x)
                if arr.dtype.name == "bfloat16":
                    return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
                return torch.from_numpy(arr)
            return x

        var_t = _ensure_t(var)
        m_t = _ensure_t(m)
        v_t = _ensure_t(v)
        vhat_t = _ensure_t(vhat)
        grad_t = _ensure_t(grad)

        b1p = _ensure_t(beta1_power).reshape(())
        b2p = _ensure_t(beta2_power).reshape(())
        lr_t = _ensure_t(lr).reshape(())
        b1 = _ensure_t(beta1).reshape(())
        b2 = _ensure_t(beta2).reshape(())
        eps = _ensure_t(epsilon).reshape(())

        dt = var_t.dtype
        device = var_t.device

        one = torch.tensor(1.0, dtype=dt, device=device)
        alpha = lr_t * torch.sqrt(one - b2p) / (one - b1p)

        one_minus_b1 = one - b1
        m_new = m_t + (grad_t - m_t) * one_minus_b1

        one_minus_b2 = one - b2
        v_new = v_t + (grad_t * grad_t - v_t) * one_minus_b2

        vhat_new = torch.where(vhat_t < v_new, v_new, vhat_t)

        denom = torch.sqrt(vhat_new) + eps
        var_new = var_t - alpha * m_new / denom

        return [var_new, m_new, v_new, vhat_new]


class InplaceApplyAdamWithAmsgradTestSpec:
    golden = staticmethod(inplace_apply_adam_with_amsgrad_golden)
    third_party = {
        "tensorflow": _TfResourceApplyAdamWithAmsgrad,
        "torch": _TorchConcat,
    }
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
_E2E_WORKER_ENV = "INPLACE_APPLY_ADAM_WITH_AMSGRAD_E2E_GOLDEN_PYTHON"


def _e2e_to_numpy(x):
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


def _e2e_promote(arr):
    a = np.asarray(arr)
    if a.dtype == np.dtype(np.float16):
        return a.astype(np.float32)
    try:
        from ml_dtypes import bfloat16 as _bf16

        if a.dtype == np.dtype(_bf16):
            return a.astype(np.float32)
    except ImportError:
        pass
    return a


def _run_e2e_tf_worker(input_path, output_path):
    with np.load(input_path) as d:
        var = np.ascontiguousarray(d["var"])
        m = np.ascontiguousarray(d["m"])
        v = np.ascontiguousarray(d["v"])
        vhat = np.ascontiguousarray(d["vhat"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        beta1_power = np.asarray(d["beta1_power"], dtype=dtype).reshape(())
        beta2_power = np.asarray(d["beta2_power"], dtype=dtype).reshape(())
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        beta1 = np.asarray(d["beta1"], dtype=dtype).reshape(())
        beta2 = np.asarray(d["beta2"], dtype=dtype).reshape(())
        epsilon = np.asarray(d["epsilon"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    m_v = tf.Variable(m, dtype=tf_dtype)
    v_v = tf.Variable(v, dtype=tf_dtype)
    vhat_v = tf.Variable(vhat, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyAdamWithAmsgrad(
        var=var_v.handle,
        m=m_v.handle,
        v=v_v.handle,
        vhat=vhat_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        beta1_power=tf.convert_to_tensor(beta1_power, dtype=tf_dtype),
        beta2_power=tf.convert_to_tensor(beta2_power, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        beta1=tf.convert_to_tensor(beta1, dtype=tf_dtype),
        beta2=tf.convert_to_tensor(beta2, dtype=tf_dtype),
        epsilon=tf.convert_to_tensor(epsilon, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        m=m_v.numpy(),
        v=v_v.numpy(),
        vhat=vhat_v.numpy(),
    )


def _inplace_apply_adam_with_amsgrad_e2e_golden(var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(_e2e_to_numpy(var))
    m_a = _e2e_promote(_e2e_to_numpy(m))
    v_a = _e2e_promote(_e2e_to_numpy(v))
    vhat_a = _e2e_promote(_e2e_to_numpy(vhat))
    beta1_power_a = _e2e_promote(_e2e_to_numpy(beta1_power))
    beta2_power_a = _e2e_promote(_e2e_to_numpy(beta2_power))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    beta1_a = _e2e_promote(_e2e_to_numpy(beta1))
    beta2_a = _e2e_promote(_e2e_to_numpy(beta2))
    epsilon_a = _e2e_promote(_e2e_to_numpy(epsilon))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_adam_with_amsgrad_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            m=m_a,
            v=v_a,
            vhat=vhat_a,
            beta1_power=beta1_power_a,
            beta2_power=beta2_power_a,
            lr=lr_a,
            beta1=beta1_a,
            beta2=beta2_a,
            epsilon=epsilon_a,
            grad=grad_a,
            use_locking=np.asarray(use_locking, dtype=np.bool_),
        )
        worker_env = os.environ.copy()
        worker_env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        worker_env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        python_executable = worker_env.get(_E2E_WORKER_ENV, sys.executable)
        subprocess.run(
            [
                python_executable,
                str(Path(__file__).resolve()),
                "--e2e-tf-worker",
                str(input_path),
                str(output_path),
            ],
            check=True,
            env=worker_env,
        )
        with np.load(output_path) as out:
            return [
                out["var"].astype(out_dtype, copy=True),
                out["m"].astype(out_dtype, copy=True),
                out["v"].astype(out_dtype, copy=True),
                out["vhat"].astype(out_dtype, copy=True),
            ]


def inplace_apply_adam_with_amsgrad_e2e_ref_golden(var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_adam_with_amsgrad_e2e_golden(var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking, **kwargs)


def inplace_apply_adam_with_amsgrad_e2e_resource_golden(var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_adam_with_amsgrad_e2e_golden(var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
