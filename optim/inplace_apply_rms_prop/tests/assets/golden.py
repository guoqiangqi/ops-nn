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

"""InplaceApplyRMSProp 测试 golden。

E2E golden（TF通路）：tf.raw_ops.ApplyRMSProp / tf.raw_ops.ResourceApplyRMSProp。
子进程隔离的 TF eager CPU worker 计算参考真值（与 e2e 执行进程完全隔离，
避免 golden 污染 npu_device 会话状态）；FP16/BF16 输入升精度 FP32 计算，
结果回转原 dtype，与 kernel 内部 FP32 计算路径对齐。

kernel golden（GEIR 通路）：torch 参考（函数内惰性导入——torch 与 TF C 扩展
同进程冲突，模块级保持 numpy-only），FP16/BF16 升精度 FP32 计算。
"""

import numpy as np

__spec__ = {"inplace_apply_rms_prop": "InplaceApplyRMSPropKernelSpec"}
__golden__ = {
    "kernel": {"inplace_apply_rms_prop": "inplace_apply_rms_prop_golden"},
    "e2e": {
        "tf.raw_ops.ApplyRMSProp": "inplace_apply_rms_prop_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyRMSProp": "inplace_apply_rms_prop_e2e_resource_golden",
    },
}

_E2E_WORKER_ENV = "INPLACE_APPLY_RMS_PROP_E2E_GOLDEN_PYTHON"

_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


# ---------------------------------------------------------------------------
# E2E golden（TF 通路，ftrl_v2 同款范式）
# ---------------------------------------------------------------------------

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
        ms = np.ascontiguousarray(d["ms"])
        mom = np.ascontiguousarray(d["mom"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        rho = np.asarray(d["rho"], dtype=dtype).reshape(())
        momentum = np.asarray(d["momentum"], dtype=dtype).reshape(())
        epsilon = np.asarray(d["epsilon"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    ms_v = tf.Variable(ms, dtype=tf_dtype)
    mom_v = tf.Variable(mom, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyRMSProp(
        var=var_v.handle,
        ms=ms_v.handle,
        mom=mom_v.handle,
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        rho=tf.convert_to_tensor(rho, dtype=tf_dtype),
        momentum=tf.convert_to_tensor(momentum, dtype=tf_dtype),
        epsilon=tf.convert_to_tensor(epsilon, dtype=tf_dtype),
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        ms=ms_v.numpy(),
        mom=mom_v.numpy(),
    )


def _inplace_apply_rms_prop_e2e_golden(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(var_in)
    ms_a = _e2e_promote(_e2e_to_numpy(ms))
    mom_a = _e2e_promote(_e2e_to_numpy(mom))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    rho_a = _e2e_promote(_e2e_to_numpy(rho))
    momentum_a = _e2e_promote(_e2e_to_numpy(momentum))
    epsilon_a = _e2e_promote(_e2e_to_numpy(epsilon))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_rms_prop_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            ms=ms_a,
            mom=mom_a,
            grad=grad_a,
            lr=lr_a,
            rho=rho_a,
            momentum=momentum_a,
            epsilon=epsilon_a,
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
                out["ms"].astype(out_dtype, copy=True),
                out["mom"].astype(out_dtype, copy=True),
            ]


def inplace_apply_rms_prop_e2e_ref_golden(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_rms_prop_e2e_golden(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking, **kwargs)


def inplace_apply_rms_prop_e2e_resource_golden(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, **kwargs):
    return _inplace_apply_rms_prop_e2e_golden(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking, **kwargs)


# ---------------------------------------------------------------------------
# kernel golden（GEIR 通路）：torch 惰性导入（函数内 import），模块级 numpy-only
# ---------------------------------------------------------------------------

def _dtype_name(value):
    dtype = np.asarray(value).dtype
    return getattr(dtype, "name", str(dtype))


def _numpy_dtype(dtype_name):
    if dtype_name == "bfloat16":
        import ml_dtypes

        return ml_dtypes.bfloat16
    return np.dtype(dtype_name)


def _normalize_dtype_name(dtype):
    if isinstance(dtype, (list, tuple)):
        dtype = dtype[0] if dtype else None
    if dtype is None:
        return None
    name = str(dtype).lower().replace("torch.", "").replace("numpy.", "")
    aliases = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "half": "float16",
        "fp32": "float32",
        "float": "float32",
        "fp64": "float64",
        "double": "float64",
    }
    return aliases.get(name, name)


def _to_torch(value):
    import torch

    array = np.asarray(value)
    if _dtype_name(array) == "bfloat16":
        return torch.from_numpy(np.asarray(array, dtype=np.float32))
    return torch.from_numpy(np.ascontiguousarray(array))


def inplace_apply_rms_prop_golden(var, ms, mom, lr, rho, momentum, epsilon, grad):
    if np.asarray(var).size == 0:
        return [np.asarray(value).copy() for value in (var, ms, mom)]

    target_dtype_name = _dtype_name(var)
    var_tensor, ms_tensor, mom_tensor, grad_tensor = map(
        _to_torch, (var, ms, mom, grad)
    )
    scalar_tensors = tuple(
        _to_torch(value).reshape(-1)[0] for value in (lr, rho, momentum, epsilon)
    )
    if target_dtype_name in ("float16", "bfloat16"):
        var_tensor = var_tensor.float()
        ms_tensor = ms_tensor.float()
        mom_tensor = mom_tensor.float()
        grad_tensor = grad_tensor.float()
    outputs = _torch_rms_prop(
        var_tensor, ms_tensor, mom_tensor, *scalar_tensors, grad_tensor
    )
    return [
        np.asarray(value.detach().cpu().numpy(), dtype=_numpy_dtype(target_dtype_name))
        for value in outputs
    ]


def _torch_rms_prop(var, ms, mom, lr, rho, momentum, epsilon, grad):
    import torch

    target_dtype = var.dtype
    if target_dtype in (torch.float16, torch.bfloat16):
        var = var.float()
        ms = ms.float()
        mom = mom.float()
        grad = grad.float()

    lr_value = lr.reshape(-1)[0].to(var.dtype)
    rho_value = rho.reshape(-1)[0].to(var.dtype)
    momentum_value = momentum.reshape(-1)[0].to(var.dtype)
    epsilon_value = epsilon.reshape(-1)[0].to(var.dtype)
    epsilon_floor = torch.tensor(
        torch.finfo(torch.float32).tiny, dtype=var.dtype, device=var.device
    )
    epsilon_value = torch.where(
        epsilon_value > epsilon_floor, epsilon_value, epsilon_floor
    )

    ms_out = rho_value * ms + (1.0 - rho_value) * torch.square(grad)
    mom_out = momentum_value * mom + lr_value * grad / torch.sqrt(
        ms_out + epsilon_value
    )
    var_out = var - mom_out
    return [value.to(target_dtype) for value in (var_out, ms_out, mom_out)]


class _TorchRMSPropCompose:
    """Independent third-party leg: a self-contained torch composition that does
    NOT delegate to the CPU golden's ``_torch_rms_prop``. It uses an equivalent
    but different operation order so ``cross_check`` keeps independent
    discrimination instead of comparing the golden against itself."""

    def __init__(self, use_locking=False, **kwargs):
        del use_locking, kwargs

    def __call__(self, var, ms, mom, lr, rho, momentum, epsilon, grad, **kwargs):
        del kwargs
        target_dtype = var.dtype
        if target_dtype in (torch.float16, torch.bfloat16):
            var = var.float()
            ms = ms.float()
            mom = mom.float()
            grad = grad.float()

        lr_value = lr.reshape(-1)[0].to(var.dtype)
        rho_value = rho.reshape(-1)[0].to(var.dtype)
        momentum_value = momentum.reshape(-1)[0].to(var.dtype)
        epsilon_value = epsilon.reshape(-1)[0].to(var.dtype)
        epsilon_floor = torch.tensor(
            torch.finfo(torch.float32).tiny, dtype=var.dtype, device=var.device
        )
        # Keep the documented NaN contract: epsilon <= FLT_MIN (or NaN) clamps to
        # FLT_MIN. torch.where (not torch.maximum) matches the contract, which
        # maps NaN epsilon to the floor instead of propagating NaN.
        epsilon_value = torch.where(
            epsilon_value > epsilon_floor, epsilon_value, epsilon_floor
        )

        ms_out = ms + (1.0 - rho_value) * (grad * grad - ms)
        mom_out = momentum_value * mom + (lr_value * grad) * torch.rsqrt(
            ms_out + epsilon_value
        )
        var_out = var - mom_out
        return [value.to(target_dtype) for value in (var_out, ms_out, mom_out)]


class InplaceApplyRMSPropKernelSpec:
    @staticmethod
    def golden(
        var,
        ms,
        mom,
        lr,
        rho,
        momentum,
        epsilon,
        grad,
        use_locking=False,
        **kwargs,
    ):
        del use_locking
        return inplace_apply_rms_prop_golden(
            var, ms, mom, lr, rho, momentum, epsilon, grad
        )

    third_party = {"torch": _TorchRMSPropCompose}
    tolerance = _TOLERANCE


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden.py is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
