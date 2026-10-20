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

"""E2E golden（TF通路）：tf.raw_ops.ApplyPowerSign / tf.raw_ops.ResourceApplyPowerSign。

子进程隔离的 TF eager CPU worker 计算参考真值（与 e2e 执行进程完全隔离，
避免 golden 污染 npu_device 会话状态）；FP16/BF16 输入升精度 FP32 计算，
结果回转原 dtype，与 kernel 内部 FP32 计算路径对齐（NPU 算子按设计以 FP32
内部计算，ttk 内建"同 API 原生 dtype"golden 在 fp16 舍入/符号边界与其分歧，
故本仓提供升精度 e2e golden）。
"""

import numpy as np

__golden__ = {
    "kernel": {"inplace_apply_power_sign": "inplace_apply_power_sign_golden"},
    "e2e": {
        "tf.raw_ops.ApplyPowerSign": "inplace_apply_power_sign_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyPowerSign": "inplace_apply_power_sign_e2e_resource_golden",
    },
}

_E2E_WORKER_ENV = "INPLACE_APPLY_POWER_SIGN_E2E_GOLDEN_PYTHON"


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
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        logbase = np.asarray(d["logbase"], dtype=dtype).reshape(())
        sign_decay = np.asarray(d["sign_decay"], dtype=dtype).reshape(())
        beta = np.asarray(d["beta"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    m_v = tf.Variable(m, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyPowerSign(
        var=var_v.handle,
        m=m_v.handle,
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        logbase=tf.convert_to_tensor(logbase, dtype=tf_dtype),
        sign_decay=tf.convert_to_tensor(sign_decay, dtype=tf_dtype),
        beta=tf.convert_to_tensor(beta, dtype=tf_dtype),
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(output_path, var=var_v.numpy(), m=m_v.numpy())


def _inplace_apply_power_sign_e2e_golden(var, m, lr, logbase, sign_decay, beta, grad, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(var_in)
    m_a = _e2e_promote(_e2e_to_numpy(m))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    logbase_a = _e2e_promote(_e2e_to_numpy(logbase))
    sign_decay_a = _e2e_promote(_e2e_to_numpy(sign_decay))
    beta_a = _e2e_promote(_e2e_to_numpy(beta))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_power_sign_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            m=m_a,
            grad=grad_a,
            lr=lr_a,
            logbase=logbase_a,
            sign_decay=sign_decay_a,
            beta=beta_a,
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
            ]


def inplace_apply_power_sign_e2e_ref_golden(var, m, lr, logbase, sign_decay, beta, grad, use_locking=False, **kwargs):
    return _inplace_apply_power_sign_e2e_golden(var, m, lr, logbase, sign_decay, beta, grad, use_locking, **kwargs)


def inplace_apply_power_sign_e2e_resource_golden(var, m, lr, logbase, sign_decay, beta, grad, use_locking=False, **kwargs):
    return _inplace_apply_power_sign_e2e_golden(var, m, lr, logbase, sign_decay, beta, grad, use_locking, **kwargs)


def inplace_apply_power_sign_golden(
    var, m, lr, logbase, sign_decay, beta, grad, use_locking: bool = False, **kwargs
):
    input_dtype = var.dtype

    # Compute in float64 for maximum precision, regardless of input dtype,
    # then cast the result back to the original dtype.
    var = var.astype("float64")
    m = m.astype("float64")
    lr = lr.astype("float64")
    logbase = logbase.astype("float64")
    sign_decay = sign_decay.astype("float64")
    beta = beta.astype("float64")
    grad = grad.astype("float64")

    lr_val = lr.flat[0]
    logbase_val = logbase.flat[0]
    sign_decay_val = sign_decay.flat[0]
    beta_val = beta.flat[0]

    m_new = beta_val * m + (1.0 - beta_val) * grad
    sign_gm = np.sign(m_new) * np.sign(grad)
    var_new = var - lr_val * np.exp(logbase_val * sign_decay_val * sign_gm) * grad

    var_out = var_new.astype(input_dtype, copy=False)
    m_out = m_new.astype(input_dtype, copy=False)

    return var_out, m_out


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden.py is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
