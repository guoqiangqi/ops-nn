#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT ANY KIND, EXPRESS OR IMPLIED.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""E2E golden（TF通路）：tf.raw_ops.ApplyAdamWithAmsgrad / tf.raw_ops.ResourceApplyAdamWithAmsgrad。

子进程隔离的 TF eager CPU worker 计算参考真值（与 e2e 执行进程完全隔离，
避免 golden 污染 npu_device 会话状态）；FP16/BF16 输入升精度 FP32 计算，
结果回转原 dtype，与 kernel 内部 FP32 计算路径对齐。当前态基线：TF
tf.raw_ops.ResourceApplyAdamWithAmsgrad → ApplyAdamWithAmsgrad（回退态直映射）；路由重做后 golden 不变，
直接复跑 CSV 验证 AdamWithAmsgrad 路由。

注意：fp16 TF 通路结构性不支持——算子契约要求 6 个标量输入 DT_FLOAT
（inplace_apply_adam_with_amsgrad_def.cpp:78-107，graph_infer.cpp:82），而 TF
要求全部输入同 dtype T，var=fp16 时标量必为 fp16，被 infer 拒绝。CSV 保留
2 条 fp16 用例（f16_1d/f16_2d）作为该已知失败的记录，其余 10 条为 f32
（rank 1-5 × 对齐/非对齐全矩阵）。
"""

import numpy as np

__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyAdamWithAmsgrad": "inplace_apply_adam_with_amsgrad_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyAdamWithAmsgrad": "inplace_apply_adam_with_amsgrad_e2e_resource_golden",
    }
}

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
    import os
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden.py is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
