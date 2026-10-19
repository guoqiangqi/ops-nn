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

"""E2E golden（TF通路）：tf.raw_ops.ApplyFtrlV2 / tf.raw_ops.ResourceApplyFtrlV2。

子进程隔离的 TF eager CPU worker 计算参考真值（与 e2e 执行进程完全隔离，
避免 golden 污染 npu_device 会话状态）；FP16/BF16 输入升精度 FP32 计算，
结果回转原 dtype，与 kernel 内部 FP32 计算路径对齐。当前态基线：TF
tf.raw_ops.ResourceApplyFtrlV2 → ApplyFtrlV2（回退态直映射）；路由重做后 golden 不变，
直接复跑 CSV 验证 FtrlV2 路由。
"""

import numpy as np

__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyFtrlV2": "inplace_apply_ftrl_v2_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyFtrlV2": "inplace_apply_ftrl_v2_e2e_resource_golden",
    }
}

_E2E_WORKER_ENV = "INPLACE_APPLY_FTRL_V2_E2E_GOLDEN_PYTHON"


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
        accum = np.ascontiguousarray(d["accum"])
        linear = np.ascontiguousarray(d["linear"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        l1 = np.asarray(d["l1"], dtype=dtype).reshape(())
        l2 = np.asarray(d["l2"], dtype=dtype).reshape(())
        l2_shrinkage = np.asarray(d["l2_shrinkage"], dtype=dtype).reshape(())
        lr_power = np.asarray(d["lr_power"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())
        multiply_linear_by_lr = bool(d["multiply_linear_by_lr"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    accum_v = tf.Variable(accum, dtype=tf_dtype)
    linear_v = tf.Variable(linear, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyFtrlV2(
        var=var_v.handle,
        accum=accum_v.handle,
        linear=linear_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        l1=tf.convert_to_tensor(l1, dtype=tf_dtype),
        l2=tf.convert_to_tensor(l2, dtype=tf_dtype),
        l2_shrinkage=tf.convert_to_tensor(l2_shrinkage, dtype=tf_dtype),
        lr_power=tf.convert_to_tensor(lr_power, dtype=tf_dtype),
        use_locking=use_locking,
        multiply_linear_by_lr=multiply_linear_by_lr,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        accum=accum_v.numpy(),
        linear=linear_v.numpy(),
    )


def _inplace_apply_ftrl_v2_e2e_golden(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, use_locking=False, multiply_linear_by_lr=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(_e2e_to_numpy(var))
    accum_a = _e2e_promote(_e2e_to_numpy(accum))
    linear_a = _e2e_promote(_e2e_to_numpy(linear))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    l1_a = _e2e_promote(_e2e_to_numpy(l1))
    l2_a = _e2e_promote(_e2e_to_numpy(l2))
    l2_shrinkage_a = _e2e_promote(_e2e_to_numpy(l2_shrinkage))
    lr_power_a = _e2e_promote(_e2e_to_numpy(lr_power))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_ftrl_v2_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            accum=accum_a,
            linear=linear_a,
            grad=grad_a,
            lr=lr_a,
            l1=l1_a,
            l2=l2_a,
            l2_shrinkage=l2_shrinkage_a,
            lr_power=lr_power_a,
            use_locking=np.asarray(use_locking, dtype=np.bool_),
            multiply_linear_by_lr=np.asarray(multiply_linear_by_lr, dtype=np.bool_),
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
                out["accum"].astype(out_dtype, copy=True),
                out["linear"].astype(out_dtype, copy=True),
            ]


def inplace_apply_ftrl_v2_e2e_ref_golden(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, use_locking=False, multiply_linear_by_lr=False, **kwargs):
    return _inplace_apply_ftrl_v2_e2e_golden(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, use_locking, multiply_linear_by_lr, **kwargs)


def inplace_apply_ftrl_v2_e2e_resource_golden(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, use_locking=False, multiply_linear_by_lr=False, **kwargs):
    return _inplace_apply_ftrl_v2_e2e_golden(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, use_locking, multiply_linear_by_lr, **kwargs)


if __name__ == "__main__":
    import os
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden.py is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
