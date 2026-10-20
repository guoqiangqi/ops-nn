#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.

InplaceApplyFtrl 测试 golden。

E2E golden（TF通路）：tf.raw_ops.ApplyFtrl / tf.raw_ops.ResourceApplyFtrl。
子进程隔离的 TF eager CPU worker 计算参考真值（与 e2e 执行进程完全隔离，
避免 golden 污染 npu_device 会话状态）；FP16/BF16 输入升精度 FP32 计算，
结果回转原 dtype，与 kernel 内部 FP32 计算路径对齐（NPU 算子按设计以 FP32
内部计算，ttk 内建"同 API 原生 dtype"golden 在 fp16 舍入/符号边界与其分歧，
故本仓提供升精度 e2e golden）。

kernel golden（GEIR 通路）：FTRL-Proximal V1 就地更新；FP16/BF16 输入在计算
前统一升精度到 FP32，计算调用 tf.raw_ops.ApplyFtrl（与 kernel 核对过的参考
真值）。tensorflow 延迟到 kernel 路径首次调用时才导入并关闭 eager——模块级
保持 numpy-only，避免影响 e2e 执行进程。

ThirdPartyImpl：调用 TF ApplyFtrl 在原生 dtype 下计算，不做升精度操作。
"""

import numpy as np

__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyFtrl": "inplace_apply_ftrl_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyFtrl": "inplace_apply_ftrl_e2e_resource_golden",
    }
}

__spec__ = {"inplace_apply_ftrl": "InplaceApplyFtrlTestSpec"}

_E2E_WORKER_ENV = "INPLACE_APPLY_FTRL_E2E_GOLDEN_PYTHON"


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
        accum = np.ascontiguousarray(d["accum"])
        linear = np.ascontiguousarray(d["linear"])
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        l1 = np.asarray(d["l1"], dtype=dtype).reshape(())
        l2 = np.asarray(d["l2"], dtype=dtype).reshape(())
        lr_power = np.asarray(d["lr_power"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    accum_v = tf.Variable(accum, dtype=tf_dtype)
    linear_v = tf.Variable(linear, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyFtrl(
        var=var_v.handle,
        accum=accum_v.handle,
        linear=linear_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        l1=tf.convert_to_tensor(l1, dtype=tf_dtype),
        l2=tf.convert_to_tensor(l2, dtype=tf_dtype),
        lr_power=tf.convert_to_tensor(lr_power, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        accum=accum_v.numpy(),
        linear=linear_v.numpy(),
    )


def _inplace_apply_ftrl_e2e_golden(var, accum, linear, grad, lr, l1, l2, lr_power, use_locking=False, **kwargs):
    del kwargs
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    var_in = _e2e_to_numpy(var)
    out_dtype = var_in.dtype
    var_a = _e2e_promote(var_in)
    accum_a = _e2e_promote(_e2e_to_numpy(accum))
    linear_a = _e2e_promote(_e2e_to_numpy(linear))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    l1_a = _e2e_promote(_e2e_to_numpy(l1))
    l2_a = _e2e_promote(_e2e_to_numpy(l2))
    lr_power_a = _e2e_promote(_e2e_to_numpy(lr_power))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_ftrl_e2e_") as temp_dir:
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
            lr_power=lr_power_a,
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
                out["accum"].astype(out_dtype, copy=True),
                out["linear"].astype(out_dtype, copy=True),
            ]


def inplace_apply_ftrl_e2e_ref_golden(var, accum, linear, grad, lr, l1, l2, lr_power, use_locking=False, **kwargs):
    return _inplace_apply_ftrl_e2e_golden(var, accum, linear, grad, lr, l1, l2, lr_power, use_locking, **kwargs)


def inplace_apply_ftrl_e2e_resource_golden(var, accum, linear, grad, lr, l1, l2, lr_power, use_locking=False, **kwargs):
    return _inplace_apply_ftrl_e2e_golden(var, accum, linear, grad, lr, l1, l2, lr_power, use_locking, **kwargs)


# ---------------------------------------------------------------------------
# kernel golden（GEIR 通路）：tensorflow 惰性导入，模块级保持 numpy-only
# ---------------------------------------------------------------------------

_TF = None


def _tf():
    """Lazily import tensorflow and disable eager for the V1 graph-mode compute."""
    global _TF
    if _TF is None:
        import tensorflow

        tensorflow.compat.v1.disable_eager_execution()
        _TF = tensorflow
    return _TF


def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])


def _np_to_tf_dtype(np_dtype):
    tf = _tf()
    if np_dtype == np.dtype(np.float64):
        return tf.float64
    if np_dtype == np.dtype(np.float32):
        return tf.float32
    if np_dtype == np.dtype(np.float16):
        return tf.float16
    from ml_dtypes import bfloat16

    if np_dtype == np.dtype(bfloat16):
        return tf.bfloat16
    return tf.float32


def _compute(var, accum, linear, grad, lr, l1, l2, lr_power, tf_dtype):
    """Run tf.raw_ops.ApplyFtrl in-process, return (var_new, accum_new, linear_new)."""
    tf = _tf()
    g = tf.compat.v1.Graph()
    with g.as_default():
        v = tf.compat.v1.Variable(var, dtype=tf_dtype, use_resource=False)
        a = tf.compat.v1.Variable(accum, dtype=tf_dtype, use_resource=False)
        lin = tf.compat.v1.Variable(linear, dtype=tf_dtype, use_resource=False)
        gd = tf.compat.v1.constant(grad, dtype=tf_dtype)
        var_op = tf.raw_ops.ApplyFtrl(
            var=v,
            accum=a,
            linear=lin,
            grad=gd,
            lr=tf.constant(_to_scalar(lr), dtype=tf_dtype),
            l1=tf.constant(_to_scalar(l1), dtype=tf_dtype),
            l2=tf.constant(_to_scalar(l2), dtype=tf_dtype),
            lr_power=tf.constant(_to_scalar(lr_power), dtype=tf_dtype),
            use_locking=False,
        )
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            var_val = sess.run(var_op)
            accum_val = sess.run(a)
            linear_val = sess.run(lin)
    return (np.asarray(var_val), np.asarray(accum_val), np.asarray(linear_val))


def inplace_apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
    """FTRL-Proximal V1 就地更新 golden.

    FP16/BF16 输入在计算前统一升精度到 FP32；其余 dtype（含 TTK Promote
    升上来的 FP64/FP32）按传入精度直接计算，不做降级。计算完成后降回
    调用方期望的输出 dtype。返回 [var_new, accum_new, linear_new].
    """

    out_dtype = var.dtype
    calc_dtype = var.dtype

    # 仅 FP16/BF16 升精到 FP32；FP32/FP64 保持原样（尊重 TTK Promote 的升精结果）
    if calc_dtype in (np.dtype(np.float16),):
        calc_dtype = np.dtype(np.float32)
    else:
        try:
            from ml_dtypes import bfloat16 as _bf16

            if calc_dtype == np.dtype(_bf16):
                calc_dtype = np.dtype(np.float32)
        except ImportError:
            pass
        # numpy 侧 bfloat16 以 2 字节 void(V) 形式出现
        if calc_dtype.kind == "V" and calc_dtype.itemsize == 2:
            calc_dtype = np.dtype(np.float32)

    if calc_dtype != var.dtype:
        var = var.astype(calc_dtype)
        accum = accum.astype(calc_dtype)
        linear = linear.astype(calc_dtype)
        grad = grad.astype(calc_dtype)
        lr = np.asarray(lr).astype(calc_dtype)
        l1 = np.asarray(l1).astype(calc_dtype)
        l2 = np.asarray(l2).astype(calc_dtype)
        lr_power = np.asarray(lr_power).astype(calc_dtype)

    tf_dtype = _np_to_tf_dtype(calc_dtype)

    var_new, accum_new, linear_new = _compute(
        var, accum, linear, grad, lr, l1, l2, lr_power, tf_dtype
    )

    return [
        var_new.astype(out_dtype),
        accum_new.astype(out_dtype),
        linear_new.astype(out_dtype),
    ]


class _TfInplaceApplyFtrl:
    """TF ApplyFtrl reference — computes in native dtype, no FP32 promotion."""

    def __init__(self, *, use_locking=False, **kwargs):
        self.use_locking = bool(use_locking)

    def __call__(self, var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
        def to_np(t):
            if hasattr(t, "numpy"):
                try:
                    return t.numpy()
                except (TypeError, RuntimeError):
                    pass
            if hasattr(t, "detach"):
                t = t.detach().cpu()
            if hasattr(t, "float") and str(getattr(t, "dtype", "")) == "torch.bfloat16":
                return t.float().numpy()
            return np.asarray(t)

        var_np = to_np(var)
        accum_np = to_np(accum)
        linear_np = to_np(linear)
        grad_np = to_np(grad)
        lr_np = to_np(lr)
        l1_np = to_np(l1)
        l2_np = to_np(l2)
        lr_power_np = to_np(lr_power)

        tf_dtype = _np_to_tf_dtype(var_np.dtype)

        return _compute(
            var_np,
            accum_np,
            linear_np,
            grad_np,
            lr_np,
            l1_np,
            l2_np,
            lr_power_np,
            tf_dtype,
        )


class InplaceApplyFtrlTestSpec:
    """InplaceApplyFtrl kernel TestSpec (GEIR pathway)."""

    golden = staticmethod(inplace_apply_ftrl_golden)
    third_party = {"tf": _TfInplaceApplyFtrl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "--e2e-tf-worker":
        _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
    else:
        idx = np.arange(8, dtype=np.float32)
        v = idx * 0.25 - 1.0
        a = idx * 0.125 + 0.1
        ln = idx * 0.1 - 0.4
        g = idx * 0.05 - 0.2
        vo, ao, lo = InplaceApplyFtrlTestSpec.golden(v, a, ln, g, 0.1, 0.01, 0.001, -0.5)
        assert vo.shape == v.shape and vo.dtype == v.dtype
        g0 = np.zeros_like(g)
        _, ao0, _ = InplaceApplyFtrlTestSpec.golden(v, a, ln, g0, 0.1, 0.01, 0.001, -0.5)
        assert np.allclose(ao0, a, rtol=1e-6, atol=1e-7), "accum invariant violated"
        print("golden self-smoke OK")
