"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software: you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.

InplaceApplyFtrlV2 TestSpec (Kernel/GEIR pathway).

FTRL-Proximal V2 就地更新（含 l2_shrinkage），对标 tf.raw_ops.ApplyFtrlV2。

精度策略（对齐仓内 InplaceApplyFtrl V1 golden）：
  - golden：FP16/BF16 输入在计算前统一升精度到 FP32，计算完成后降回原精度。
    计算调用 tf.raw_ops.ApplyFtrlV2，进程内直接调用。
  - ThirdPartyImpl：调用 TF ApplyFtrlV2 在原生 dtype 下计算，不做升精度操作。

超大输入：TF 图 proto 有 2GiB 硬限，超过时按 512MiB 分块逐段计算后拼接
（保留自远端 f31c267 "golden分块计算修复超大输入2GB限制"）。

输入说明：
  输入由 TTK 按 CSV 标准机制生成；仅以下两类用例通过 customize_inputs
  做定向注入（TTK 标准生成的盲区）：
  1. inf_nan_* 用例：注入固定非有限值梯度（NaN/INF 传播覆盖）
  2. data_range 第 3+ 元素：must-contain 边界值注入（TTK 只消费前两元素）
"""

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

__spec__ = {"inplace_apply_ftrl_v2": "InplaceApplyFtrlV2TestSpec"}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyFtrlV2": "inplace_apply_ftrl_v2_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyFtrlV2": "inplace_apply_ftrl_v2_e2e_resource_golden",
    }
}

_TF_PROTO_LIMIT_BYTES = 2**31 - 1
_GOLDEN_CHUNK_BYTES = 512 * 1024 * 1024


def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])


def _np_to_tf_dtype(np_dtype):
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


def _is_low_precision(np_dtype):
    if np_dtype == np.dtype(np.float16):
        return True
    try:
        from ml_dtypes import bfloat16 as _bf16

        if np_dtype == np.dtype(_bf16):
            return True
    except ImportError:
        pass
    return np_dtype.kind == "V" and np_dtype.itemsize == 2


def _compute(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, tf_dtype):
    """Run tf.raw_ops.ApplyFtrlV2 in-process, return (var_new, accum_new, linear_new)."""
    g = tf.compat.v1.Graph()
    with g.as_default():
        v = tf.compat.v1.Variable(var, dtype=tf_dtype, use_resource=False)
        a = tf.compat.v1.Variable(accum, dtype=tf_dtype, use_resource=False)
        lin = tf.compat.v1.Variable(linear, dtype=tf_dtype, use_resource=False)
        gd = tf.compat.v1.constant(grad, dtype=tf_dtype)
        var_op = tf.raw_ops.ApplyFtrlV2(
            var=v,
            accum=a,
            linear=lin,
            grad=gd,
            lr=tf.constant(_to_scalar(lr), dtype=tf_dtype),
            l1=tf.constant(_to_scalar(l1), dtype=tf_dtype),
            l2=tf.constant(_to_scalar(l2), dtype=tf_dtype),
            l2_shrinkage=tf.constant(_to_scalar(l2_shrinkage), dtype=tf_dtype),
            lr_power=tf.constant(_to_scalar(lr_power), dtype=tf_dtype),
            use_locking=False,
            multiply_linear_by_lr=False,
        )
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            var_val = sess.run(var_op)
            accum_val = sess.run(a)
            linear_val = sess.run(lin)
    return (np.asarray(var_val), np.asarray(accum_val), np.asarray(linear_val))


def inplace_apply_ftrl_v2_golden(var, accum, linear, grad, lr, l1, l2,
                                 l2_shrinkage, lr_power, **kwargs):
    """FTRL-Proximal V2 就地更新 golden.

    FP16/BF16 输入在计算前统一升精度到 FP32；其余 dtype（含 TTK Promote
    升上来的 FP64/FP32）按传入精度直接计算，不做降级。计算完成后降回
    调用方期望的输出 dtype。超过 TF 图 proto 2GiB 限制时自动分块。
    返回 [var_new, accum_new, linear_new].
    """
    if tf is None:
        raise RuntimeError("tensorflow is required for InplaceApplyFtrlV2 golden")

    out_dtype = var.dtype
    calc_dtype = var.dtype

    if _is_low_precision(calc_dtype):
        calc_dtype = np.dtype(np.float32)

    if calc_dtype != var.dtype:
        var = var.astype(calc_dtype)
        accum = accum.astype(calc_dtype)
        linear = linear.astype(calc_dtype)
        grad = grad.astype(calc_dtype)
        lr = np.asarray(lr).astype(calc_dtype)
        l1 = np.asarray(l1).astype(calc_dtype)
        l2 = np.asarray(l2).astype(calc_dtype)
        l2_shrinkage = np.asarray(l2_shrinkage).astype(calc_dtype)
        lr_power = np.asarray(lr_power).astype(calc_dtype)

    tf_dtype = _np_to_tf_dtype(calc_dtype)

    arrays = (np.asarray(var), np.asarray(accum), np.asarray(linear), np.asarray(grad))
    scalars = tuple(np.asarray(x) for x in (lr, l1, l2, l2_shrinkage, lr_power))

    total = arrays[0].size * arrays[0].dtype.itemsize
    if total > _TF_PROTO_LIMIT_BYTES:
        chunk_elems = max(1, _GOLDEN_CHUNK_BYTES // arrays[0].dtype.itemsize)
        n = arrays[0].size
        var_new = accum_new = linear_new = None
        for start in range(0, n, chunk_elems):
            end = min(start + chunk_elems, n)
            v3, a3, l3 = _compute(
                *(tuple(arr[start:end] for arr in arrays) + scalars), tf_dtype)
            if var_new is None:
                var_new = np.empty(n, dtype=v3.dtype)
                accum_new = np.empty(n, dtype=a3.dtype)
                linear_new = np.empty(n, dtype=l3.dtype)
            var_new[start:end] = v3
            accum_new[start:end] = a3
            linear_new[start:end] = l3
    else:
        var_new, accum_new, linear_new = _compute(*arrays + scalars, tf_dtype)

    return [
        var_new.astype(out_dtype),
        accum_new.astype(out_dtype),
        linear_new.astype(out_dtype),
    ]


class _TfInplaceApplyFtrlV2:
    """TF ApplyFtrlV2 reference — computes in native dtype, no FP32 promotion."""

    def __init__(self, *, use_locking=False, **kwargs):
        self.use_locking = bool(use_locking)

    def __call__(self, var, accum, linear, grad, lr, l1, l2, l2_shrinkage,
                 lr_power, **kwargs):
        if tf is None:
            raise RuntimeError(
                "tensorflow is required for InplaceApplyFtrlV2 ThirdPartyImpl"
            )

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
        l2_shrinkage_np = to_np(l2_shrinkage)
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
            l2_shrinkage_np,
            lr_power_np,
            tf_dtype,
        )


class InplaceApplyFtrlV2TestSpec:
    """InplaceApplyFtrlV2 kernel TestSpec (Kernel/GEIR pathway)."""

    @staticmethod
    def customize_inputs(var, accum, linear, grad, lr, l1, l2, l2_shrinkage,
                         lr_power, **kwargs):
        """TTK 标准生成之外的两类定向注入：
        1. inf_nan_* 用例：固定非有限值梯度（NaN/INF 传播覆盖）
        2. data_range 第 3+ 元素：must-contain 边界值注入
        其余输入原样透传。"""
        inputs = [var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power]
        testcase_name = kwargs.get("testcase_name", "")
        ranges = kwargs.get("input_ranges") or ((None, None),) * len(inputs)

        if testcase_name.startswith("inf_nan_"):
            inputs[1] = np.zeros_like(np.asarray(inputs[1]))
            inputs[3] = np.array(inputs[3], copy=True)
            inputs[3].flat[0] = np.nan
            if inputs[3].size > 1:
                inputs[3].flat[1] = np.inf
            return tuple(inputs)

        for idx, value in enumerate(inputs):
            rg = ranges[idx] if idx < len(ranges) else None
            if rg and len(rg) > 2 and hasattr(value, "flat") and getattr(value, "size", 0) > 0:
                arr = np.array(value, copy=True)
                for must_idx, must_val in enumerate(rg[2:]):
                    if arr.size > must_idx:
                        arr.flat[must_idx] = must_val
                inputs[idx] = arr

        return tuple(inputs)

    golden = staticmethod(inplace_apply_ftrl_v2_golden)
    third_party = {"tf": _TfInplaceApplyFtrlV2}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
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
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "--e2e-tf-worker":
        _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
    else:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(8).astype(np.float32)
        a = np.abs(rng.standard_normal(8)).astype(np.float32) + 0.1
        ln = rng.standard_normal(8).astype(np.float32)
        g = rng.standard_normal(8).astype(np.float32)
        vo, ao, lo = InplaceApplyFtrlV2TestSpec.golden(v, a, ln, g, 0.1, 0.01, 0.001, 0.0, -0.5)
        assert vo.shape == v.shape and vo.dtype == v.dtype
        g0 = np.zeros_like(g)
        _, ao0, _ = InplaceApplyFtrlV2TestSpec.golden(v, a, ln, g0, 0.1, 0.01, 0.001, 0.0, -0.5)
        assert np.array_equal(ao0, a), "accum invariant violated"
        print("golden self-smoke OK")
