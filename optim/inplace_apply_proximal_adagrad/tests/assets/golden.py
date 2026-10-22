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
"""InplaceApplyProximalAdagrad TestSpec (kernel/GEIR plugin).

公式 (Proximal Adagrad 语义):
    accum_new = accum + grad * grad
    eta       = lr / sqrt(accum_new)
    prox      = var - eta * grad
    若 l1 > 0:
        thresh        = max(|prox| - eta * l1, 0)
        signed_thresh = sign(prox) * thresh
    否则:
        signed_thresh = prox
    var_new   = signed_thresh / (1 + l2 * eta)

输入 (6 个, 位置参数顺序与 def.cpp 一致):
    var, accum, lr, l1, l2, grad
    - var/accum/grad: FP32/FP16/BF16, ND, 三者 shape 一致
    - lr/l1/l2:       FP32 固定, 标量 (shape=())

输出 (2 个):
    var_out, accum_out  (与输入 var/accum 同 shape 同 dtype, inplace 语义)

升精度策略 (golden):
    FP16 / BF16 在任何计算之前一次性升精度到 FP32, 全部计算在 FP32 下完成后
    再 Cast 回原始 dtype。golden 使用 torch 纯实现 (CPU 标杆)。

三方策略 (ThirdPartyImpl):
    不进行升精度, 直接在输入原始 dtype 下调用 TF 竞品算子
    ResourceApplyProximalAdagrad (原生 dtype), 作为 golden 的独立交叉验证参照。
"""

import numpy as np
import tensorflow as tf
try:
    import torch
except ImportError:  # e2e worker 环境可能无 torch；kernel/GEIR 通路必需
    torch = None


__spec__ = {"inplace_apply_proximal_adagrad": "InplaceApplyProximalAdagradTestSpec"}


__golden__ = {
    "e2e": {
        "tf.raw_ops.ApplyProximalAdagrad": "inplace_apply_proximal_adagrad_e2e_ref_golden",
        "tf.raw_ops.ResourceApplyProximalAdagrad": "inplace_apply_proximal_adagrad_e2e_resource_golden",
    }
}


def _resolve_tf_dtype(np_arr):
    """从 numpy 数组推断 TF dtype, 处理 BF16-as-void。"""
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


def _to_bridge_numpy_fp32(arr):
    """将任意 dtype 的 numpy 数组转为 FP32 numpy (升精度, 无损)。

    BF16-as-void: uint16 → uint32<<16 → float32 view。
    float64: 降为 float32 (对齐 kernel SCH_MODE=1)。
    FP16/FP32: 转 float32 (无损)。
    """
    a = np.asarray(arr)
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        u16 = a.view(np.uint16).reshape(-1)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(a.shape)
    return np.asarray(a, dtype=np.float32)


def _to_bridge_numpy_native(arr, tf_dtype):
    """将 numpy 数组转为指定 TF dtype 对应的 numpy (不升精度)。

    BF16-as-void: uint16 → uint32<<16 → float32 view → cast 回 BF16 numpy。
    其他: 转为对应 dtype 的 numpy。
    """
    a = np.asarray(arr)
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        u16 = a.view(np.uint16).reshape(-1)
        u32 = u16.astype(np.uint32) << 16
        f32 = u32.view(np.float32).reshape(a.shape).copy()
        if tf_dtype == tf.bfloat16:
            return f32.astype(tf.bfloat16.as_numpy_dtype)
        if tf_dtype == tf.float16:
            return f32.astype(np.float16)
        if tf_dtype == tf.float64:
            return f32.astype(np.float64)
        return f32
    if tf_dtype == tf.bfloat16:
        return np.asarray(a, dtype=tf.bfloat16.as_numpy_dtype)
    if tf_dtype == tf.float16:
        return np.asarray(a, dtype=np.float16)
    if tf_dtype == tf.float64:
        return np.asarray(a, dtype=np.float64)
    return np.asarray(a, dtype=np.float32)


def _resolve_out_numpy_dtype(np_arr):
    """确定输出 numpy dtype (BF16-as-void → ml_dtypes.bfloat16)。"""
    arr = np.asarray(np_arr)
    if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
        return tf.bfloat16.as_numpy_dtype
    if "bfloat16" in str(arr.dtype):
        return tf.bfloat16.as_numpy_dtype
    return arr.dtype


def _cast_back(var_out, accum_out, out_np_dtype, tf_dtype):
    """将 FP32 计算结果 Cast 回原始 dtype。"""
    if tf_dtype == tf.float16:
        fp16_max = 65504.0
        var_out = torch.clamp(torch.from_numpy(var_out), -fp16_max, fp16_max).numpy().astype(np.float16)
        accum_out = torch.clamp(torch.from_numpy(accum_out), -fp16_max, fp16_max).numpy().astype(np.float16)
    elif tf_dtype == tf.bfloat16:
        var_out = tf.cast(tf.constant(var_out, dtype=tf.float32), tf.bfloat16).numpy()
        accum_out = tf.cast(tf.constant(accum_out, dtype=tf.float32), tf.bfloat16).numpy()
    else:
        var_out = var_out.astype(out_np_dtype)
        accum_out = accum_out.astype(out_np_dtype)
    return var_out, accum_out


def _torch_proximal_adagrad_fp32(var, accum, lr, l1, l2, grad):
    """Proximal Adagrad 纯 torch FP32 实现 (golden 升精度计算核心)。

    对齐 TF ApplyProximalAdagrad 五步公式 (training_ops.cc):
        1. accum_out = accum + grad^2
        2. eta       = lr * rsqrt(accum_out)
        3. prox      = var - eta * grad
        4. 若 l1 > 0: signed_thresh = sign(prox) * max(|prox| - eta*l1, 0)
           否则:      signed_thresh = prox
        5. var_out   = signed_thresh / (1 + l2 * eta)
    """
    var = var.to(torch.float32)
    accum = accum.to(torch.float32)
    grad = grad.to(torch.float32)
    lr = float(lr)
    l1 = float(l1)
    l2 = float(l2)

    l1 = max(l1, 0.0)

    accum_out = accum + grad * grad
    eta = lr * (1.0 / torch.sqrt(accum_out))
    prox = var - eta * grad

    if l1 > 0.0:
        thresh = torch.clamp(torch.abs(prox) - eta * l1, min=0.0)
        signed_thresh = torch.where(prox >= 0.0, thresh, -thresh)
    else:
        signed_thresh = prox

    var_out = signed_thresh / (1.0 + l2 * eta)
    return var_out, accum_out


def _run_tf_op(var_np, accum_np, lr_np, l1_np, l2_np, grad_np, tf_dtype, use_locking):
    """执行 TF ResourceApplyProximalAdagrad, 所有输入已转为 tf_dtype 对应 numpy。"""
    var_v = tf.Variable(var_np, dtype=tf_dtype)
    accum_v = tf.Variable(accum_np, dtype=tf_dtype)
    lr_t = tf.constant(lr_np, dtype=tf_dtype)
    l1_t = tf.constant(l1_np, dtype=tf_dtype)
    l2_t = tf.constant(l2_np, dtype=tf_dtype)
    grad_t = tf.constant(grad_np, dtype=tf_dtype)

    tf.raw_ops.ResourceApplyProximalAdagrad(
        var=var_v.handle,
        accum=accum_v.handle,
        lr=lr_t,
        l1=l1_t,
        l2=l2_t,
        grad=grad_t,
        use_locking=bool(use_locking),
    )
    return var_v.numpy(), accum_v.numpy()


class InplaceApplyProximalAdagradTestSpec:
    """InplaceApplyProximalAdagrad 算子测试规范 (kernel / GEIR 流程)。

    golden: torch 纯实现, FP16/BF16 计算前一次性升精度到 FP32 (CPU 标杆)。
    third_party (ThirdPartyImpl): TF 竞品算子 ResourceApplyProximalAdagrad,
        不升精度, 直接在原 dtype 计算 (三方交叉验证参照)。
    """

    def golden(var, accum, lr, l1, l2, grad, use_locking=False, **kwargs):
        """InplaceApplyProximalAdagrad golden (kernel 流程, numpy 入参)。

        Args:
            var: numpy array, 待更新变量 (FP32/FP16/BF16)
            accum: numpy array, 累加器 (同 var dtype/shape)
            lr: numpy array (scalar), 学习率 (CSV 中为 FP32)
            l1: numpy array (scalar), L1 正则系数 (CSV 中为 FP32)
            l2: numpy array (scalar), L2 正则系数 (CSV 中为 FP32)
            grad: numpy array, 梯度 (同 var dtype/shape)
            use_locking: bool, 是否加锁 (不影响数值)
            **kwargs: 框架元信息 (input_dtypes, shapes, formats, soc_version 等)

        Returns:
            [var_out, accum_out]: 两个 numpy array, 与输入 var/accum 同 shape/dtype
        """
        if var.size == 0:
            return [var.copy(), accum.copy()]

        tf_dtype = _resolve_tf_dtype(var)
        out_np_dtype = _resolve_out_numpy_dtype(var)

        lr_scalar = np.asarray(lr).reshape(())
        l1_scalar = np.asarray(l1).reshape(())
        l2_scalar = np.asarray(l2).reshape(())

        # ---- 升精度: FP16/BF16 -> FP32, 在任何计算之前全部完成 ----
        var_fp32 = _to_bridge_numpy_fp32(var)
        accum_fp32 = _to_bridge_numpy_fp32(accum)
        lr_fp32 = _to_bridge_numpy_fp32(lr_scalar)
        l1_fp32 = _to_bridge_numpy_fp32(l1_scalar)
        l2_fp32 = _to_bridge_numpy_fp32(l2_scalar)
        grad_fp32 = _to_bridge_numpy_fp32(grad)

        # ---- 转 torch, 以下全部在 FP32 下计算 ----
        var_t = torch.from_numpy(np.ascontiguousarray(var_fp32))
        accum_t = torch.from_numpy(np.ascontiguousarray(accum_fp32))
        grad_t = torch.from_numpy(np.ascontiguousarray(grad_fp32))
        lr_t = torch.from_numpy(np.ascontiguousarray(lr_fp32)).reshape(())
        l1_t = torch.from_numpy(np.ascontiguousarray(l1_fp32)).reshape(())
        l2_t = torch.from_numpy(np.ascontiguousarray(l2_fp32)).reshape(())

        var_out, accum_out = _torch_proximal_adagrad_fp32(
            var_t, accum_t, lr_t, l1_t, l2_t, grad_t,
        )

        # ---- 还原回 numpy, 再 Cast 回原始 dtype ----
        var_out = var_out.numpy()
        accum_out = accum_out.numpy()
        var_out, accum_out = _cast_back(var_out, accum_out, out_np_dtype, tf_dtype)
        return [var_out, accum_out]

    class ThirdPartyImpl:
        """三方标杆实现 — 不进行升精度, 直接在原始 dtype 下计算。

        用 TF raw_ops ResourceApplyProximalAdagrad 在 var 原始 dtype
        (FP16/BF16/FP32) 下计算, 作为 golden (升精度) 的独立交叉验证参照。
        """

        def __init__(self, *, use_locking=False, **kwargs):
            self.use_locking = use_locking

        def __call__(self, var, accum, lr, l1, l2, grad, **kwargs):
            """Args: 6 个 numpy/torch Tensor (原始 dtype)。Returns: [var_out, accum_out]。"""
            tf_dtype = _resolve_tf_dtype(var)
            lr_scalar = np.asarray(lr).reshape(())
            l1_scalar = np.asarray(l1).reshape(())
            l2_scalar = np.asarray(l2).reshape(())

            # [测试适配 2026-09-16] TF ResourceApplyProximalAdagrad 无 CPU/GPU
            # bf16 kernel（仅 XLA_JIT 注册）；bf16 中转 fp32 计算（与 NPU kernel
            # 内部 fp32 计算路径一致）后回写 bf16。fp16 有原生 kernel 不动。
            compute_dtype = tf.float32 if tf_dtype == tf.bfloat16 else tf_dtype

            # ---- 不升精度, 直接在原始 dtype 下计算 ----
            var_np = _to_bridge_numpy_native(var, compute_dtype)
            accum_np = _to_bridge_numpy_native(accum, compute_dtype)
            lr_np = _to_bridge_numpy_native(lr_scalar, compute_dtype)
            l1_np = _to_bridge_numpy_native(l1_scalar, compute_dtype)
            l2_np = _to_bridge_numpy_native(l2_scalar, compute_dtype)
            grad_np = _to_bridge_numpy_native(grad, compute_dtype)

            var_out, accum_out = _run_tf_op(
                var_np, accum_np, lr_np, l1_np, l2_np, grad_np,
                compute_dtype, self.use_locking,
            )
            if tf_dtype == tf.bfloat16:
                bf16_np = tf.bfloat16.as_numpy_dtype
                var_out = np.asarray(var_out, dtype=np.float32).astype(bf16_np)
                accum_out = np.asarray(accum_out, dtype=np.float32).astype(bf16_np)
            return [var_out, accum_out]

    # [测试适配 2026-09-15] 补 "tf" 桥接键：ThirdPartyImpl 实为 TF 实现
    # （tf.raw_ops.ResourceApplyProximalAdagrad），原键 "npu_decompose" 无法被
    # xpu_server 的 provider 体系解析（server 仅暴露 torch/tf）
    third_party = {"tf": ThirdPartyImpl, "npu_decompose": ThirdPartyImpl}

    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin，子进程 TF eager CPU worker）
# ---------------------------------------------------------------------------
_E2E_WORKER_ENV = "INPLACE_APPLY_PROXIMAL_ADAGRAD_E2E_GOLDEN_PYTHON"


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
        grad = np.ascontiguousarray(d["grad"])
        dtype = var.dtype
        lr = np.asarray(d["lr"], dtype=dtype).reshape(())
        l1 = np.asarray(d["l1"], dtype=dtype).reshape(())
        l2 = np.asarray(d["l2"], dtype=dtype).reshape(())
        use_locking = bool(d["use_locking"].item())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_v = tf.Variable(var, dtype=tf_dtype)
    accum_v = tf.Variable(accum, dtype=tf_dtype)
    tf.raw_ops.ResourceApplyProximalAdagrad(
        var=var_v.handle,
        accum=accum_v.handle,
        grad=tf.convert_to_tensor(grad, dtype=tf_dtype),
        lr=tf.convert_to_tensor(lr, dtype=tf_dtype),
        l1=tf.convert_to_tensor(l1, dtype=tf_dtype),
        l2=tf.convert_to_tensor(l2, dtype=tf_dtype),
        use_locking=use_locking,
    )
    np.savez(
        output_path,
        var=var_v.numpy(),
        accum=accum_v.numpy(),
    )


def _inplace_apply_proximal_adagrad_e2e_golden(var, accum, lr, l1, l2, grad, use_locking=False, **kwargs):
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
    lr_a = _e2e_promote(_e2e_to_numpy(lr))
    l1_a = _e2e_promote(_e2e_to_numpy(l1))
    l2_a = _e2e_promote(_e2e_to_numpy(l2))
    grad_a = _e2e_promote(_e2e_to_numpy(grad))

    with tempfile.TemporaryDirectory(prefix="inplace_apply_proximal_adagrad_e2e_") as temp_dir:
        input_path = Path(temp_dir) / "input.npz"
        output_path = Path(temp_dir) / "output.npz"
        np.savez(
            input_path,
            var=var_a,
            accum=accum_a,
            lr=lr_a,
            l1=l1_a,
            l2=l2_a,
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
                out["accum"].astype(out_dtype, copy=True),
            ]


def inplace_apply_proximal_adagrad_e2e_ref_golden(var, accum, lr, l1, l2, grad, use_locking=False, **kwargs):
    return _inplace_apply_proximal_adagrad_e2e_golden(var, accum, lr, l1, l2, grad, use_locking, **kwargs)


def inplace_apply_proximal_adagrad_e2e_resource_golden(var, accum, lr, l1, l2, grad, use_locking=False, **kwargs):
    return _inplace_apply_proximal_adagrad_e2e_golden(var, accum, lr, l1, l2, grad, use_locking, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "--e2e-tf-worker":
        raise SystemExit(
            "golden is a TTK plugin; direct execution requires --e2e-tf-worker"
        )
    _run_e2e_tf_worker(sys.argv[2], sys.argv[3])
