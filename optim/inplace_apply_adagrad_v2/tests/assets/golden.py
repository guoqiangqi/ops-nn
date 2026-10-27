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
"""InplaceApplyAdagradV2 golden — Adagrad V2 优化器单步 inplace 更新参考实现。

公式:
    accum_new = (accum + grad ** 2) if update_slots else accum
    out_accum = accum_new
    out_var   = var - lr * grad / (sqrt(accum_new) + epsilon)

参考实现(oracle): TensorFlow tf.raw_ops.ResourceApplyAdagradV2。计算核在
独立子进程中实调该算子(TF eager mode), 与被测 kernel 数值独立;
update_slots 两分支均显式传参比对。

进程隔离: TensorFlow 与 NPU 运行时(libascendcl 等)无法在同一进程共存。
本文件可能被已初始化 aclrt 的测试进程加载, 进程内 import TensorFlow 有
随机 SIGSEGV 风险; 因此 TF 计算全部经持久化子进程执行(子进程不加载 NPU
运行时, stdin/stdout 长度前缀 + pickle 通信, 启动一次后复用)。

精度口径: float32 输入提升到 float64(TF float64)计算, 结果按目标 dtype
舍入交付; float16 输入提升到 float32 计算(镜像 kernel 的低精度计算路径)。
epsilon 与 lr 在提升计算前先量化到 float32(与被测算子按 float32 消费
这两值的口径一致)。

注册名(按各调用路径查找键并集注册):
  - "inplace_apply_adagrad_v2"   <- Kernel/GEIR 路径 CSV op_name(snake_case)
  - "InplaceApplyAdagradV2"      <- GE 类型名变体(REG_OP 注册名)
  - "tf.raw_ops.ApplyAdagradV2"  <- TF E2E 路径 CSV api_name(TF API 参数序)
  (本算子无公开 aclnn 接口, 函数注册表中的 aclnn 键为休眠保留)

golden_mode 契约(由测试框架经 kwarg 下发):
  - Promote 模式: 浮点输入已被抬高一档(float32→float64)传入, 本算子
    dtype 域仅 float32, 提升到达的 float64 槽按原生 float32 交付;
  - raw 模式: 到达 dtype 即原生 dtype。

导入纪律: torch/tensorflow 只在函数体内 lazy import, 模块顶层仅 numpy
与标准库。third_party 的 torch 参考实现与 TF 计算核框架不同源。

容差: 计算类浮点 cross_check(三方比对), 键 = 输出 dtype(float32)。
数值容差不写入本文件 —— 无三方运行环境时的两方比对降级由执行层
命令行参数承担, 不回写本文件。
"""

import atexit
import os
import pickle
import struct
import subprocess
import sys
import textwrap

import numpy as np


# 外部插件函数注册表(旧约定兼容层): 模式 → {查找名 → 模块级函数名}
__golden__ = {
    "kernel": {"inplace_apply_adagrad_v2": "_inplace_apply_adagrad_v2_golden"},
    "aclnn": {"aclnnInplaceApplyAdagradV2": "_inplace_apply_adagrad_v2_golden"},
}


# TestSpec 注册表: 查找名 → 类名
__spec__ = {
    "inplace_apply_adagrad_v2": "InplaceApplyAdagradV2Spec",
    "InplaceApplyAdagradV2": "InplaceApplyAdagradV2Spec",  # GE 类型名变体
    "tf.raw_ops.ApplyAdagradV2": "InplaceApplyAdagradV2TfSpec",
}


# ============================================================================
# 持久化 TF 子进程(TF 与 NPU 运行时同进程冲突的规避, 见模块 docstring)
# ============================================================================

# TF server 脚本: import TF 一次, 循环处理请求
# 协议: 长度前缀 + pickle(8 字节 little-endian uint64 长度 + pickle 数据)
_TF_SERVER_SCRIPT = textwrap.dedent(r'''
    import os, sys, struct, pickle
    import numpy as np

    # 限制 TF 线程数(减少资源占用)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

    import tensorflow as tf

    # numpy dtype → TF 计算精度映射(提升口径, 见模块 docstring):
    #   float16 → float32(镜像 kernel 低精度路径)
    #   float32 → float64(高精度真值)
    #   float64 → float64
    _NP_TO_TF_DTYPE = {
        np.dtype(np.float16): tf.float32,
        np.dtype(np.float32): tf.float64,
        np.dtype(np.float64): tf.float64,
    }


    def compute(var, accum, grad, lr, epsilon, update_slots):
        """TF ResourceApplyAdagradV2 eager mode.

        Args:
            var: numpy array, 模型参数
            accum: numpy array, 梯度平方累加器
            grad: numpy array, 当前梯度
            lr: float, 学习率
            epsilon: float, 数值稳定性小常数
            update_slots: bool, 是否更新 accum

        Returns:
            (var_out, accum_out): numpy arrays(cast 回原始 dtype)
        """
        in_dtype = var.dtype
        tf_dtype = _NP_TO_TF_DTYPE[var.dtype]

        # rank-0 标量 → reshape 为 (1,), TF Variable 不支持 scalar shape
        orig_shape = var.shape
        is_scalar = (len(orig_shape) == 0)
        if is_scalar:
            var = var.reshape(1)
            accum = accum.reshape(1)
            grad = grad.reshape(1)

        var_tf = tf.Variable(tf.constant(var, dtype=tf_dtype))
        accum_tf = tf.Variable(tf.constant(accum, dtype=tf_dtype))

        tf.raw_ops.ResourceApplyAdagradV2(
            var=var_tf.handle,
            accum=accum_tf.handle,
            lr=tf.constant(float(lr), dtype=tf_dtype),
            grad=tf.constant(grad, dtype=tf_dtype),
            epsilon=tf.constant(float(epsilon), dtype=tf_dtype),
            update_slots=bool(update_slots),
            use_locking=False,
        )

        out_var = var_tf.numpy().astype(in_dtype)
        out_accum = accum_tf.numpy().astype(in_dtype)

        if is_scalar:
            out_var = out_var.reshape(orig_shape)
            out_accum = out_accum.reshape(orig_shape)

        del var_tf, accum_tf
        return (out_var, out_accum)


    def _send_msg(buf, msg):
        """发送长度前缀 + pickle 消息"""
        data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        buf.write(struct.pack("<Q", len(data)))
        buf.write(data)
        buf.flush()


    def _recv_msg(buf):
        """接收长度前缀 + pickle 消息"""
        header = buf.read(8)
        if len(header) < 8:
            return None  # EOF
        (length,) = struct.unpack("<Q", header)
        data = b""
        while len(data) < length:
            chunk = buf.read(length - len(data))
            if not chunk:
                return None  # EOF
            data += chunk
        return pickle.loads(data)


    # --- 主循环 ---

    # 发送 READY 信号
    _send_msg(sys.stdout.buffer, "READY")

    while True:
        try:
            request = _recv_msg(sys.stdin.buffer)
        except Exception:
            break
        if request is None:
            break  # stdin 关闭, 退出

        try:
            result = compute(**request)
            _send_msg(sys.stdout.buffer, result)
        except Exception as e:
            _send_msg(sys.stdout.buffer, {"error": str(e)})
    ''')


class _TFServer:
    """持久化 TF 子进程管理器。

    首次调用时启动子进程(import TF 一次), 后续请求复用同一子进程。
    子进程崩溃时自动重启。
    """

    def __init__(self):
        self._proc = None
        self._started = False

    def _start(self):
        """启动 TF 子进程"""
        env = {
            **os.environ,
            "PYTHONPATH": "",
        }  # 清空 PYTHONPATH 避免 CANN site-packages 干扰
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _TF_SERVER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # 丢弃 TF 日志, 避免管道阻塞
            env=env,
        )
        # 等待 READY 信号(TF import 需要数秒)
        header = self._proc.stdout.read(8)
        if len(header) < 8:
            raise RuntimeError(f"TF server failed to start (exit={self._proc.wait()})")
        (length,) = struct.unpack("<Q", header)
        ready_data = self._proc.stdout.read(length)
        msg = pickle.loads(ready_data)
        if msg != "READY":
            raise RuntimeError(f"TF server unexpected ready signal: {msg}")
        self._started = True

    def _ensure_running(self):
        """确保子进程在运行, 否则启动或重启"""
        if self._proc is not None and self._proc.poll() is not None:
            # 子进程已退出, 清理并重启
            self._cleanup()
        if self._proc is None:
            self._start()

    def _cleanup(self):
        """清理子进程"""
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._started = False

    def compute(self, var, accum, grad, lr, epsilon, update_slots):
        """通过持久化子进程调用 TF 计算。

        Returns:
            (var_out, accum_out): numpy arrays

        Raises:
            RuntimeError: 子进程不可用且无法重启
        """
        self._ensure_running()

        request = {
            "var": var,
            "accum": accum,
            "grad": grad,
            "lr": lr,
            "epsilon": epsilon,
            "update_slots": update_slots,
        }
        data = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)

        try:
            self._proc.stdin.write(struct.pack("<Q", len(data)))
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            # 子进程可能已崩溃, 尝试重启一次
            self._cleanup()
            self._start()
            self._proc.stdin.write(struct.pack("<Q", len(data)))
            self._proc.stdin.write(data)
            self._proc.stdin.flush()

        # 读取响应
        header = self._proc.stdout.read(8)
        if len(header) < 8:
            raise RuntimeError("TF server closed unexpectedly")
        (length,) = struct.unpack("<Q", header)
        resp_data = b""
        while len(resp_data) < length:
            chunk = self._proc.stdout.read(length - len(resp_data))
            if not chunk:
                raise RuntimeError("TF server closed during response")
            resp_data += chunk

        result = pickle.loads(resp_data)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"TF compute error: {result['error']}")
        return result

    def is_available(self):
        """检查 TF server 是否可用(首次调用时启动)"""
        if not self._started:
            try:
                self._ensure_running()
            except Exception:
                return False
        return self._started


# 全局 TF server 实例(每个加载本模块的进程一个)
_tf_server = _TFServer()


# 注册退出清理
def _cleanup_tf_server():
    _tf_server._cleanup()


atexit.register(_cleanup_tf_server)


# ============================================================================
# 辅助函数
# ============================================================================


def _to_np(x):
    """统一转 numpy array(兼容 torch.Tensor / tf.EagerTensor / numpy array / Python 标量)"""
    if hasattr(x, "detach"):
        # torch.Tensor → numpy(bfloat16 输入超出本算子 dtype 域, 不作处理)
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _is_bf16(x):
    """检测输入是否为 bfloat16(按 dtype 名判断, 不依赖框架 import)"""
    return "bfloat16" in str(getattr(x, "dtype", ""))


# TF subprocess 支持的 numpy dtype(fp16/fp32/fp64, 均按提升口径计算)
_TF_SUPPORTED_DTYPES = {
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
}


# ============================================================================
# 主入口
# ============================================================================


def _resolve_native_dtype(var, golden_mode):
    """还原原生输出 dtype。

    Promote 模式下浮点输入已被测试框架抬高一档(float32→float64)传入,
    本算子 dtype 域仅 float32, 提升到达的 float64 槽原生 dtype 即
    float32; raw 模式下到达 dtype 即原生 dtype。
    """
    if golden_mode == "Promote":
        return np.dtype(np.float32)
    return np.dtype(var.dtype)


def _inplace_apply_adagrad_v2_golden(*args, **kwargs):
    """InplaceApplyAdagradV2 golden(兼容 kernel 与 aclnn 两种位置参数布局)。

    kernel 模式: args = (var, accum, lr, grad), 4 个 numpy 数组按位置传入
    aclnn 模式: 按 C header 参数布局传位置参数
                args = (var, accum, lr, grad, epsilon, updateSlots, outVar, outAccum, ...)
                tensor 位传 torch.Tensor, scalar 位传 scalar, attr 位传 attr 值

    两种模式都取前 4 个作为输入, epsilon/update_slots 优先从 kwargs 取
    (kernel 模式), 回退到位置参数(aclnn 模式)。
    use_locking 不消费(本算子仅支持 false, TF 侧固定传 false)。

    路由策略(fail-fast, 无静默回退):
      - float16/float32/float64 + 非 bf16 → 持久化 subprocess 实调
        tf.raw_ops.ResourceApplyAdagradV2(提升精度计算); TF 子进程异常显式上抛,
        不做任何静默降级(ImportError/异常驱动回退属违禁形态)
      - bfloat16 等 TF 计算核不支持的 dtype → 显式报错(本算子 dtype 域仅
        float32, 该类输入已超出声明域, 无可靠参考路径)

    Returns:
        list of 2 numpy arrays: [var_out, accum_out](原生 dtype 交付)
    """
    # 检测 bfloat16(按 dtype 名, 不依赖框架 import)
    orig_is_bf16 = _is_bf16(args[0])

    # 统一转 numpy(兼容 torch.Tensor / numpy / Python scalar)
    var = _to_np(args[0])
    accum = _to_np(args[1])
    lr_tensor = _to_np(args[2])
    grad = _to_np(args[3])

    # 提取标量 lr
    lr = float(lr_tensor.flat[0]) if lr_tensor.size > 0 else 0.0

    # 提取 attributes(kernel 模式从 kwargs, aclnn 模式从位置参数回退)
    # aclnn 头文件布局: var, accum, lr, grad, epsilon, updateSlots, outVar, outAccum
    epsilon = float(kwargs.get("epsilon", args[4] if len(args) > 4 else 1e-10))
    update_slots = kwargs.get(
        "update_slots", kwargs.get("updateSlots", args[5] if len(args) > 5 else True)
    )

    # 参数 dtype 契约对齐: epsilon 为 float32 必填属性, lr 为 float32 张量的
    # 首元素(标量因子), 被测算子均按 float32 消费(TilingData float /
    # GM 首元素读取)。两值先量化到 float32 再进入高精度计算核, 使分母
    # sqrt(accum_new) + epsilon 与标量因子与被测算子的实际取值一致
    # (epsilon=1e-10 这类十进制字面值在 float64 与 float32 之间存在
    # 约 1e-8 量级相对差, 直接以 float64 原值参与计算会在 epsilon 主导
    # 分母的输入上引入系统性偏差)。
    lr = float(np.float32(lr))
    epsilon = float(np.float32(epsilon))

    golden_mode = kwargs.get("golden_mode")
    native_dtype = _resolve_native_dtype(var, golden_mode)

    # 记录原始 numpy dtype(用于路由判断)
    original_np_dtype = var.dtype

    # 判断是否走 TF: fp16/fp32/fp64 + 非 bf16
    use_tf = not orig_is_bf16 and np.dtype(original_np_dtype) in _TF_SUPPORTED_DTYPES

    if not use_tf:
        # TF 计算核不支持的 dtype(如 bfloat16)且超出本算子声明 dtype 域(仅
        # float32)——无可靠参考路径, 显式报错, 禁止静默 numpy 现算降级。
        raise ValueError(
            "InplaceApplyAdagradV2 golden: 输入 dtype %s 不受 TF 计算核支持"
            "(本算子 dtype 域仅 float32), 拒绝静默降级" % (np.dtype(original_np_dtype),)
        )

    # TF 主路径: 子进程异常(启动失败/计算失败)显式上抛, 不做静默回退。
    out_var, out_accum = _tf_server.compute(
        var.copy(), accum.copy(), grad, lr, epsilon, update_slots
    )
    outputs = [out_var, out_accum]

    # 原生 dtype 交付(Promote 模式还原 float32; raw 模式保持输入 dtype)
    return [o.astype(native_dtype, copy=False) for o in outputs]


def tensorflow_apply_adagrad_v2_golden(
    var,
    accum,
    lr,
    epsilon,
    grad,
    use_locking=False,
    update_slots=True,
    name=None,
    **kwargs,
):
    """TF API 参数序入口(var, accum, lr, epsilon, grad)。

    按 tf.raw_ops.ApplyAdagradV2 的形参序接受输入, 复用同一计算核
    (实调 tf.raw_ops.ResourceApplyAdagradV2, 两算子数值语义一致);
    name/use_locking 不参与计算。
    """
    del name, use_locking
    return _inplace_apply_adagrad_v2_golden(
        var, accum, lr, grad, epsilon=epsilon, update_slots=update_slots, **kwargs
    )


class _TorchThirdParty:
    """torch 参考实现(与 TF 计算核不同源的交叉验证方)。"""

    def __init__(self, **kwargs):
        # 构造期下发的属性 kwargs(如 use_locking)不参与 torch 侧计算,显式忽略,
        # 与 __call__ 接受 **kwargs 的形态对齐
        del kwargs

    def __call__(
        self, var, accum, lr, grad, epsilon=1e-10, update_slots=True, **kwargs
    ):
        import torch  # lazy import(见模块 docstring 导入纪律)

        del kwargs
        accum_new = accum + grad * grad if update_slots else accum
        var_new = var - lr * grad / (torch.sqrt(accum_new) + epsilon)
        return [var_new, accum_new]


class InplaceApplyAdagradV2Spec:
    """算子原生参数序(var, accum, lr, grad)的测试规范。"""

    golden = staticmethod(_inplace_apply_adagrad_v2_golden)
    third_party = {"torch": _TorchThirdParty}
    tolerance = {"float32": {"standard": "cross_check", "level": "L2"}}


class InplaceApplyAdagradV2TfSpec:
    """TF API 参数序(var, accum, lr, epsilon, grad)的测试规范。"""

    golden = staticmethod(tensorflow_apply_adagrad_v2_golden)
    third_party = {"torch": _TorchThirdParty}
    tolerance = {"float32": {"standard": "cross_check", "level": "L2"}}
