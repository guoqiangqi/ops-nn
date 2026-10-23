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
"""
TTK Golden Plugin for inplace_apply_adagrad_da (kernel mode).

Golden 来源（单一 TF 参考, 无小算子拼接回退）：
  - 全部 dtype: TensorFlow tf.compat.v1.raw_ops.ApplyAdagradDA（竞品对标,
    图模式 + compat.v1 Variable + Session）
    通过 **持久化 subprocess** 隔离调用，避免 TF 与 NPU runtime 同进程内存冲突导致 SIGSEGV。
    TF 仅在子进程启动时 import 一次，后续请求复用同一子进程，单次调用 < 0.1s。
  - float16/bfloat16: 输入提升 fp32 计算、结果 cast 回原 dtype
    （TF 无 fp16 kernel, CPU/GPU 注册表仅 FLOAT/DOUBLE; 对齐算子公开契约
    README/DESIGN.md §3.5: fp16 输入 Cast fp32 计算、RNE 回写）
  - TF 不可用或计算失败: 显式 RuntimeError（参考身份唯一, 不静默降级）

GPU 腿（third_party, provider=tf）: 同一 TF ApplyAdagradDA 经 ttk.conf remote
端点（A100）执行, executor 注入 device（/device:GPU:0）显式 GPU placement;
fp16 同样升 fp32。

公式：
  g_out    = g_acc + grad
  gg_out   = gg_acc + grad^2
  T        = float(global_step)
  tmp_val  = sign(g_out) * max(|g_out| - l1*T, 0)   if l1 > 0
             g_out                                    if l1 = 0
  var_out  = -lr * tmp_val / (l2 * T * lr + sqrt(gg_out))

根因分析：
  TF 和 NPU runtime（libascendcl.so 等）无法在同一进程中共存。
  TTK worker 进程在执行 kernel 时加载 NPU runtime，此后 import TF 会导致随机 SIGSEGV。
  即使设置 TF_NUM_INTRAOP_THREADS=1 / TF_NUM_INTEROP_THREADS=1 也无法避免。
  解决方案：TF 在独立子进程中运行，子进程不加载 NPU runtime，通过 stdin/stdout 通信。
"""

import atexit
import os
import pickle
import struct
import subprocess
import sys

import numpy as np

# PyTorch 可选导入（仅输入转换的防御分支依赖; golden 参考与 third_party 全路径零 torch 依赖）
try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# TTK 外部插件注册字典：kernel 模式，op_name → 本文件函数名
# （算子构建为 aclnn_exclude，无 aclnn 入口，不注册 aclnn 模式——GOLDEN.01/ST-ACLNN-0001 修复）
__golden__ = {
    "kernel": {"inplace_apply_adagrad_da": "_inplace_apply_adagrad_da_golden"},
}


# ============================================================================
# 持久化 TF 子进程（避免 TF 与 NPU runtime 同进程冲突）
# ============================================================================

# TF server 脚本：import TF 一次，循环处理请求
# 协议：长度前缀 + pickle（8 字节 little-endian uint64 长度 + pickle 数据）
_TF_SERVER_SCRIPT = r'''
import os, sys, struct, pickle
import numpy as np

# 限制 TF 线程数（减少资源占用）
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import tensorflow as tf


def compute(var, g_acc, gg_acc, grad, lr, l1, l2, global_step):
    """TF ApplyAdagradDA 图模式（compat.v1 ref 范式, 对标 README 声明算子）"""
    tf_dtype = tf.float32 if var.dtype == np.float32 else tf.float64
    graph = tf.Graph()
    with graph.as_default():
        var_ref = tf.compat.v1.Variable(var, dtype=tf_dtype, use_resource=False)
        g_acc_ref = tf.compat.v1.Variable(g_acc, dtype=tf_dtype, use_resource=False)
        gg_acc_ref = tf.compat.v1.Variable(gg_acc, dtype=tf_dtype, use_resource=False)
        outs = tf.compat.v1.raw_ops.ApplyAdagradDA(
            var=var_ref,
            gradient_accumulator=g_acc_ref,
            gradient_squared_accumulator=gg_acc_ref,
            grad=tf.constant(grad, dtype=tf_dtype),
            lr=tf.constant(float(lr), dtype=tf_dtype),
            l1=tf.constant(float(l1), dtype=tf_dtype),
            l2=tf.constant(float(l2), dtype=tf_dtype),
            global_step=tf.constant(int(global_step), dtype=tf.int64),
            use_locking=False,
        )
        init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session(graph=graph) as session:
        session.run(init)
        _, var_out, g_acc_out, gg_acc_out = session.run(
            [outs, var_ref, g_acc_ref, gg_acc_ref]
        )
    return np.asarray(var_out), np.asarray(g_acc_out), np.asarray(gg_acc_out)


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
        break  # stdin 关闭，退出

    try:
        result = compute(**request)
        _send_msg(sys.stdout.buffer, result)
    except Exception as e:
        _send_msg(sys.stdout.buffer, {"error": str(e)})
'''


class _TFServer:
    """持久化 TF 子进程管理器。

    首次调用时启动子进程（import TF 一次），后续请求复用同一子进程。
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
            stderr=subprocess.DEVNULL,  # 丢弃 TF 日志，避免管道阻塞
            env=env,
        )
        # 等待 READY 信号（TF import 需要 ~5-10s）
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
        """确保子进程在运行，否则启动或重启"""
        if self._proc is not None and self._proc.poll() is not None:
            # 子进程已退出，清理并重启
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

    def compute(self, var, g_acc, gg_acc, grad, lr, l1, l2, global_step):
        """通过持久化子进程调用 TF 计算。

        Returns:
            (var_out, g_acc_out, gg_acc_out): numpy arrays

        Raises:
            RuntimeError: 子进程不可用且无法重启
        """
        self._ensure_running()

        request = {
            "var": var,
            "g_acc": g_acc,
            "gg_acc": gg_acc,
            "grad": grad,
            "lr": lr,
            "l1": l1,
            "l2": l2,
            "global_step": global_step,
        }
        data = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)

        try:
            self._proc.stdin.write(struct.pack("<Q", len(data)))
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            # 子进程可能已崩溃，尝试重启一次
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
        """检查 TF server 是否可用（首次调用时启动）"""
        if not self._started:
            try:
                self._ensure_running()
            except Exception:
                return False
        return self._started


# 全局 TF server 实例（每个 TTK worker 进程一个）
_tf_server = _TFServer()


# 注册退出清理
def _cleanup_tf_server():
    _tf_server._cleanup()


atexit.register(_cleanup_tf_server)


# ============================================================================
# 辅助函数
# ============================================================================


def _to_np(x):
    """统一转 numpy array（兼容 torch.Tensor / numpy array / Python scalar）"""
    if hasattr(x, "detach"):
        # torch.Tensor → numpy（bf16 需先转 float32，numpy 无原生 bf16）
        x = x.detach().cpu()
        if _HAS_TORCH and x.dtype == torch.bfloat16:
            x = x.float()
        return x.numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _is_bf16(x):
    """检测输入是否为 bfloat16（仅 torch.Tensor 才可能有 bf16，numpy 无原生 bf16）"""
    if _HAS_TORCH and hasattr(x, "detach"):
        return x.dtype == torch.bfloat16
    return False


# TF subprocess 支持的 numpy dtype（fp32/fp64）
_TF_SUPPORTED_DTYPES = {np.dtype(np.float32), np.dtype(np.float64)}


# ============================================================================
# 主入口
# ============================================================================


def _inplace_apply_adagrad_da_golden(*args, **kwargs):
    """
    TTK golden for InplaceApplyAdagradDA（kernel 模式）。

    kernel 模式：args = (var, g_acc, gg_acc, grad, lr_tensor, l1_tensor,
                         l2_tensor, global_step_tensor)
                 8 个 numpy 数组按位置传入，attributes 从 kwargs 取，
    use_locking 不消费（TF 内部固定 False）。

    路由策略（单一参考：TF ApplyAdagradDA, 无小算子拼接回退）：
      - 全部 dtype 经持久化 subprocess 调用 tf.compat.v1.raw_ops.ApplyAdagradDA
        （图模式 + compat.v1 Variable + Session, 对标 README 声明算子）
      - float16/bfloat16: 输入提升 fp32 计算、结果 cast 回原 dtype
        （TF 无 fp16 kernel, CPU/GPU 注册表仅 FLOAT/DOUBLE;
        对齐算子公开契约 README/DESIGN.md §3.5: fp16 输入 Cast fp32 计算、RNE 回写）
      - TF 不可用或计算失败: 显式 RuntimeError（golden 参考身份唯一, 不静默降级）

    Returns:
        list of 3 numpy arrays: [var_out, g_acc_out, gg_acc_out]
    """
    # 检测 bfloat16（torch.Tensor 才可能有，numpy 无原生 bf16）
    orig_is_bf16 = _is_bf16(args[0])

    # 统一转 numpy（兼容 torch.Tensor / numpy / Python scalar）
    var = _to_np(args[0])
    g_acc = _to_np(args[1])
    gg_acc = _to_np(args[2])
    grad = _to_np(args[3])
    lr_arr = _to_np(args[4])
    l1_arr = _to_np(args[5])
    l2_arr = _to_np(args[6])
    gs_arr = _to_np(args[7])

    # 提取标量值
    lr = float(lr_arr.flat[0])
    l1 = float(l1_arr.flat[0])
    l2 = float(l2_arr.flat[0])
    global_step = int(gs_arr.flat[0])

    # 记录原始 numpy dtype（用于回 cast）
    original_np_dtype = var.dtype

    # fp16/bf16 提升至 fp32 送 TF（TF CPU/GPU 均无 fp16 kernel;
    # 与算子公开契约一致: fp16 输入 Cast fp32 计算、结果 RNE 回写）
    compute_dtype = (
        np.float32
        if orig_is_bf16 or np.dtype(original_np_dtype) not in _TF_SUPPORTED_DTYPES
        else original_np_dtype
    )
    var_c = var.astype(compute_dtype)
    g_acc_c = g_acc.astype(compute_dtype)
    gg_acc_c = gg_acc.astype(compute_dtype)
    grad_c = grad.astype(compute_dtype)

    try:
        var_out, g_acc_out, gg_acc_out = _tf_server.compute(
            var_c, g_acc_c, gg_acc_c, grad_c, lr, l1, l2, global_step
        )
    except Exception as exc:
        raise RuntimeError(
            "inplace_apply_adagrad_da golden: TF ApplyAdagradDA reference "
            f"failed ({type(exc).__name__}: {exc}); golden 单一 TF 参考、"
            "无小算子拼接回退, 请检查 TF 安装"
        ) from exc

    # 回 cast 到原始 dtype
    return [
        var_out.astype(original_np_dtype),
        g_acc_out.astype(original_np_dtype),
        gg_acc_out.astype(original_np_dtype),
    ]


class InplaceApplyAdagradDASpec:
    golden = staticmethod(_inplace_apply_adagrad_da_golden)

    class _TfGpuThirdParty:
        """TF ApplyAdagradDA 第三方比对实现（TTK 远程 GPU 腿, provider=tf）。

        经 ttk.conf remote 端点（A100）的 tf executor 执行: executor 注入
        device 参数（如 "/device:GPU:0"）, 仅包裹 ApplyAdagradDA op——ref
        Variable 保持默认设备（变量 op 无 GPU kernel, 实测）。fp16 输入升
        fp32 计算、结果 cast 回原 dtype: TF 无 fp16 kernel（CPU/GPU 注册表
        仅 FLOAT/DOUBLE, 实测）, 与算子公开契约（fp16 输入 Cast fp32 计算、
        RNE 回写）的内部计算路径一致。
        """

        def __call__(
            self,
            var,
            gradient_accumulator,
            gradient_squared_accumulator,
            grad,
            lr,
            l1,
            l2,
            global_step,
            **kwargs,
        ):
            device = kwargs.pop("device", None)
            del kwargs
            import tensorflow as tf

            def to_np(x):
                return np.asarray(x)

            out_np_dtype = to_np(var).dtype
            np_dt = (
                out_np_dtype
                if np.dtype(out_np_dtype)
                in (np.dtype(np.float32), np.dtype(np.float64))
                else np.float32
            )
            tf_dt = tf.as_dtype(np_dt)

            v_np = to_np(var).astype(np_dt)
            ga_np = to_np(gradient_accumulator).astype(np_dt)
            gga_np = to_np(gradient_squared_accumulator).astype(np_dt)
            gr_np = to_np(grad).astype(np_dt)
            lr_v = float(np.asarray(to_np(lr)).reshape(-1)[0])
            l1_v = float(np.asarray(to_np(l1)).reshape(-1)[0])
            l2_v = float(np.asarray(to_np(l2)).reshape(-1)[0])
            gs_v = int(np.asarray(to_np(global_step)).reshape(-1)[0])

            graph = tf.Graph()
            with graph.as_default():
                v_ref = tf.compat.v1.Variable(v_np, dtype=tf_dt, use_resource=False)
                ga_ref = tf.compat.v1.Variable(ga_np, dtype=tf_dt, use_resource=False)
                gga_ref = tf.compat.v1.Variable(gga_np, dtype=tf_dt, use_resource=False)
                op_kwargs = dict(
                    var=v_ref,
                    gradient_accumulator=ga_ref,
                    gradient_squared_accumulator=gga_ref,
                    grad=tf.constant(gr_np, dtype=tf_dt),
                    lr=tf.constant(lr_v, dtype=tf_dt),
                    l1=tf.constant(l1_v, dtype=tf_dt),
                    l2=tf.constant(l2_v, dtype=tf_dt),
                    global_step=tf.constant(gs_v, dtype=tf.int64),
                    use_locking=False,
                )
                if device and str(device).startswith("/"):
                    with tf.device(str(device)):
                        outs = tf.compat.v1.raw_ops.ApplyAdagradDA(**op_kwargs)
                else:
                    outs = tf.compat.v1.raw_ops.ApplyAdagradDA(**op_kwargs)
                init = tf.compat.v1.global_variables_initializer()
            cfg = tf.compat.v1.ConfigProto(allow_soft_placement=False)
            with tf.compat.v1.Session(graph=graph, config=cfg) as sess:
                sess.run(init)
                _, v_out, ga_out, gga_out = sess.run([outs, v_ref, ga_ref, gga_ref])
            return [
                np.asarray(v_out).astype(out_np_dtype),
                np.asarray(ga_out).astype(out_np_dtype),
                np.asarray(gga_out).astype(out_np_dtype),
            ]

    third_party = {"tf": _TfGpuThirdParty}
    # level=L2 为 TTK cross_check 最严预设(mare 2.0/mere 1.2/rmse 1.2;
    # 未声明时默认 L1)。有意选择最严档: 2026-10 验证中 800+ 例次比对全部
    # 在 L2 档通过, 保留更强判别力(区别于仓库其他 golden 的 L1 惯例)。
    # dtype 域收敛为算子公开域 {float16, float32}(def.cpp DataType): bf16/fp64 不在算子域内,
    # 且参考路径为 fp32 计算(TF 无 fp16 kernel, golden/third_party 两条腿统一升 fp32),
    # 声明它们会造成"声明宽于实现"的不一致(GOLDEN.07/07/09 修复)。
    tolerance = {
        dtype: {"standard": "cross_check", "level": "L2"}
        for dtype in ("float16", "float32")
    }


__spec__ = {"inplace_apply_adagrad_da": "InplaceApplyAdagradDASpec"}
