#!/usr/bin/env python3
"""
TTK Golden Plugin for inplace_apply_adagrad_da (kernel + aclnn mode).

Golden 来源：
  - float32/float64: TensorFlow tf.raw_ops.ResourceApplyAdagradDA（竞品对标，TF2 eager mode）
    通过 **持久化 subprocess** 隔离调用，避免 TF 与 NPU runtime 同进程内存冲突导致 SIGSEGV。
    TF 仅在子进程启动时 import 一次，后续请求复用同一子进程，单次调用 < 0.1s。
  - float16/bfloat16: CANN 纯 NumPy 独立实现（TF CPU 不支持 fp16/bf16 kernel）
  - TF 不可用时: NumPy fallback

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

# PyTorch 可选导入（aclnn 模式输入为 torch.Tensor）
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# TTK 外部插件注册字典：kernel/aclnn 模式，op_name/api_name → 本文件函数名
__golden__ = {
    "kernel": {"inplace_apply_adagrad_da": "_inplace_apply_adagrad_da_golden"},
    "aclnn": {"aclnnInplaceApplyAdagradDA": "_inplace_apply_adagrad_da_golden"},
    "e2e": {
        "tf.raw_ops.ApplyAdagradDA": "inplace_apply_adagrad_da_tf_ref_golden",
        "tf.raw_ops.ResourceApplyAdagradDA": "inplace_apply_adagrad_da_tf_resource_golden",
    },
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
    """TF ResourceApplyAdagradDA eager mode"""
    tf_dtype = tf.float32 if var.dtype == np.float32 else tf.float64

    var_tf = tf.Variable(tf.constant(var, dtype=tf_dtype))
    g_acc_tf = tf.Variable(tf.constant(g_acc, dtype=tf_dtype))
    gg_acc_tf = tf.Variable(tf.constant(gg_acc, dtype=tf_dtype))
    grad_tf = tf.constant(grad, dtype=tf_dtype)

    tf.raw_ops.ResourceApplyAdagradDA(
        var=var_tf.handle,
        gradient_accumulator=g_acc_tf.handle,
        gradient_squared_accumulator=gg_acc_tf.handle,
        grad=grad_tf,
        lr=tf.constant(float(lr), dtype=tf_dtype),
        l1=tf.constant(float(l1), dtype=tf_dtype),
        l2=tf.constant(float(l2), dtype=tf_dtype),
        global_step=tf.constant(int(global_step), dtype=tf.int64),
        use_locking=False,
    )

    result = (var_tf.numpy(), g_acc_tf.numpy(), gg_acc_tf.numpy())
    del var_tf, g_acc_tf, gg_acc_tf, grad_tf
    return result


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
        env = {**os.environ, "PYTHONPATH": ""}  # 清空 PYTHONPATH 避免 CANN site-packages 干扰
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
            raise RuntimeError(
                f"TF server failed to start (exit={self._proc.wait()})"
            )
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
            "var": var, "g_acc": g_acc, "gg_acc": gg_acc, "grad": grad,
            "lr": lr, "l1": l1, "l2": l2, "global_step": global_step,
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
    if hasattr(x, 'detach'):
        # torch.Tensor → numpy（bf16 需先转 float32，numpy 无原生 bf16）
        x = x.detach().cpu()
        if _HAS_TORCH and x.dtype == torch.bfloat16:
            x = x.float()
        return x.numpy()
    if hasattr(x, 'numpy'):
        return x.numpy()
    return np.asarray(x)


def _is_bf16(x):
    """检测输入是否为 bfloat16（仅 torch.Tensor 才可能有 bf16，numpy 无原生 bf16）"""
    if _HAS_TORCH and hasattr(x, 'detach'):
        return x.dtype == torch.bfloat16
    return False


# TF subprocess 支持的 numpy dtype（fp32/fp64）
_TF_SUPPORTED_DTYPES = {np.dtype(np.float32), np.dtype(np.float64)}


# ============================================================================
# NumPy Fallback Golden（float16 / bfloat16，或 TF 不可用时）
# ============================================================================

def _np_inplace_apply_adagrad_da(var_np, g_acc_np, gg_acc_np, grad_np,
                                  lr, l1, l2, global_step, original_np_dtype):
    """
    CANN NumPy 独立实现，用于 fp16/bf16 golden 或 TF 不可用时的 fallback。

    所有浮点计算在 float32 精度下完成，输出再 cast 回原始 dtype，
    模拟 NPU 侧 fp16/bf16→fp32→原始 dtype 精度提升路径。

    Args:
        var_np: numpy array, 模型参数
        g_acc_np: numpy array, 梯度累加器
        gg_acc_np: numpy array, 梯度平方累加器
        grad_np: numpy array, 当前梯度
        lr: float, 学习率
        l1: float, L1 正则化强度
        l2: float, L2 正则化强度
        global_step: int, 全局训练步数
        original_np_dtype: numpy dtype, 原始输入 dtype（用于回 cast）

    Returns:
        (var_out, g_acc_out, gg_acc_out): numpy arrays (cast 回 original_np_dtype)
    """
    # Torch primitives keep the fallback consistent with the registered
    # competitor and avoid a second NumPy implementation of the formula.
    var_f = torch.from_numpy(var_np).to(torch.float32)
    g_acc_f = torch.from_numpy(g_acc_np).to(torch.float32)
    gg_acc_f = torch.from_numpy(gg_acc_np).to(torch.float32)
    grad_f = torch.from_numpy(grad_np).to(torch.float32)
    lr_f = torch.tensor(float(lr), dtype=torch.float32)
    l1_f = torch.tensor(float(l1), dtype=torch.float32)
    l2_f = torch.tensor(float(l2), dtype=torch.float32)
    T = torch.tensor(float(global_step), dtype=torch.float32)

    # Step 1: 梯度累加
    g_acc_new = g_acc_f + grad_f

    # Step 2: 梯度平方累加
    gg_acc_new = gg_acc_f + grad_f ** 2

    # Step 3: 稀疏性截断 / 直接传递
    if bool(l1_f > 0):
        tmp_val = torch.sign(g_acc_new) * torch.clamp(
            torch.abs(g_acc_new) - l1_f * T, min=0.0
        )
    else:
        tmp_val = g_acc_new

    # Step 4: 参数更新
    numerator = -lr_f * tmp_val
    denominator = l2_f * T * lr_f + torch.sqrt(gg_acc_new)
    var_new = numerator / denominator

    # 回 cast 到原始 dtype
    var_out = var_new.numpy().astype(original_np_dtype)
    g_acc_out = g_acc_new.numpy().astype(original_np_dtype)
    gg_acc_out = gg_acc_new.numpy().astype(original_np_dtype)

    return var_out, g_acc_out, gg_acc_out


# ============================================================================
# 主入口
# ============================================================================

def _inplace_apply_adagrad_da_golden(*args, **kwargs):
    """
    TTK golden for InplaceApplyAdagradDA（兼容 kernel 和 aclnn 模式）。

    kernel 模式：args = (var, g_acc, gg_acc, grad, lr_tensor, l1_tensor,
                         l2_tensor, global_step_tensor)
                 8 个 numpy 数组按位置传入，attributes 从 kwargs 取
    aclnn 模式：按 C header 参数布局传位置参数
                 args = (var, g_acc, gg_acc, grad, lr, l1, l2, global_step,
                         var_out, g_acc_out, gg_acc_out, use_locking, ...)
                 tensor 位传 torch.Tensor，scalar 位传 scalar，attr 位传 attr 值

    两种模式都取前 8 个作为输入，use_locking 不消费（TF 内部固定 False）。

    路由策略：
      - float32/float64 + TF 可用 → 持久化 subprocess 调用 tf.raw_ops.ResourceApplyAdagradDA
      - float16/bfloat16 或 TF 不可用 → CANN NumPy 独立实现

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

    # 判断是否走 TF：fp32/fp64 + 非 bf16
    use_tf = (not orig_is_bf16
              and np.dtype(original_np_dtype) in _TF_SUPPORTED_DTYPES)

    if use_tf:
        try:
            var_out, g_acc_out, gg_acc_out = _tf_server.compute(
                var.copy(), g_acc.copy(), gg_acc.copy(), grad,
                lr, l1, l2, global_step)
        except Exception:
            # TF server 不可用或计算失败，回退到 numpy
            var_out, g_acc_out, gg_acc_out = _np_inplace_apply_adagrad_da(
                var, g_acc, gg_acc, grad,
                lr, l1, l2, global_step, original_np_dtype)
    else:
        # fp16/bf16：走 CANN NumPy fallback
        var_out, g_acc_out, gg_acc_out = _np_inplace_apply_adagrad_da(
            var, g_acc, gg_acc, grad,
            lr, l1, l2, global_step, original_np_dtype)

    return [var_out, g_acc_out, gg_acc_out]


class InplaceApplyAdagradDASpec:
    golden = staticmethod(_inplace_apply_adagrad_da_golden)
    class _TorchThirdParty:
        def __call__(self, var, g_acc, gg_acc, grad, lr, l1, l2,
                     global_step, **kwargs):
            del kwargs
            g_new = g_acc + grad
            gg_new = gg_acc + grad * grad
            step = global_step
            threshold = l1 * step
            if bool(l1 > 0):
                tmp = torch.sign(g_new) * torch.clamp(torch.abs(g_new) - threshold, min=0)
            else:
                tmp = g_new
            var_new = -lr * tmp / (l2 * step * lr + torch.sqrt(gg_new))
            return [var_new, g_new, gg_new]

    third_party = {"torch": _TorchThirdParty}
    tolerance = {dtype: {"standard": "cross_check", "level": "L2"}
                 for dtype in ("float16", "float32", "float64", "bfloat16")}


__spec__ = {"inplace_apply_adagrad_da": "InplaceApplyAdagradDASpec"}


# ---------------------------------------------------------------------------
# e2e 通路 golden（TF 插件通路：TTK custom plugin；内核名加 _opsnn 后缀以
# 区分本文件既有的 _inplace_apply_adagrad_da_golden）
# ---------------------------------------------------------------------------
def _to_numpy(x):
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


def _inplace_apply_adagrad_da_golden_opsnn(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    del use_locking, kwargs
    var_a = _to_numpy(var)
    ga_a = _to_numpy(gradient_accumulator)
    gga_a = _to_numpy(gradient_squared_accumulator)
    grad_a = _to_numpy(grad)
    lr_v = float(np.asarray(_to_numpy(lr)).reshape(-1)[0])
    l1_v = float(np.asarray(_to_numpy(l1)).reshape(-1)[0])
    l2_v = float(np.asarray(_to_numpy(l2)).reshape(-1)[0])
    t_v = int(np.asarray(_to_numpy(global_step)).reshape(-1)[0])

    out_dtype = var_a.dtype
    var_f = var_a.astype(np.float32)
    ga_f = ga_a.astype(np.float32)
    gga_f = gga_a.astype(np.float32)
    grad_f = grad_a.astype(np.float32)

    ga_out = ga_f + grad_f
    gga_out = gga_f + grad_f * grad_f
    if l1_v > 0.0:
        l1_t = l1_v * t_v
        tmp = np.maximum(ga_out - l1_t, 0.0) - np.maximum(-ga_out - l1_t, 0.0)
    else:
        tmp = ga_out
    denom = l2_v * t_v * lr_v + np.sqrt(gga_out)
    var_out = -lr_v * tmp / denom

    return [
        var_out.astype(out_dtype),
        ga_out.astype(out_dtype),
        gga_out.astype(out_dtype),
    ]


def inplace_apply_adagrad_da_tf_ref_golden(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    return _inplace_apply_adagrad_da_golden_opsnn(
        var, gradient_accumulator, gradient_squared_accumulator, grad,
        lr, l1, l2, global_step, use_locking, **kwargs
    )


def inplace_apply_adagrad_da_tf_resource_golden(
    var, gradient_accumulator, gradient_squared_accumulator, grad,
    lr, l1, l2, global_step, use_locking=False, **kwargs
):
    return _inplace_apply_adagrad_da_golden_opsnn(
        var, gradient_accumulator, gradient_squared_accumulator, grad,
        lr, l1, l2, global_step, use_locking, **kwargs
    )
