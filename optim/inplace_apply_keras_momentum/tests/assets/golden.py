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
"""InplaceApplyKerasMomentum TestSpec (Kernel / GEIR 通路)。

公式 (Keras Momentum 语义, 与 TF ResourceApplyKerasMomentum 一致, 严禁与
ApplyMomentum 标准公式混淆):
    accum_new = momentum * accum - lr * grad
    标准模式:   var_new = var + accum_new
    Nesterov:  var_new = var + momentum * accum_new - lr * grad

输入 (5 个, 位置顺序与 def.cpp 一致): var, accum, lr, grad, momentum
    - var/accum/grad: FP32/FP16/BF16, ND, 三者 shape 严格一致, rank ∈ [0,8]
    - lr/momentum:    FP32 固定, rank-0 标量
输出 (2 个): var_out, accum_out (与输入同 shape/dtype, inplace 语义)

通路与对标识别:
    - Kernel / GEIR (GEIR 复用 Kernel spec): 注册名 "inplace_apply_keras_momentum",
      golden 收 numpy.ndarray、返回 list[numpy.ndarray]。
    - ACLNN 未交付 (REQUIREMENTS 调用方式表 ☐), torch_npu 无对应算子 (☐),
      均无需 spec 条目; TF 图模式经 TF 插件映射对接 (非 ttk spec 通路)。
    - 竞品 = TensorFlow tf.raw_ops.ResourceApplyKerasMomentum (REQUIREMENTS v1.1
      "三方标杆对标 TensorFlow"), 直接竞品 API 存在 -> golden/third_party 均用
      TF 竞品, level L1 (TF 竞品口径)。

精度口径 (双标杆, 与 ttk cross_check 设计对齐):
    - golden = 高精度真值。三方 (cross_check) 场景框架自动 golden_mode=Promote:
      输入已按 DTYPE_PROMOTE_MAP 抬档 (fp16/bf16->fp32, fp32->fp64), golden 按
      收到 dtype 直接跑 TF op、零 cast 透传 (TF op 原生支持 half/float/double),
      不得强制降回 FP32 或 cast 回原 dtype (否则真值与竞品同粒度, cross_check
      ratio 分母归零 -> ratio=inf)。FP16 的 ±65504 饱和属算子语义 (kernel
      Mins/Maxs 先饱和再 CAST_ROUND), 在抬档域按 original_output_dtypes 建模;
      BF16 指数域同 FP32 不饱和。
    - 两方 (非 Promote) 场景 golden 收原生 dtype: FP16/BF16 经 FP32 中间计算后
      cast 回 (kernel SCH_MODE=1 语义, spec numerical_stability
      fp32_upcast_for_half_precision; FP16 cast 回前 ±65504 饱和对齐 kernel),
      FP32 原生直算 (SCH_MODE=0)。
    - third_party = TF 竞品原生口径: 不升精度, 直接在输入原 dtype 下调用 TF op
      (BF16 该 op 无 GPU kernel, 回退 CPU; 其余走服务端默认放置, 不硬编码
      device)。注意 TF op 要求五输入同 dtype, lr/momentum 会被 cast 到 var
      dtype —— 与 kernel 的 FP32 标量寄存器语义存在竞品侧固有精度差, 属对标
      口径差异 (REQUIREMENTS "相对 TF 的精度优势" 条目), cross_check ratio
      按 NPU/竞品误差比吸收。
    - 计算全部在 TF op 内完成, 无 numpy 计算; numpy 仅做 dtype 桥接 (含
      BF16-as-void) 与 FP16 饱和限幅 (建模 kernel Mins/Maxs, 属 cast 语义)。
      tensorflow/numpy 一律函数内延迟导入 (PR#158 口径), 模块顶层零三方依赖。

边界行为:
    空 tensor 空入空出 (kernel totalElements=0 -> SetBlockDim(1) 直接返回);
    标量 rank-0 (kernel EnsureNotScalar -> {1}); NaN/inf 逐元素传播;
    FP16 溢出饱和 ±65504 (kernel 与 golden 一致; TF 原生 fp16 溢出为 inf,
    属竞品自身行为, 由 cross_check 特殊值路径/率值口径仲裁)。
"""

from contextlib import nullcontext

__spec__ = {"inplace_apply_keras_momentum": "InplaceApplyKerasMomentumTestSpec"}

FP16_MAX = 65504.0


def _tf_dtype_from_name(dtype):
    """dtype 名称/元数据 -> tf.DType。"""
    import tensorflow as tf

    dt_str = str(dtype).lower()
    if "bfloat16" in dt_str or dt_str in {"|v2", "v2"}:
        return tf.bfloat16
    if "float16" in dt_str:
        return tf.float16
    if "float64" in dt_str:
        return tf.float64
    if "float32" in dt_str:
        return tf.float32
    return None


def _resolve_tf_dtype(np_arr):
    """从 numpy 数组推断 TF dtype, 处理 BF16-as-void。"""
    import numpy as np
    import tensorflow as tf

    arr = np.asarray(np_arr)
    resolved = _tf_dtype_from_name(arr.dtype)
    if resolved is not None:
        return resolved
    if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
        return tf.bfloat16
    return tf.float32


def _resolve_original_tf_dtype(var, kwargs):
    """解析接口原始 dtype (Promote 模式下为抬档前 dtype)。

    主路径: ttk 注入的 original_output_dtypes (output_generation.py 在 Promote
    临时改写 context dtype 期间保持声明 dtype 可用)。
    兜底: testcase_name 标记 -> 收到 dtype 推断。
    """
    import tensorflow as tf

    output_dtypes = kwargs.get("original_output_dtypes")
    if output_dtypes:
        resolved = _tf_dtype_from_name(output_dtypes[0])
        if resolved is not None:
            return resolved

    testcase_name = str(kwargs.get("testcase_name", "")).lower()
    for marker, dtype in (("bf16", tf.bfloat16), ("bfloat16", tf.bfloat16),
                          ("fp16", tf.float16), ("float16", tf.float16),
                          ("fp32", tf.float32), ("float32", tf.float32)):
        if marker in testcase_name:
            return dtype
    return _resolve_tf_dtype(var)


def _to_bridge_numpy(arr, target_np_dtype):
    """任意 dtype numpy -> target (float32/float64) 桥接, BF16-as-void 位扩展。

    0-d 数组不支持变 itemsize 的 view, 先展平再恢复 shape。
    """
    import numpy as np

    a = np.asarray(arr)
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        shape = a.shape
        u16 = np.ascontiguousarray(a).reshape(-1).view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        a = u32.view(np.float32).reshape(shape)
    return np.asarray(a, dtype=target_np_dtype)


def _run_tf_op(var_np, accum_np, lr_np, grad_np, mom_np, tf_dtype,
               use_nesterov, use_locking, device=None):
    """执行 TF ResourceApplyKerasMomentum, 全部输入已桥接为 tf_dtype 对应 numpy。

    device: None = 默认放置 (GPU 服务端用 GPU, CPU 环境用 CPU, 不硬编码);
            "/CPU:0" = BF16 (该 op 无 GPU bf16 kernel)。
    """
    import tensorflow as tf

    with tf.device(device) if device else nullcontext():
        var_v = tf.Variable(var_np, dtype=tf_dtype)
        accum_v = tf.Variable(accum_np, dtype=tf_dtype)
        lr_t = tf.constant(lr_np, dtype=tf_dtype)
        grad_t = tf.constant(grad_np, dtype=tf_dtype)
        mom_t = tf.constant(mom_np, dtype=tf_dtype)

        tf.raw_ops.ResourceApplyKerasMomentum(
            var=var_v.handle,
            accum=accum_v.handle,
            lr=lr_t,
            grad=grad_t,
            momentum=mom_t,
            use_locking=bool(use_locking),
            use_nesterov=bool(use_nesterov),
        )
    return var_v.numpy(), accum_v.numpy()


def _saturate_fp16(arr):
    """FP16 ±65504 饱和 (建模 kernel Mins/Maxs 先饱和再 CAST_ROUND 的算子语义)。"""
    import numpy as np

    return np.clip(arr, -FP16_MAX, FP16_MAX)


def _cast_back(var_out, accum_out, tf_dtype):
    """FP32 计算结果 cast 回原始 dtype (仅两方原生模式使用)。"""
    import numpy as np
    import tensorflow as tf

    if tf_dtype == tf.float16:
        var_out = _saturate_fp16(var_out).astype(np.float16)
        accum_out = _saturate_fp16(accum_out).astype(np.float16)
    elif tf_dtype == tf.bfloat16:
        var_out = tf.cast(tf.constant(var_out, dtype=tf.float32), tf.bfloat16).numpy()
        accum_out = tf.cast(tf.constant(accum_out, dtype=tf.float32), tf.bfloat16).numpy()
    else:
        var_out = np.asarray(var_out, dtype=np.float32)
        accum_out = np.asarray(accum_out, dtype=np.float32)
    return var_out, accum_out


def inplace_apply_keras_momentum_golden(var, accum, lr, grad, momentum,
                                        use_nesterov=False, use_locking=False, **kwargs):
    """InplaceApplyKerasMomentum golden (kernel/GEIR 流程, numpy 入出)。

    Args:
        var/accum/grad: numpy array (FP32/FP16/BF16 或 Promote 抬档后 FP32/FP64)
        lr/momentum: numpy 标量 (FP32, Promote 下 FP64)
        use_nesterov/use_locking: bool 属性
        **kwargs: 框架元信息; golden_mode=="Promote" 表示三方场景输入已抬档,
                  original_output_dtypes 给出抬档前声明 dtype

    Returns:
        [var_out, accum_out]: 两方模式与输入原始 dtype 一致; Promote 模式与
        收到 (抬档后) dtype 一致, 零 cast 透传。
    """
    import numpy as np
    import tensorflow as tf

    orig_tf_dtype = _resolve_original_tf_dtype(var, kwargs)
    promote = kwargs.get("golden_mode") == "Promote"

    lr_scalar = np.asarray(lr).reshape(())
    mom_scalar = np.asarray(momentum).reshape(())

    if promote:
        # ---- Promote: 按收到 dtype 零 cast 透传 (fp32⟺原fp16/bf16, fp64⟺原fp32) ----
        recv = np.asarray(var).dtype
        is_fp64 = recv.kind == "f" and recv.itemsize == 8
        compute_np = np.float64 if is_fp64 else np.float32
        compute_tf = tf.float64 if is_fp64 else tf.float32

        var_out, accum_out = _run_tf_op(
            _to_bridge_numpy(var, compute_np), _to_bridge_numpy(accum, compute_np),
            _to_bridge_numpy(lr_scalar, compute_np), _to_bridge_numpy(grad, compute_np),
            _to_bridge_numpy(mom_scalar, compute_np), compute_tf,
            use_nesterov, use_locking,
        )
        # FP16 饱和属算子语义, 在抬档域建模 (bf16/fp32 不饱和)
        if orig_tf_dtype == tf.float16:
            var_out = _saturate_fp16(var_out)
            accum_out = _saturate_fp16(accum_out)
        return [var_out.astype(compute_np), accum_out.astype(compute_np)]

    # ---- 原生模式 (两方): kernel SCH_MODE 语义 ----
    if orig_tf_dtype in (tf.float16, tf.bfloat16):
        # SCH_MODE=1: 升 FP32 中间计算 (spec numerical_stability), cast 回原 dtype
        var_out, accum_out = _run_tf_op(
            _to_bridge_numpy(var, np.float32), _to_bridge_numpy(accum, np.float32),
            _to_bridge_numpy(lr_scalar, np.float32), _to_bridge_numpy(grad, np.float32),
            _to_bridge_numpy(mom_scalar, np.float32), tf.float32,
            use_nesterov, use_locking,
        )
        var_out, accum_out = _cast_back(var_out, accum_out, orig_tf_dtype)
        return [var_out, accum_out]

    # SCH_MODE=0: FP32 原生直算
    var_out, accum_out = _run_tf_op(
        _to_bridge_numpy(var, np.float32), _to_bridge_numpy(accum, np.float32),
        _to_bridge_numpy(lr_scalar, np.float32), _to_bridge_numpy(grad, np.float32),
        _to_bridge_numpy(mom_scalar, np.float32), tf.float32,
        use_nesterov, use_locking,
    )
    return [var_out, accum_out]


class InplaceApplyKerasMomentumTestSpec:
    """InplaceApplyKerasMomentum 测试规范 — Kernel / GEIR 通路。

    golden: TF 竞品高精度真值 (Promote 透传 / 原生模式 kernel SCH_MODE 语义)。
    third_party: TF 竞品原生 dtype 口径 (L1)。
    """

    golden = staticmethod(inplace_apply_keras_momentum_golden)

    class ThirdPartyImpl:
        """三方标杆 — tf.raw_ops.ResourceApplyKerasMomentum 竞品原生口径。

        不升精度, 直接在输入原 dtype 下计算。BF16 该 op 无 GPU kernel, 钉 CPU;
        其余不硬编码 device (GPU 服务端默认放置 GPU, CPU 环境放置 CPU)。
        lr/momentum cast 到 var dtype 为 TF op 同 dtype 约束所迫 (竞品固有口径,
        与 kernel FP32 标量寄存器语义的差异由 cross_check ratio 吸收)。
        """

        def __init__(self, *, use_nesterov=False, use_locking=False, **kwargs):
            del kwargs
            self.use_nesterov = use_nesterov
            self.use_locking = use_locking

        def __call__(self, var, accum, lr, grad, momentum, **kwargs):
            """Args: 5 个 tf.Tensor (原始 dtype)。Returns: [var_out, accum_out]。"""
            del kwargs
            import tensorflow as tf

            tf_dtype = var.dtype
            device = "/CPU:0" if tf_dtype == tf.bfloat16 else None
            with tf.device(device) if device else nullcontext():
                var_v = tf.Variable(var, dtype=tf_dtype)
                accum_v = tf.Variable(accum, dtype=tf_dtype)
                lr_t = tf.reshape(tf.cast(lr, tf_dtype), ())
                grad_t = tf.cast(grad, tf_dtype)
                mom_t = tf.reshape(tf.cast(momentum, tf_dtype), ())

                tf.raw_ops.ResourceApplyKerasMomentum(
                    var=var_v.handle,
                    accum=accum_v.handle,
                    lr=lr_t,
                    grad=grad_t,
                    momentum=mom_t,
                    use_locking=bool(self.use_locking),
                    use_nesterov=bool(self.use_nesterov),
                )
                return [var_v.read_value(), accum_v.read_value()]

    third_party = {"tf": ThirdPartyImpl}

    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
