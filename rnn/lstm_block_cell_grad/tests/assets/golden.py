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

"""LstmBlockCellGrad TTK TestSpec（GEIR 通路，kernel plugin 模式）— golden 进程内直调
CPU tf.raw_ops.LSTMBlockCellGrad，dtype 直通口径。

三方交叉比对（cross_check，TTK 2.1 商用标准）：
- golden:      CPU 上 tf.raw_ops.LSTMBlockCellGrad（标准实现，无手写误差风险）
- third_party: 竞品侧 tf.raw_ops.LSTMCellGrad（ThirdPartyImpl 类形式，由 TTK 框架在
               隔离子进程执行；原生 dtype 直通，不升精度、零数据转换）
- NPU:         Ascend C 实现的算子（被测实现）

交付口径（GEIR-only）：
- __spec__ 双键注册：kernel 模式 op_name（lstm_block_cell_grad）+ GEIR/OpType
  （LSTMBlockCellGrad，PascalCase——tests/st/arch35 下 GEIR CSV 的 op_name）；
  不注册 aclnn 键。
- dtype 直通：dtype 域仅 {fp32, fp16}（def.cpp 仅注册 DT_FLOAT/DT_FLOAT16）。
  fp16 原样直调 TF half kernel 原生路径（逐算子 fp16 舍入），禁止提升 FP32 再回转；
  fp32 直算；输出保留 TF 返回 dtype（fp16 入 → fp16 出，与 TF 原生行为一致；
  cross_check 比对时 TTK 统一 promote_types 三方输出到公共精度域）。
  其他 dtype 一律显式 TypeError，不做降级/位桥。
- Promote 守卫：cross_check 场景 TTK 强制 golden_mode=Promote 并按 DTYPE_PROMOTE_MAP
  抬档输入（fp16→fp32、fp32→fp64），此时 kwargs['input_dtypes'] 已被污染。守卫按
  无损逆映射回转原生 dtype 再直调 TF（到达 fp32 ⇒ 原生 fp16、到达 fp64 ⇒ 原生 fp32；
  fp32→fp64→fp32 恒等往返数值不变）——本算子 dtype 域仅 {fp16, fp32}，逆映射无歧义，
  anchor 与两方 golden 位级一致。
- TF 求值分组以本 golden 为准：TF half kernel 对门微分项存在求值分组（如 df_pre 按
  dcs*(f*(1-f))*cs_prev 分组结合），spec formula 仅作语义锚定，期望值一律以 TF 直调
  输出为准。

【客户明示裁定】golden 在进程内直接 import tensorflow 并调用 CPU
tf.raw_ops.LSTMBlockCellGrad（覆盖 ttk-gen-contract「golden 内禁止直接 import 竞品
框架」的模板默认警示）。同进程 TF×aclrt 的 SIGSEGV 风险已登记（develop/LOG.md
Task 24 条目）：首次 TTK 上板执行时冒烟验证，若崩回退 numpy 同数学实现（预案，落
LOG 登记即可，不预先实现）。本 golden 独立于被测 kernel，不 import operators/ 下
任何产物。

16 输入（x, cs_prev, h_prev, w, wci, wcf, wco, b, i, cs, f, o, ci, co, cs_grad, h_grad）
→ 5 输出（cs_prev_grad, dicfo, wci_grad, wcf_grad, wco_grad，proto.md 输出序）；
唯一属性 use_peephole（TF OpDef 无默认值，本封装默认 false）；门序 ICFO 由 TF 标准
实现保证。use_peephole=false 时三个窥孔梯度输出精确全 0（TF 实测行为）。

精度标准：dtype 域全部声明 cross_check（三方对比）L2（用户裁定升级，随窥孔精度
修复 A1+B；原 L1 废止）——NPU 输出 / TF golden / TF 三方隔离结果按 2.1 三方比值
口径判级。
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf

# ── TestSpec 注册 ──────────────────────────────────────────────────────────
# 双键：kernel 模式 op_name（snake_case）+ GEIR/OpType（PascalCase，OP_ADD 注册名；
# tests/st/arch35 下 GEIR CSV op_name 亦用此名）。GEIR-only：不注册 aclnn 键。
__spec__ = {
    "lstm_block_cell_grad": "LstmBlockCellGradKernelSpec",
    "LSTMBlockCellGrad": "LstmBlockCellGradKernelSpec",
}


def _to_tf(t):
    """dtype 直通调 TF（对标 TF 原生行为，不做额外升精度）。

    入参统一经 tf.convert_to_tensor 收敛为 TF 张量（numpy/torch 均可透传），
    dtype 判定与 cast 全部使用 TF 接口（禁用 numpy 接口，含数据搬运）。

    fp16 / fp32 原样直调——fp16 走 TF half kernel 原生路径，golden 参考 =
    tf.raw_ops.LSTMBlockCellGrad 在该 dtype 下的原生输出（逐算子 fp16 舍入，
    非「fp32 域精确梯度」；禁止提升 FP32 再回转）。

    fp64 仅在 cross_check Promote 场景出现（fp32 被框架抬档一档）：TF OpDef 仅允许
    HALF/FLOAT、无 fp64 kernel（框架硬约束），降回 fp32——fp32→fp64→fp32 恒等往返，
    数值不变。

    其他 dtype 一律显式 TypeError（不做降级/位桥）。
    """
    a = tf.convert_to_tensor(t)
    if a.dtype in (tf.float32, tf.float16):
        return a                                   # 直通：TF half/float 原生 kernel
    if a.dtype == tf.float64:
        return tf.cast(a, tf.float32)              # Promote 抬档逆变换：数值恒等
    raise TypeError(f"unsupported golden dtype: {a.dtype}")


def _call_tf(x, cs_prev, h_prev, w, wci, wcf, wco, b,
             i, cs, f, o, ci, co, cs_grad, h_grad, use_peephole=False):
    """调用 TF LSTMBlockCellGrad（CPU），返回 5 个 numpy 数组。

    返回顺序（proto.md 输出序）：(cs_prev_grad [B,H], dicfo [B,4H],
    wci_grad [H], wcf_grad [H], wco_grad [H])。
    use_peephole=false 时三个窥孔梯度输出精确全 0（TF 实测行为）。
    输出经 EagerTensor.numpy()（TF 张量转出 API）回 numpy，满足 golden 返回契约。
    """
    results = tf.raw_ops.LSTMBlockCellGrad(
        x=_to_tf(x), cs_prev=_to_tf(cs_prev), h_prev=_to_tf(h_prev),
        w=_to_tf(w), wci=_to_tf(wci), wcf=_to_tf(wcf), wco=_to_tf(wco),
        b=_to_tf(b),
        i=_to_tf(i), cs=_to_tf(cs), f=_to_tf(f), o=_to_tf(o),
        ci=_to_tf(ci), co=_to_tf(co),
        cs_grad=_to_tf(cs_grad), h_grad=_to_tf(h_grad),
        use_peephole=use_peephole,
    )
    return [r.numpy() for r in results]


def _promote_back(args):
    """cross_check Promote 守卫：把框架抬档后的输入无损回转原生 dtype。

    框架 DTYPE_PROMOTE_MAP：fp16→fp32、fp32→fp64（kwargs['input_dtypes'] 已被同步
    污染，不可用作回转目标）。按到达 dtype 无损逆映射（本算子 dtype 域仅
    {fp16, fp32}，逆映射无歧义），回转 cast 全部走 TF 接口（tf.cast 与 numpy
    astype 位级一致，fp16→fp32→fp16 / fp32→fp64→fp32 恒等往返）：
      到达 fp32 ⇒ 原生 fp16（fp16→fp32 抬档精确可逆）
      到达 fp64 ⇒ 原生 fp32（fp32→fp64 抬档精确可逆）
    """
    def _back(a):
        t = tf.convert_to_tensor(a)
        if t.dtype == tf.float32:
            return tf.cast(t, tf.float16)
        if t.dtype == tf.float64:
            return tf.cast(t, tf.float32)
        return t

    return [_back(a) for a in args]


class LstmBlockCellGradKernelSpec:
    """Kernel / GEIR 流程：golden 收到 numpy.ndarray（不依赖被测 kernel 任何产物）。"""

    def golden(x, cs_prev, h_prev, w, wci, wcf, wco, b,
               i, cs, f, o, ci, co, cs_grad, h_grad, **kwargs):
        use_peephole = bool(kwargs.get("use_peephole", False))

        # ── Promote 口径守卫：cross_check 场景先回转原生 dtype，再按直通口径直调 ──
        if kwargs.get("golden_mode") == "Promote":
            (x, cs_prev, h_prev, w, wci, wcf, wco, b,
             i, cs, f, o, ci, co, cs_grad, h_grad) = _promote_back(
                (x, cs_prev, h_prev, w, wci, wcf, wco, b,
                 i, cs, f, o, ci, co, cs_grad, h_grad))

        return _call_tf(x, cs_prev, h_prev, w, wci, wcf, wco, b,
                        i, cs, f, o, ci, co, cs_grad, h_grad,
                        use_peephole=use_peephole)

    class ThirdPartyImpl:
        """三方标杆（tf provider）：TF 原生 dtype 直通，不升精度、零数据转换。

        XPU 服务端已将 numpy 输入经 _to_vendor_tensor 转为 tf.Tensor（bf16 等位流
        dtype 亦由服务端还原），并按名绑定 __init__（属性）/ __call__（输入）。
        __call__ 直接透传 raw_ops，不做任何 .to / .numpy() / cast——竞品性能计时
        （框架 profiler 测 __call__ 内 op 执行）无多余转换噪声。返回 5 个 tf.Tensor，
        dtype 与输入一致（fp16 入 → fp16 出），输出转换由框架统一完成。
        """

        def __init__(self, *, use_peephole=False, **kwargs):
            self.use_peephole = use_peephole

        def __call__(self, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                     i, cs, f, o, ci, co, cs_grad, h_grad, **kwargs):
            return list(tf.raw_ops.LSTMBlockCellGrad(
                x=x, cs_prev=cs_prev, h_prev=h_prev, w=w,
                wci=wci, wcf=wcf, wco=wco, b=b,
                i=i, cs=cs, f=f, o=o, ci=ci, co=co,
                cs_grad=cs_grad, h_grad=h_grad,
                use_peephole=self.use_peephole))

    third_party = {"tf": ThirdPartyImpl}

    # 三方对比（cross_check，TTK 2.1 商用标准）：NPU kernel vs TF golden vs TF 三方隔离。
    # dtype 域仅 fp32/fp16（bf16 为负向 dtype_not_supported 用例，不进 tolerance）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
    }
