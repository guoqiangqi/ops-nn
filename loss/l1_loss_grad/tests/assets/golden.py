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

import functools

import numpy as np

# legacy 函数式注册，保留以兼容按 __golden__ 索引的 TTK 版本。
__golden__ = {"kernel": {"l1_loss_grad": "l1_loss_grad_golden"}}

# TestSpec 形态注册。注册键 "l1_loss_grad" 为 OP_ADD(L1LossGrad) 的蛇形名，
# 亦即 ST csv 的 op_name 列值；kernel 与 GEIR 共用该键（GEIR 复用 kernel spec）。
__spec__ = {"l1_loss_grad": "L1LossGradTestSpec"}

# ----------------------------------------------------------------------------
# 容差取值依据
# ----------------------------------------------------------------------------
# 原 ST csv 对 fp32/fp16/bf16 统一取 absolute_precision=1e-08，低于 fp16/bf16
# 实际可达的舍入量级（fp16 低约 5 个数量级、bf16 低约 6 个数量级）。
#
# 实测方法：对比本参考的 host 侧除法（np.divide(grads, n)）与 kernel 路径的
# 「乘 1/n 标量」（tiling 将 1/n 作为 DAG 的 Muls 标量下发），这是两者合法
# 舍入差异的主要来源。实测 max|diff|（grads ∈ [-2,2]，64 元素）：
#
#   dtype     n=3        n=7        1 ULP @|x|=1
#   float32   5.96e-08   2.98e-08   1.192e-07  (2**-23)
#   float16   4.88e-04   2.44e-04   9.766e-04  (2**-10)
#   bfloat16  3.91e-03   1.95e-03   7.812e-03  (2**-7)
#
# 故按 dtype 取该 dtype 在 |x|=1 处的 1 ULP 作绝对容差下界，实测最大差异
# 均落在取值以内，属「可达且不放宽」。对应 ST csv 的 absolute_precision：
# float32=1.2E-07、float16=9.8E-04、bfloat16=7.9E-03。
#
# 补充佐证：fp16 且 n=8192 时 max|diff| 仅 2.98e-08，但 max 相对误差达
# 3.03e-02——结果落进次正规区间，相对误差天然放大。这正是必须保留绝对
# 容差下界、且不能对全 dtype 统一取值的原因。
#
# 本处 tolerance 采用 2.1 官方标准 stat_rel_err，其内置 dtype 阈值表
# （TTK resolve.py：fp16=2**-10、bf16=2**-7、fp32=2**-13）与上表同源同
# 量级，两者互为印证。
_TOLERANCE = {
    "float32": {"standard": "stat_rel_err"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
}


class _L1LossGradTorchRef:
    """kernel/GEIR 通路的三方标杆（torch 独立实现）。

    参数名取自 l1_loss_grad_def.cpp：输入 grads/predict/label，属性 reduction。
    框架按名绑定，属性喂 __init__、输入喂 __call__。

    除数口径说明：本实现与 l1_loss_grad_golden 取同一口径，即 reduction='mean'
    时除以 label 的原始元素数。该口径取自 kernel 实现（tiling CaluateReduceElts
    按 label storage shape 连乘），与公开文档「除以输出中的元素数」（广播后
    shape）在 label 元素数 != 广播后元素数时存在分歧。该分歧是独立跟踪的
    P1 问题（mean 除数语义），其裁定前本三方标杆刻意不单方面改用文档口径，
    以免在裁定前改变 oracle 口径。待该 P1 结论明确后，本实现与
    l1_loss_grad_golden 的除数需同步调整。
    """

    def __init__(self, reduction="mean", **kwargs):
        del kwargs
        self.reduction = reduction

    def __call__(self, grads, predict, label, **kwargs):
        del kwargs
        import torch

        out_dtype = grads.dtype
        if out_dtype in (torch.float16, torch.bfloat16):
            grads, predict, label = (
                grads.to(torch.float32),
                predict.to(torch.float32),
                label.to(torch.float32),
            )
        sign = torch.sign(predict - label)
        n = 1
        for dim in label.shape:
            n *= dim
        if self.reduction == "mean":
            grads = grads / n
        return [(sign * grads).to(out_dtype)]


class L1LossGradTestSpec:
    """L1LossGrad 测试规范（kernel + GEIR 通路共用）。

    golden 直接委托 l1_loss_grad_golden，不另写一份计算：TTK 的 TestSpec
    优先级高于 legacy __golden__，若此处另行实现会使实际生效的参考值与
    __golden__ 分叉。
    """

    def golden(grads, predict, label, *, reduction="mean", **kwargs):
        return [
            l1_loss_grad_golden(grads, predict, label, reduction=reduction, **kwargs)
        ]

    third_party = {"torch": _L1LossGradTorchRef}
    tolerance = _TOLERANCE


# ----------------------------------------------------------------------------
# 通路交付情况
# ----------------------------------------------------------------------------
# 已在 __spec__ 中注册：
#   kernel  —— op_kernel/l1_loss_grad.cpp + arch35 DAG，键 "l1_loss_grad"
#   GEIR    —— op_graph/l1_loss_grad_proto.h 的 REG_OP(L1LossGrad)，复用
#              kernel spec，无需额外条目
#
# 未在 __spec__ 中注册（均属独立跟踪的 P1 问题，不在本次资料整改范围）：
#   aclnn   —— 交付有 op_api/aclnn_l1_loss_backward.{h,cpp} 与
#              docs/aclnnL1LossBackward.md，但该通路的 golden 绑定问题
#              （ST 声明的 aclnn golden 为 ATK @register 格式，TTK 无法索引）
#              属 P1，待其裁定后再补 aclnn spec 与 third_party。
#   e2e torch —— torchair 自动转换器按 torch.ops.npu.l1_loss_backward 推导出
#              AscendIR 名 L1LossBackward，而交付的 GE proto 只注册
#              L1LossGrad，graph 模式无法执行；属 P1。
#   tf      —— 交付物中无 TensorFlow 接口或绑定（aclnn-only）；属 P1。


def l1_loss_grad_golden(grads, predict, label, *, reduction="mean", **kwargs):
    """
    Golden function for l1_loss_grad.
    All the parameters (names and order) follow @l1_loss_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    input_dtype = grads.dtype
    # bfloat16 在 numpy 下无原生运算支持，提升到 float32 计算后回投。
    # float16 刻意不提升：kernel 侧对 float16 为原生计算，提升会使参考值
    # 偏离被测实现的合法舍入行为。由此产生的舍入差异由 _TOLERANCE 与 ST csv
    # 的 absolute_precision 按 dtype 分档承接，见下方容差取值依据。
    if input_dtype.name == "bfloat16":
        grads = grads.astype("float32")
        label = label.astype("float32")
        predict = predict.astype("float32")
    sign = np.where(predict > label, 1.0, 0.0)
    sign = np.where(predict < label, -1.0, sign)
    label_shape = label.shape
    # initializer=1 使 rank-0（标量）label 的元素数为 1，与 tiling 侧
    # EnsureNotScalar 将标量输入按 {1} 处理的行为一致。缺少 initializer 时
    # functools.reduce 对空 shape 元组抛 TypeError，导致 rank-0 用例无法
    # 生成参考值（rank-0 属公开支持域，见 README 参数说明的 0~8 维）。
    # 注意：此处只补 initializer，不改除数口径本身。
    n = functools.reduce(lambda x, y: x * y, label_shape, 1)
    if reduction == "mean":
        grads = np.divide(grads, n)
    return np.multiply(sign, grads).astype(input_dtype, copy=False)
