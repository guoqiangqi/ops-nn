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
"""
TTK TestSpec for in_training_update_grad_gamma_beta (kernel / GEIR 通路, arch35/Ascend950).

三份资产各司其职：
    golden       —— 真值，torch sum(dim=0, keepdim=True)，fp64 计算（理由见下）
    third_party  —— 三方标杆，torch 同式在远端 GPU 上执行（fp32，竞品自然精度）
    tolerance    —— 浮点输出 cross_check（NPU/竞品 相对 golden 的误差比值）

为什么 golden 用 fp64：本算子是大 N 规约（N 可至数万），内核为 fp32 全链
（树形折叠 + 2 幂缩放，见 op_kernel/arch35 实现注释）；fp32 朴素累加的 golden
在大 N 规约上自带 ~eps*kappa 的累计误差，比树形折叠的内核更差，拿它当参照
会把更准的内核误判成不达标——故 golden 用 fp64 真值（torch 算子拼接）。
与同族算子 in_training_update_grad 的 fp64 golden 约定一致。

Canonical IO order (op_host/in_training_update_grad_gamma_beta_def.cpp):
    inputs : res_gamma, res_beta   (fp32, rank 4/5, NCHW/NHWC/NCDHW/NDHWC/ND)
    outputs: pd_gamma, pd_beta     (fp32)

    pd_gamma = sum_{n=0}^{N-1} res_gamma[n, ...]   # keepdims，dim0 -> 1
    pd_beta  = sum_{n=0}^{N-1} res_beta[n, ...]    # keepdims，dim0 -> 1
两路归约相互独立。空规约（N == 0）两个输出都为 0.0（空集求和）。
"""

import numpy as np
import torch

# Spec.tolerance 只认官方标准：stat_rel_err / binary_equal / cross_check / quant / mix_tolerance
# （close、requant 是 CLI 专用别名，写进 Spec 会 InvalidSpecError）。
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _compute(res_gamma, res_beta, **_):
    """torch.Tensor 进 / 出，返回 [pd_gamma, pd_beta]，顺序照 def.cpp。"""
    gamma_t = res_gamma.to(torch.float64)
    beta_t = res_beta.to(torch.float64)
    pd_gamma = gamma_t.sum(dim=0, keepdim=True)
    pd_beta = beta_t.sum(dim=0, keepdim=True)
    return [pd_gamma, pd_beta]


class _TugbSumCompose:
    """三方标杆：torch 同式在远端 GPU 执行，fp32（竞品自然精度，不抬 fp64）。

    本算子内核是 fp32 树形折叠，精度不低于 fp32 朴素累加——cross_check 比值
    不显著大于 1 属预期（比值小表示 NPU 误差更小，PASS）；若竞品抬 fp64 则
    分母趋零、比值爆表，会把更准的内核误判成缺陷（三方须同精度对等）。
    输出与 NPU 同 fp32，无需额外 cast。
    """

    def __init__(self, **_):
        pass

    def __call__(self, res_gamma, res_beta, **_):
        pd_gamma = res_gamma.sum(dim=0, keepdim=True)
        pd_beta = res_beta.sum(dim=0, keepdim=True)
        return [pd_gamma, pd_beta]


class InTrainingUpdateGradGammaBetaSpec:
    """kernel / GEIR 通路 spec：golden 收 numpy.ndarray、返 list[np.ndarray](fp64 真值)。"""

    def golden(res_gamma, res_beta, **kwargs):
        outs = _compute(
            torch.from_numpy(np.ascontiguousarray(res_gamma)),
            torch.from_numpy(np.ascontiguousarray(res_beta)),
            **kwargs,
        )
        return [o.numpy().astype(np.float64) for o in outs]

    third_party = {"torch": _TugbSumCompose}
    tolerance = _TOL


def in_training_update_grad_gamma_beta_golden(res_gamma, res_beta, **kwargs):
    """保留 __golden__ 约定入口（上库件，签名照 def.cpp），与 Spec 共用同一实现。"""
    return tuple(
        InTrainingUpdateGradGammaBetaSpec.golden(res_gamma, res_beta, **kwargs)
    )


__spec__ = {"in_training_update_grad_gamma_beta": "InTrainingUpdateGradGammaBetaSpec"}
__golden__ = {
    "kernel": {
        "in_training_update_grad_gamma_beta": "in_training_update_grad_gamma_beta_golden"
    }
}

# 【不存在】aclnn 通路：本算子 ACLNNTYPE=aclnn_exclude（op_host/CMakeLists.txt）、
#   README「本目录不提供 aclnn 单算子接口」、仓内无 op_api 资产，三处一致。
# 【不存在】torch E2E 通路：仓内无 framework/ 插件、无 torch_npu/op-plugin 映射；
#   torchair 检出中的命中（auto_generated_ge_raw_ops.py 的 GE raw op 构造、vendored
#   CANN 头 reduce_ops.h 的 REG_OP 声明）均属 GE IR 级材料，非 torch.ops 直达通路，
#   不构成 E2E 交付。
# 【不存在】tf / onnx / caffe 通路：仓内无对应 framework 插件与端到端样例。
# 上述三条通路的 golden 交付义务经用户批准的范围例外豁免，
# 批准记录见 tests/scope-exception.md（2026-09-17）。
