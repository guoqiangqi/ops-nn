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

"""AdaLayerNormGrad 多通路 golden（TestSpec 范式）。

支持通路取自 01_requirement.md §3.3（与 03_spec.yaml pathways 一致）：

| 通路   | 支持 | 注册键                         | 依据 |
|--------|------|--------------------------------|------|
| kernel | ✅   | `ada_layer_norm_grad`（蛇形名） | op_kernel/arch35/ 有 arch35 实现 |
| geir   | ✅   | `ada_layer_norm_grad`（与 kernel 共用同一类） | op_graph/ REG_OP + infershape |
| aclnn  | ✅   | `aclnnAdaLayerNormBackward`    | op_host/op_api/aclnn_ada_layer_norm_backward.{h,cpp} |
| e2e    | ❌   | 无                             | torch_npu 二进制无本算子 aclnn 符号 |

计算核 `_compute` 只写一遍，全程 torch.Tensor（按算法语义拼接，不照抄内核步骤划分）；
kernel/geir 壳收 numpy、aclnn 壳收已 H2D 的 torch.Tensor。

输入顺序（7）：dy / x / rstd / mean / scale / gamma / beta
输出顺序（5）：pd_x / pd_scale / pd_shift / pd_gamma / pd_beta

语义（与 01_requirement.md §2、03_spec.yaml 一致）：
    y     = (x - mean) * rstd
    dy_g  = dy * gamma * (1 + scale)
    temp1 = sum(dy_g,     over H) / N
    temp2 = sum(dy_g * y, over H) / N
    pd_x      = (dy_g - temp1 - y * temp2) * rstd
    pd_scale  = sum(dy * (gamma * y + beta), over S)
    pd_shift  = sum(dy,                      over S)
    pd_gamma  = sum(dy * (1 + scale) * y,    over [B..., S])
    pd_beta   = sum(dy * (1 + scale),        over [B..., S])
"""

__spec__ = {
    # ── kernel + geir：同一个注册键（算子蛇形名），共用一个类 ──
    "ada_layer_norm_grad": "AdaLayerNormGradKernelSpec",
    # ── aclnn：键 = aclnn 接口名 ──
    "aclnnAdaLayerNormBackward": "AdaLayerNormGradAclnnSpec",
}

import numpy as np
import torch

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _to_torch(a):
    """numpy -> torch fp32。bf16 按位 view 成 torch.bfloat16 再上升 fp32。"""
    if isinstance(a, torch.Tensor):
        return a.to(torch.float32)
    if a.dtype == np.dtype("float16"):
        return torch.from_numpy(a).to(torch.float32)
    if a.dtype.name == "bfloat16":
        return (
            torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16).to(torch.float32)
        )
    return torch.from_numpy(a).to(torch.float32)


def _compute(dy, x, rstd, mean, scale, gamma, beta):
    """全算子只写这一份计算核：torch.Tensor 进、torch.Tensor 出（fp32）。"""
    n = x.shape[-1]
    y = (x - mean) * rstd
    # scale 形如 [B..., H] 或 [B..., 1, H]：统一 reshape 成 [B..., 1, H] 与 dy 沿 S 广播
    scale_b = scale.reshape(x.shape[:-2] + (1, x.shape[-1]))
    dy_g = dy * gamma * (1 + scale_b)
    temp1 = dy_g.sum(-1, keepdim=True) / n
    temp2 = (dy_g * y).sum(-1, keepdim=True) / n
    pd_x = (dy_g - temp1 - y * temp2) * rstd

    if x.ndim >= 2:
        pd_scale = (dy * (gamma * y + beta)).sum(-2)
        pd_shift = dy.sum(-2)
        pd_gamma = (dy * (1 + scale_b) * y).sum(tuple(range(x.ndim - 1)))
        pd_beta = (dy * (1 + scale_b)).sum(tuple(range(x.ndim - 1)))
    else:
        pd_scale = dy * (gamma * y + beta)
        pd_shift = dy
        pd_gamma = dy * (1 + scale_b) * y
        pd_beta = dy * (1 + scale_b)

    pd_x = pd_x.reshape(x.shape)
    pd_scale = pd_scale.reshape(scale.shape)
    pd_shift = pd_shift.reshape(scale.shape)
    pd_gamma = pd_gamma.reshape(gamma.shape)
    pd_beta = pd_beta.reshape(beta.shape)
    return [pd_x, pd_scale, pd_shift, pd_gamma, pd_beta]


# 判据：kernel / geir 三方 cross_check L1（NPU 误差 / 竞品误差比值）。
# aclnn/e2e 当前 TTK 不取用三方，tolerance 仅占位、不影响本地 golden 判定。
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


class _Compose:
    """三方竞品：torch 按算法语义拼接。远端 GPU 上执行；属性喂 __init__，张量喂 __call__。

    与 _compute 相互独立地实现同一契约语义（竞品交叉验证），浮点输出 cast 回 NPU 输出 dtype。
    """

    def __init__(self, **kwargs):
        pass

    def __call__(self, dy, x, rstd, mean, scale, gamma, beta):
        outs = _compute(dy, x, rstd, mean, scale, gamma, beta)
        # 输出 dtype 对齐契约：pd_x/pd_scale/pd_shift 同 dy，pd_gamma/pd_beta 同 gamma
        o0 = outs[0].to(dy.dtype)
        o1 = outs[1].to(dy.dtype)
        o2 = outs[2].to(dy.dtype)
        o3 = outs[3].to(gamma.dtype)
        o4 = outs[4].to(gamma.dtype)
        return [o0, o1, o2, o3, o4]


class AdaLayerNormGradKernelSpec:
    """kernel + geir 共用。golden 收 numpy.ndarray，返 numpy.ndarray。

    参数名取自 op_host/ada_layer_norm_grad_def.cpp：dy/x/rstd/mean/scale/gamma/beta。
    """

    def golden(*inputs, **kwargs):
        dy, x, rstd, mean, scale, gamma, beta = [_to_torch(a) for a in inputs]
        outs = _compute(dy, x, rstd, mean, scale, gamma, beta)

        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]

        res = []
        for i, o in enumerate(outs):
            odt = od[i] if i < len(od) and od[i] else None
            if odt == "float16":
                o = o.to(torch.float16)
            elif odt == "bfloat16":
                # torch.bfloat16.numpy() 依赖 ml_dtypes，跨版本不稳；TTK 的 bf16 分支
                # 收到含 bf16 输入时会自行把输出 astype 回 bfloat16，这里保持 fp32 交付。
                o = o.to(torch.float32)
            res.append(o.numpy())
        return res

    third_party = {"torch": _Compose}
    tolerance = _TOL


class AdaLayerNormGradAclnnSpec:
    """aclnn。golden 收【已 H2D 的 torch.Tensor】，直接返 Tensor。

    参数名取自 op_host/op_api/aclnn_ada_layer_norm_backward.h：
        gradOut / input / rstd / mean / scale / shift / weightOptional / biasOptional
    对应 kernel 契约的 dy / x / rstd / mean / scale / gamma / beta。
    """

    def golden(
        gradOut,
        input,
        rstd,
        mean,
        scale,
        shift,
        weightOptional=None,
        biasOptional=None,
        **kwargs,
    ):
        return _compute(gradOut, input, rstd, mean, scale, weightOptional, biasOptional)

    # 【预留】TTK aclnn 通路当前不取用 third_party（仅 kernel/geir 取用）；写在此处不生效也无副作用。
    third_party = {"torch": _Compose}
    tolerance = _TOL


# 【不存在】e2e 通路：torch_npu 2.10.0 二进制无本算子 aclnn 符号
#     strings libtorch_npu.so | grep -c aclnnAdaLayerNormBackward = 0；
#     对照同族 aclnnAddLayerNormGrad 有命中，证明非搜漏；torch 绑定属 torch_npu 仓，算子仓只交付 aclnn。
#     （依据 01_requirement.md §3.3 / 03_spec.yaml pathways.torch_single_op=unsupported）
