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

"""GroupNormGrad golden（TTK 标准四模式：kernel / GEIR / aclnn / e2e）。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name  = group_norm_grad                （golden 收 numpy.ndarray）
- aclnn       : api_name = aclnnGroupNormBackward         （golden 收 torch.Tensor）
- e2e         : api_name = torch.ops.aten.native_group_norm_backward（golden 收 torch.Tensor）

真值通路统一为 CPU 上的 torch.ops.aten.native_group_norm_backward。全部输入先
统一 cast 到同一计算精度再计算（cast 后整体升档，不混合）：默认 fp32（对齐算子
内部 fp32 累加）；--golden-mode Promote 时（框架把 fp32 入参升为 fp64，据此探测）
整体 fp64。输出再 cast 回目标 dtype。

布局约定（三模式一致，aten 同构）：
    dy/x: (N, C, ...) 通道在 dim1；mean/rstd: (N, group)；gamma: (C,)
    HxW = x 元素数 / (N*C)，纯 2D (N, C) 时 HxW = 1

计算公式（与 README 一致，group 内按 (C/G 通道 × HxW) 元素求统计）：
    x_hat    = (x - mean) * rstd                 # mean/rstd 按 (n, g) 广播
    dy_gamma = dy * gamma
    pd_x     = (dy_gamma - (mean_GHxW(dy_gamma) + x_hat * mean_GHxW(dy_gamma * x_hat))) * rstd
    pd_gamma = sum_N(dg * x_hat)；pd_beta = sum_N(dy)
输出掩码：kernel 用 dx/dgamma/dbeta_is_require 属性，aclnn/e2e 用 outputMask；
mask 为 False 的输出 golden 返回 None（框架按 SUPPRESSED 跳过比对）。

third_party（cross_check 三方标杆，在远端 XPU 服务器执行）：
- kernel : GroupNormGradSpec.ThirdPartyImpl —— num_groups/*_is_require → aten 反向
- aclnn  : AclnnGroupNormBackwardSpec.ThirdPartyImpl —— N/C/HxW/group/outputMask → aten 反向
- e2e    : AtenGroupNormBackwardSpec.ThirdPartyImpl —— N/C/HxW/group/output_mask 透传
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "group_norm_grad": "GroupNormGradSpec",
    "aclnnGroupNormBackward": "AclnnGroupNormBackwardSpec",
    "torch.ops.aten.native_group_norm_backward": "AtenGroupNormBackwardSpec",
}


# ---------------------------------------------------------------------------
# 小工具（每个只做一件事）
# ---------------------------------------------------------------------------
def _np_to_torch(array):
    """kernel/GEIR 的 numpy 入参 → torch CPU 张量（bf16 经 uint16 位视图无损转换）。"""
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute_dtype(*tensors):
    """计算精度：任一入参为 fp64 即 Promote 模式（框架把 fp32 升到了 fp64），
    整体用 fp64 算高精度真值；否则整体 fp32（对齐算子内部 fp32 累加）。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _torch_to_numpy(tensor, dtype_name):
    """计算结果 → numpy 并 cast 到期望输出 dtype（bf16 依赖 ml_dtypes 注册的 dtype 名）。"""
    array = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(array.astype(dtype_name, copy=False))


def _check_mask(mask):
    """输出掩码校验并归一化为 3 个 bool（dx, dgamma, dbeta）。"""
    if mask is None:
        return [True, True, True]
    mask = [bool(v) for v in mask]
    if len(mask) != 3:
        raise ValueError(f"output mask length must be 3, got {len(mask)}")
    return mask


def _unify_for_aten(*tensors):
    """aten 要求全入参同 dtype；混合精度时统一升到最宽 dtype 计算
    （对齐算子内部 fp32 升算语义），输出由调用方 cast 回 dy 原始 dtype。"""
    dtypes = [t.dtype for t in tensors if t is not None]
    if not dtypes:
        return tensors
    widest = dtypes[0]
    for d in dtypes[1:]:
        widest = torch.promote_types(widest, d)
    return tuple(t.to(widest) if t is not None else None for t in tensors)


def _nchw(x_tensor):
    """(N, C, ...) → (N, C, HxW)，aten native_group_norm_backward 的入参布局。"""
    n, c = x_tensor.shape[0], x_tensor.shape[1]
    return x_tensor.reshape(n, c, -1)


def _aten_group_norm_backward(g, xv, m, r, w, n, c, hw, group, mask, orig_shape):
    """aten 真值：折叠布局计算 + dx 还原原始形状（mask=False 时 aten 返回 None）。"""
    dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
        g, xv, m, r, w, n, c, hw, group, mask
    )
    dx = dx.reshape(orig_shape) if dx is not None else None
    return dx, dgamma, dbeta


# ---------------------------------------------------------------------------
# kernel / GEIR spec（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
class GroupNormGradSpec:
    """GroupNormGrad 算子测试规范（kernel/GEIR 流程：numpy in → numpy out）。"""

    def golden(
        dy,
        mean,
        rstd,
        x,
        gamma,
        *,
        num_groups,
        data_format="NCHW",
        dx_is_require=True,
        dgamma_is_require=True,
        dbeta_is_require=True,
        **kwargs,
    ):
        """
        参数名与顺序跟随 group_norm_grad_def.cpp 输入（不含输出），num_groups 为必选属性。

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

        Returns:
            [dx, dgamma, dbeta]（numpy），is_require 为 False 的位置为 None。
        """
        # ---- 1. 异常校验 ----
        mask = _check_mask([dx_is_require, dgamma_is_require, dbeta_is_require])

        # ---- 2. 前处理：numpy → torch，统一 cast 到计算精度，折叠为 (N, C, HxW) ----
        dy_raw = _np_to_torch(dy)
        mean_raw = _np_to_torch(mean)
        rstd_raw = _np_to_torch(rstd)
        x_raw = _np_to_torch(x)
        gamma_raw = _np_to_torch(gamma)
        compute = _compute_dtype(dy_raw, mean_raw, rstd_raw, x_raw, gamma_raw)
        g = _nchw(dy_raw.to(compute))
        m = mean_raw.to(compute)
        r = rstd_raw.to(compute)
        xv = _nchw(x_raw.to(compute))
        w = gamma_raw.to(compute)
        n, c = xv.shape[0], xv.shape[1]
        hw = xv.shape[2]

        # ---- 3. 计算：aten 真值 ----
        dx, dgamma, dbeta = _aten_group_norm_backward(
            g, xv, m, r, w, n, c, hw, int(num_groups), mask, tuple(dy.shape)
        )

        # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy，mask=False 置 None ----
        out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
        outputs = []
        for i, result in enumerate((dx, dgamma, dbeta)):
            if not mask[i]:
                outputs.append(None)
            elif i < len(out_dtypes):
                outputs.append(_torch_to_numpy(result, out_dtypes[i]))
            else:
                outputs.append(_torch_to_numpy(result, "float32"))
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：num_groups/*_is_require → aten.native_group_norm_backward。"""

        def __init__(
            self,
            *,
            num_groups=None,
            dx_is_require=True,
            dgamma_is_require=True,
            dbeta_is_require=True,
            **kwargs,
        ):
            self.group = int(num_groups) if num_groups is not None else 1
            self.mask = [
                bool(dx_is_require),
                bool(dgamma_is_require),
                bool(dbeta_is_require),
            ]

        def __call__(self, dy, mean, rstd, x, gamma, **kwargs):
            orig_dtype = dy.dtype
            dy, mean, rstd, x, gamma = _unify_for_aten(
                dy, mean, rstd, x, gamma
            )  # 混合精度升最宽
            n, c = x.shape[0], x.shape[1]
            hw = max(x.numel() // (n * c), 1)
            dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
                dy.reshape(n, c, -1),
                x.reshape(n, c, -1),
                mean,
                rstd,
                gamma,
                n,
                c,
                hw,
                self.group,
                self.mask,
            )
            # 对齐 op 输出 dtype（三输出均为 dy dtype，infershape 实锤）
            dx = dx.to(orig_dtype).reshape(x.shape) if dx is not None else None
            dgamma = dgamma.to(orig_dtype) if dgamma is not None else None
            dbeta = dbeta.to(orig_dtype) if dbeta is not None else None
            return [dx, dgamma, dbeta]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# aclnn spec（torch CPU 张量入/出参）
# ---------------------------------------------------------------------------
class AclnnGroupNormBackwardSpec:
    """aclnnGroupNormBackward 测试规范（aclnn 流程：torch in → torch out）。"""

    def golden(
        gradOut,
        input,
        mean,
        rstd,
        gamma,
        N,
        C,
        HxW,
        group,
        outputMask,
        gradInput=None,
        gradGammaOut=None,
        gradBetaOut=None,
        **kwargs,
    ):
        """
        参数名与顺序跟随 aclnn_group_norm_backward.h 的
        aclnnGroupNormBackwardGetWorkspaceSize（不含 workspaceSize 与 executor）。

        Returns:
            [gradInput, gradGammaOut, gradBetaOut]（torch），mask 为 False 的位置为 None。
        """
        # ---- 1. 异常校验 ----
        mask = _check_mask(outputMask)

        # ---- 2. 前处理：统一 cast 到计算精度，折叠为 (N, C, HxW) ----
        compute = _compute_dtype(gradOut, input, mean, rstd, gamma)
        g = _nchw(gradOut.to(compute))
        xv = _nchw(input.to(compute))
        m = mean.to(compute)
        r = rstd.to(compute)
        w = gamma.to(compute)

        # ---- 3. 计算：aten 真值 ----
        dx, dgamma, dbeta = _aten_group_norm_backward(
            g,
            xv,
            m,
            r,
            w,
            int(N),
            int(C),
            int(HxW),
            int(group),
            mask,
            tuple(gradOut.shape),
        )

        # ---- 4. 后处理：cast 到用例预分配的输出 dtype（CSV tensor_dtypes 决定）----
        # mask=False 时 aten 返回 None，直接透传（框架比对按 SUPPRESSED 跳过）
        outputs = []
        for result, out in zip(
            (dx, dgamma, dbeta), (gradInput, gradGammaOut, gradBetaOut)
        ):
            if result is None:
                outputs.append(None)
            elif out is not None:
                outputs.append(result.to(out.dtype))
            else:
                outputs.append(result)
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：N/C/HxW/group/outputMask → aten.native_group_norm_backward。"""

        def __init__(self, *, N=1, C=1, HxW=1, group=1, outputMask=None, **kwargs):
            self.n, self.c, self.hw = int(N), int(C), int(HxW)
            self.group = int(group)
            self.mask = _check_mask(outputMask)

        def __call__(self, gradOut, input, mean, rstd, gamma, **kwargs):
            orig_dtype = gradOut.dtype
            gradOut, input, mean, rstd, gamma = _unify_for_aten(
                gradOut, input, mean, rstd, gamma
            )
            dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
                gradOut,
                input,
                mean,
                rstd,
                gamma,
                self.n,
                self.c,
                self.hw,
                self.group,
                self.mask,
            )
            return [
                o.to(orig_dtype) if o is not None else None for o in (dx, dgamma, dbeta)
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# e2e spec（torch 张量入/出参）
# ---------------------------------------------------------------------------
class AtenGroupNormBackwardSpec:
    """torch.ops.aten.native_group_norm_backward 测试规范（e2e 流程：torch in → torch out）。"""

    def golden(
        grad_out,
        input,
        mean,
        rstd,
        weight,
        N,
        C,
        HxW,
        group,
        output_mask=None,
        **kwargs,
    ):
        """
        参数名与顺序跟随 aten schema。输出 dtype 遵循 torch 语义：
        grad_input 同 grad_out，grad_weight/grad_bias 同 weight。

        Returns:
            [grad_input, grad_weight, grad_bias]（torch），mask 为 False 的位置为 None。
        """
        # ---- 1. 异常校验 ----
        mask = _check_mask(output_mask)

        # ---- 2. 前处理：统一 CPU（NPU 路径传入设备张量），cast 到计算精度 ----
        g_raw = grad_out.detach().cpu()
        x_raw = input.detach().cpu()
        m_raw = mean.detach().cpu()
        r_raw = rstd.detach().cpu()
        w_raw = weight.detach().cpu() if weight is not None else None
        compute = _compute_dtype(
            g_raw, x_raw, m_raw, r_raw, *([w_raw] if w_raw is not None else [])
        )
        g = _nchw(g_raw.to(compute))
        xv = _nchw(x_raw.to(compute))
        m = m_raw.to(compute)
        r = r_raw.to(compute)
        if w_raw is not None:
            w = w_raw.to(compute)
            weight_dtype = weight.dtype
        else:
            w = torch.ones([int(C)], dtype=compute)
            weight_dtype = grad_out.dtype

        # ---- 3. 计算：aten 真值 ----
        dx, dgamma, dbeta = _aten_group_norm_backward(
            g,
            xv,
            m,
            r,
            w,
            int(N),
            int(C),
            int(HxW),
            int(group),
            mask,
            tuple(grad_out.shape),
        )

        # ---- 4. 后处理：cast 回 torch 语义 dtype，mask=False 置 None ----
        target_dtypes = [grad_out.dtype, weight_dtype, grad_out.dtype]
        outputs = []
        for result, dtype in zip((dx, dgamma, dbeta), target_dtypes):
            outputs.append(result.to(dtype) if result is not None else None)
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：N/C/HxW/group/output_mask 透传 aten.native_group_norm_backward。"""

        def __init__(self, *, N=1, C=1, HxW=1, group=1, output_mask=None, **kwargs):
            self.n, self.c, self.hw = int(N), int(C), int(HxW)
            self.group = int(group)
            self.mask = _check_mask(output_mask)

        def __call__(self, *args, **kwargs):
            # 入参名 grad_out/input/mean/rstd/weight 按 schema 名匹配或位置兜底
            names = ["grad_out", "input", "mean", "rstd", "weight"]
            vals = [kwargs.get(nm) for nm in names]
            idx = 0
            for i, v in enumerate(vals):
                if v is None and idx < len(args):
                    vals[i] = args[idx]
                    idx += 1
            orig_dtype = vals[0].dtype
            unified = _unify_for_aten(*vals)
            dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
                unified[0],
                unified[1],
                unified[2],
                unified[3],
                unified[4],
                self.n,
                self.c,
                self.hw,
                self.group,
                self.mask,
            )
            return [
                o.to(orig_dtype) if o is not None else None for o in (dx, dgamma, dbeta)
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
