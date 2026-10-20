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

"""GroupNormV2 golden（TTK 标准四模式：kernel / GEIR / aclnn / e2e）。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name  = group_norm_v2                   （golden 收 numpy.ndarray）
- aclnn       : api_name = aclnnGroupNorm                  （golden 收 torch.Tensor）
- e2e         : api_name = torch.ops.aten.native_group_norm（golden 收 torch.Tensor）

真值通路统一为 CPU 上的 torch.ops.aten.native_group_norm。全部输入先统一 cast
到同一计算精度再计算（cast 后整体升档，不混合）：默认 fp32（对齐算子内部 fp32
累加）；--golden-mode Promote 时（框架把 fp32 入参升为 fp64，据此探测）整体
fp64。输出再 cast 回目标 dtype。

布局约定（三模式一致，aten 同构）：
    x: (N, C, ...) 通道在 dim1（950 tiling 实锤 channel=dim[1]，与 data_format
    属性取值无关）；gamma/beta: (C,)，缺省视为全 1 / 全 0
计算公式（与 README 一致，group 内按 (C/G 通道 × HxW) 元素求统计，无偏方差）：
    y    = (x - mean) * rstd * gamma + beta
    rstd = 1 / sqrt(Var[x] + eps)
mean/rstd 输出形状差异（重点）：
    kernel op : (N*group,) 一维扁平（group_norm_v2_infershape 实锤）
    aclnn/e2e : (N, group)（aclnnGroupNorm 文档与 aten 语义）
支持混合精度（tiling CheckMixType 实锤）：x fp16/bf16 + gamma/beta fp32。

third_party（cross_check 三方标杆，在远端 XPU 服务器执行）：
- kernel : GroupNormV2Spec.ThirdPartyImpl —— num_groups/eps → aten.native_group_norm
- aclnn  : AclnnGroupNormSpec.ThirdPartyImpl —— N/C/HxW/group/eps → aten.native_group_norm
- e2e    : AtenGroupNormSpec.ThirdPartyImpl —— N/C/HxW/group/eps 透传
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "group_norm_v2": "GroupNormV2Spec",
    "aclnnGroupNorm": "AclnnGroupNormSpec",
    "torch.ops.aten.native_group_norm": "AtenGroupNormSpec",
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


def _nchw(x_tensor):
    """(N, C, ...) → (N, C, HxW)，aten native_group_norm 的入参布局。"""
    n, c = x_tensor.shape[0], x_tensor.shape[1]
    return x_tensor.reshape(n, c, -1)


def _unify_for_aten(*tensors):
    """aten 要求全入参同 dtype；混合精度时统一升到最宽 dtype 计算
    （对齐算子内部 fp32 升算语义，如 x fp16 + gamma/beta fp32 → 整体 fp32），
    输出由调用方 cast 回 x 原始 dtype。None 项跳过。"""
    dtypes = [t.dtype for t in tensors if t is not None]
    if not dtypes:
        return tensors
    widest = dtypes[0]
    for d in dtypes[1:]:
        widest = torch.promote_types(widest, d)
    return tuple(t.to(widest) if t is not None else None for t in tensors)


def _aten_group_norm(xv, w, b, n, c, hw, group, eps):
    """aten 真值：weight/bias 为 None 时按算子语义视为全 1 / 全 0。"""
    if w is None:
        w = torch.ones([c], dtype=xv.dtype)
    if b is None:
        b = torch.zeros([c], dtype=xv.dtype)
    return torch.ops.aten.native_group_norm(xv, w, b, n, c, hw, group, eps)


# ---------------------------------------------------------------------------
# kernel / GEIR spec（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
class GroupNormV2Spec:
    """GroupNormV2 算子测试规范（kernel/GEIR 流程：numpy in → numpy out）。"""

    def golden(
        x,
        gamma=None,
        beta=None,
        *,
        num_groups,
        data_format="NHWC",
        eps=1e-5,
        is_training=True,
        **kwargs,
    ):
        """
        参数名与顺序跟随 group_norm_v2_def.cpp 输入（不含输出），gamma/beta 为可选输入，
        num_groups 为必选属性。data_format 仅透传（950 tiling 恒按 dim1=通道解析）。

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

        Returns:
            [y, mean, rstd]（numpy）；mean/rstd 为 (N*num_groups,) 一维（infershape 实锤）。
        """
        # ---- 1. 异常校验：num_groups 必须整除通道数 ----
        n, c = x.shape[0], x.shape[1]
        if int(num_groups) <= 0 or c % int(num_groups) != 0:
            raise ValueError(
                f"channel {c} must be divisible by num_groups {num_groups}"
            )

        # ---- 2. 前处理：numpy → torch，统一 cast 到计算精度，折叠为 (N, C, HxW) ----
        x_raw = _np_to_torch(x)
        gamma_raw = _np_to_torch(gamma) if gamma is not None else None
        beta_raw = _np_to_torch(beta) if beta is not None else None
        raw = [x_raw] + [t for t in (gamma_raw, beta_raw) if t is not None]
        compute = _compute_dtype(*raw)
        xv = _nchw(x_raw.to(compute))
        hw = xv.shape[2]
        w = gamma_raw.to(compute) if gamma_raw is not None else None
        b = beta_raw.to(compute) if beta_raw is not None else None

        # ---- 3. 计算：aten 真值 ----
        y, mean, rstd = _aten_group_norm(
            xv, w, b, n, c, hw, int(num_groups), float(eps)
        )
        y = y.reshape(tuple(x.shape))  # 还原为原始输入形状

        # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy；mean/rstd 折叠为 (N*group,) ----
        out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
        defaults = [str(x.dtype), "float32", "float32"]
        outputs = []
        for i, result in enumerate((y, mean, rstd)):
            target = out_dtypes[i] if i < len(out_dtypes) else defaults[i]
            outputs.append(_torch_to_numpy(result, target))
        outputs[1] = outputs[1].reshape(-1)
        outputs[2] = outputs[2].reshape(-1)
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：num_groups/eps → aten.native_group_norm（按算子语义）。"""

        def __init__(self, *, num_groups=None, eps=1e-5, **kwargs):
            self.group = int(num_groups) if num_groups is not None else 1
            self.eps = float(eps)

        def __call__(self, x, gamma=None, beta=None, **kwargs):
            orig_dtype = x.dtype
            x, gamma, beta = _unify_for_aten(x, gamma, beta)  # 混合精度时升最宽 dtype
            n, c = x.shape[0], x.shape[1]
            hw = max(x.numel() // (n * c), 1)
            y, mean, rstd = torch.ops.aten.native_group_norm(
                x, gamma, beta, n, c, hw, self.group, self.eps
            )
            # 对齐 kernel op 输出形状与 dtype（三输出均为 x dtype，infershape 实锤）
            return [
                y.to(orig_dtype),
                mean.to(orig_dtype).reshape(-1),
                rstd.to(orig_dtype).reshape(-1),
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# aclnn spec（torch CPU 张量入/出参）
# ---------------------------------------------------------------------------
class AclnnGroupNormSpec:
    """aclnnGroupNorm 测试规范（aclnn 流程：torch in → torch out）。"""

    def golden(
        selfT,
        gamma,
        beta,
        N,
        C,
        HxW,
        group,
        eps,
        out=None,
        meanOut=None,
        rstdOut=None,
        **kwargs,
    ):
        """
        参数名与顺序跟随 aclnn_group_norm.h 的 aclnnGroupNormGetWorkspaceSize
        （不含 workspaceSize 与 executor）。gamma/beta 为可选（None 时视为全 1 / 全 0）。

        Returns:
            [out, meanOut, rstdOut]（torch）；mean/rstd 形状 (N, group)。
        """
        # ---- 1. 前处理：统一 cast 到计算精度 ----
        raw = [selfT] + [t for t in (gamma, beta) if t is not None]
        compute = _compute_dtype(*raw)
        xv = _nchw(selfT.to(compute))
        w = gamma.to(compute) if gamma is not None else None
        b = beta.to(compute) if beta is not None else None

        # ---- 2. 计算：aten 真值 ----
        y, mean, rstd = _aten_group_norm(
            xv, w, b, int(N), int(C), int(HxW), int(group), float(eps)
        )
        y = y.reshape(tuple(selfT.shape))  # 还原为原始输入形状

        # ---- 3. 后处理：cast 到用例预分配的输出 dtype（CSV tensor_dtypes 决定）----
        outputs = []
        for result, o in zip((y, mean, rstd), (out, meanOut, rstdOut)):
            if o is not None:
                outputs.append(result.to(o.dtype))
            else:
                outputs.append(result)
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：N/C/HxW/group/eps → aten.native_group_norm。"""

        def __init__(self, *, N=1, C=1, HxW=1, group=1, eps=1e-5, **kwargs):
            self.n, self.c, self.hw = int(N), int(C), int(HxW)
            self.group, self.eps = int(group), float(eps)

        def __call__(self, selfT, gamma=None, beta=None, **kwargs):
            orig_dtype = selfT.dtype
            selfT, gamma, beta = _unify_for_aten(
                selfT, gamma, beta
            )  # 混合精度时升最宽 dtype
            y, mean, rstd = torch.ops.aten.native_group_norm(
                selfT, gamma, beta, self.n, self.c, self.hw, self.group, self.eps
            )
            # aclnn 层 mean/rstd 为 (N, group)，三输出均为 self dtype
            return [y.to(orig_dtype), mean.to(orig_dtype), rstd.to(orig_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# e2e spec（torch 张量入/出参）
# ---------------------------------------------------------------------------
class AtenGroupNormSpec:
    """torch.ops.aten.native_group_norm 测试规范（e2e 流程：torch in → torch out）。"""

    def golden(input, weight, bias, N, C, HxW, group, eps, **kwargs):
        """
        参数名与顺序跟随 aten schema。输出 dtype 遵循 torch 语义：三输出同输入。

        Returns:
            [y, mean, rstd]（torch）；mean/rstd 形状 (N, group)。
        """
        # ---- 1. 前处理：统一 CPU（NPU 路径传入设备张量），cast 到计算精度 ----
        x_raw = input.detach().cpu()
        w_raw = weight.detach().cpu() if weight is not None else None
        b_raw = bias.detach().cpu() if bias is not None else None
        raw = [x_raw] + [t for t in (w_raw, b_raw) if t is not None]
        compute = _compute_dtype(*raw)
        xv = _nchw(x_raw.to(compute))

        # ---- 2. 计算：aten 真值（cast 统一后 weight/bias 缺省补全）----
        w = w_raw.to(compute) if w_raw is not None else None
        b = b_raw.to(compute) if b_raw is not None else None
        y, mean, rstd = _aten_group_norm(
            xv, w, b, int(N), int(C), int(HxW), int(group), float(eps)
        )
        y = y.reshape(tuple(input.shape))  # 还原为原始输入形状

        # ---- 3. 后处理：cast 回 torch 语义 dtype（三输出同输入 dtype）----
        return [y.to(input.dtype), mean.to(input.dtype), rstd.to(input.dtype)]

    class ThirdPartyImpl:
        """torch 三方标杆：N/C/HxW/group/eps 透传 aten.native_group_norm。"""

        def __init__(self, *, N=1, C=1, HxW=1, group=1, eps=1e-5, **kwargs):
            self.n, self.c, self.hw = int(N), int(C), int(HxW)
            self.group, self.eps = int(group), float(eps)

        def __call__(self, *args, **kwargs):
            # 入参名 input 与内建同名，按位置兜底（args[0]=input, args[1]=weight, args[2]=bias）
            x = args[0]
            w = args[1] if len(args) > 1 else kwargs.get("weight")
            b = args[2] if len(args) > 2 else kwargs.get("bias")
            orig_dtype = x.dtype
            x, w, b = _unify_for_aten(x, w, b)  # 混合精度时升最宽 dtype
            y, mean, rstd = torch.ops.aten.native_group_norm(
                x, w, b, self.n, self.c, self.hw, self.group, self.eps
            )
            return [y.to(orig_dtype), mean.to(orig_dtype), rstd.to(orig_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
