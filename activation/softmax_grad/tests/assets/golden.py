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

"""SoftmaxGrad golden（TTK 标准四模式：kernel / GEIR / aclnn / e2e）。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name  = softmax_grad                     （golden 收 numpy.ndarray）
- aclnn       : api_name = aclnnSoftmaxBackward             （golden 收 torch.Tensor）
- e2e         : api_name = torch.ops.aten._softmax_backward_data（golden 收 torch.Tensor）

真值通路统一为 CPU 上的 torch.ops.aten._softmax_backward_data。全部输入先统一
cast 到同一计算精度再计算（cast 后整体升档，不混合）：默认 fp32（对齐算子内部
fp32 累加）；--golden-mode Promote 时（框架把 fp32 入参升为 fp64，据此探测）
整体 fp64。输出再 cast 回目标 dtype。

注意输入顺序差异（各自跟随定义，golden 按位置绑定不受影响）：
- kernel op   : (softmax, grad_softmax) —— 前向输出在前（softmax_grad_def.cpp）
- aclnn / aten: (gradOutput, output)    —— 梯度在前（aclnn 头文件 / aten schema）

计算公式（与 README 一致，经典 softmax 反向，含最终乘 softmax）：
    grad_x = (grad_softmax - sum(grad_softmax * softmax, axis)) * softmax
（区别于 confusion_softmax_grad：后者无最终乘，为 mul/sum/sub 三算子融合）

third_party（cross_check 三方标杆，在远端 XPU 服务器执行）：
- kernel : SoftmaxGradSpec.ThirdPartyImpl —— axes(ListInt) → aten._softmax_backward_data
- aclnn  : AclnnSoftmaxBackwardSpec.ThirdPartyImpl —— dim(int) → aten._softmax_backward_data
- e2e    : AtenSoftmaxBackwardSpec.ThirdPartyImpl —— dim 透传，input_dtype 取输入 dtype
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "softmax_grad": "SoftmaxGradSpec",
    "aclnnSoftmaxBackward": "AclnnSoftmaxBackwardSpec",
    "torch.ops.aten._softmax_backward_data": "AtenSoftmaxBackwardSpec",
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


def _normalize_axes(axes, ndim):
    """axes/axis 属性归一化：负轴转正、去重排序；缺省按算子默认取 [-1]。"""
    if axes is None:
        axes = [-1]
    if isinstance(axes, int):
        axes = [axes]
    axes = [int(a) for a in axes]
    if not axes:
        axes = [-1]
    return sorted({a if a >= 0 else a + ndim for a in axes})


def _aten_softmax_backward(grad, softmax_out, axes, compute_dtype):
    """aten 真值：单轴直调；多轴先折叠到末轴再调。

    aten 要求 input_dtype 与入参 dtype 一致（否则报 scalar type 不匹配），
    故这里传 cast 后的计算精度。"""
    if len(axes) == 1:
        return torch.ops.aten._softmax_backward_data(
            grad, softmax_out, axes[0], compute_dtype
        )
    keep = [i for i in range(grad.dim()) if i not in axes]
    keep_shape = [grad.shape[i] for i in keep]
    axes_shape = [grad.shape[i] for i in axes]
    perm = keep + axes
    g_folded = grad.permute(perm).reshape(*keep_shape, -1)
    y_folded = softmax_out.permute(perm).reshape(*keep_shape, -1)
    out = torch.ops.aten._softmax_backward_data(g_folded, y_folded, -1, compute_dtype)
    return out.reshape(*keep_shape, *axes_shape).permute(
        [perm.index(i) for i in range(grad.dim())]
    )


# ---------------------------------------------------------------------------
# kernel / GEIR spec（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
class SoftmaxGradSpec:
    """SoftmaxGrad 算子测试规范（kernel/GEIR 流程：numpy in → numpy out）。"""

    def golden(softmax, grad_softmax, *, axes=None, axis=None, **kwargs):
        """
        参数名与顺序跟随 softmax_grad_def.cpp 输入（不含输出），
        axes 为可选属性（ListInt，默认 [-1]）。softmax 为前向输出（[0,1] 概率）。

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(axes if axes is not None else axis, softmax.ndim)

        # ---- 2. 前处理：numpy → torch，统一 cast 到计算精度 ----
        y_raw = _np_to_torch(softmax)
        g_raw = _np_to_torch(grad_softmax)
        compute = _compute_dtype(y_raw, g_raw)
        y_t = y_raw.to(compute)
        g_t = g_raw.to(compute)

        # ---- 3. 计算：aten 真值 ----
        gx = _aten_softmax_backward(g_t, y_t, dim, compute)

        # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy ----
        out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
        target = out_dtypes[0] if out_dtypes else str(softmax.dtype)
        return _torch_to_numpy(gx, target)

    class ThirdPartyImpl:
        """torch 三方标杆：axes(ListInt) → aten._softmax_backward_data（按算子语义）。"""

        def __init__(self, *, axes=None, **kwargs):
            self.dim = int(axes[0]) if axes else -1

        def __call__(self, softmax, grad_softmax, **kwargs):
            return [
                torch.ops.aten._softmax_backward_data(
                    grad_softmax, softmax, self.dim, grad_softmax.dtype
                )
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
class AclnnSoftmaxBackwardSpec:
    """aclnnSoftmaxBackward 测试规范（aclnn 流程：torch in → torch out）。"""

    def golden(gradOutput, output, dim, out=None, **kwargs):
        """
        参数名与顺序跟随 aclnn_softmax_backward.h 的
        aclnnSoftmaxBackwardGetWorkspaceSize（不含 workspaceSize 与 executor）。
        output 为 softmax 前向输出。
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(dim, gradOutput.dim())[0]

        # ---- 2. 前处理：统一 cast 到计算精度 ----
        compute = _compute_dtype(gradOutput, output)
        g = gradOutput.to(compute)
        y = output.to(compute)

        # ---- 3. 计算：aten 真值 ----
        gx = _aten_softmax_backward(g, y, [dim], compute)

        # ---- 4. 后处理：cast 到用例预分配的输出 dtype（CSV tensor_dtypes 决定）----
        target = out.dtype if out is not None else gradOutput.dtype
        return gx.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim(int) → aten._softmax_backward_data。"""

        def __init__(self, *, dim=-1, **kwargs):
            self.dim = int(dim)

        def __call__(self, gradOutput, output, **kwargs):
            return [
                torch.ops.aten._softmax_backward_data(
                    gradOutput, output, self.dim, gradOutput.dtype
                )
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
class AtenSoftmaxBackwardSpec:
    """torch.ops.aten._softmax_backward_data 测试规范（e2e 流程：torch in → torch out）。"""

    def golden(grad_output, output, dim, input_dtype=None, **kwargs):
        """
        参数名与顺序跟随 aten schema。输出 dtype 遵循 torch 语义：input_dtype。
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(dim, grad_output.dim())[0]

        # ---- 2. 前处理：统一 CPU（NPU 路径传入设备张量），cast 到计算精度 ----
        g_raw = grad_output.detach().cpu()
        y_raw = output.detach().cpu()
        compute = _compute_dtype(g_raw, y_raw)
        g = g_raw.to(compute)
        y = y_raw.to(compute)

        # ---- 3. 计算：aten 真值 ----
        gx = _aten_softmax_backward(g, y, [dim], compute)

        # ---- 4. 后处理：cast 回 torch 语义 dtype（input_dtype 指定前向输入 dtype）----
        target = input_dtype if input_dtype is not None else grad_output.dtype
        return gx.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim 透传，input_dtype 取输入 dtype（CSV 字符串值不适用）。"""

        def __init__(self, *, dim=-1, input_dtype=None, **kwargs):
            self.dim = int(dim)

        def __call__(self, grad_output, output, **kwargs):
            return [
                torch.ops.aten._softmax_backward_data(
                    grad_output, output, self.dim, grad_output.dtype
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
