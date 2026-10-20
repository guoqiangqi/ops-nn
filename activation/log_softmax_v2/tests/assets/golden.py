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

"""LogSoftmaxV2 golden（TTK 标准四模式：kernel / GEIR / aclnn / e2e）。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name  = log_softmax_v2                     （golden 收 numpy.ndarray）
- aclnn       : api_name = aclnnLogSoftmax                    （golden 收 torch.Tensor）
- e2e         : api_name = torch.ops.aten.log_softmax         （golden 收 torch.Tensor）

真值通路统一为 CPU 上的 torch.ops.aten.log_softmax。全部输入先统一 cast 到
同一计算精度再计算（cast 后整体升档，不混合）：默认 fp32（对齐算子内部 fp32
累加）；--golden-mode Promote 时（框架把 fp32 入参升为 fp64，据此探测）整体
fp64 算高精度真值。输出再 cast 回目标 dtype。

计算公式（与 README 一致，减最大值防溢出）：
    logsoftmax(x_i) = x_i - max(x) - log(sum_j exp(x_j - max(x)))

third_party（cross_check 三方标杆，在远端 XPU 服务器执行）：
- kernel : LogSoftmaxV2Spec.ThirdPartyImpl —— axes(ListInt) → torch.log_softmax
- aclnn  : AclnnLogSoftmaxSpec.ThirdPartyImpl —— dim(int) → torch.log_softmax
- e2e    : AtenLogSoftmaxSpec.ThirdPartyImpl —— dim/dtype 透传 aten.log_softmax
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "log_softmax_v2": "LogSoftmaxV2Spec",
    "aclnnLogSoftmax": "AclnnLogSoftmaxSpec",
    "torch.ops.aten.log_softmax": "AtenLogSoftmaxSpec",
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


def _aten_log_softmax(x, axes):
    """aten 真值：单轴直调；多轴先折叠到末轴再调（对 axes 集合整体归约）。"""
    if len(axes) == 1:
        return torch.ops.aten.log_softmax(x, axes[0])
    keep = [i for i in range(x.dim()) if i not in axes]
    keep_shape = [x.shape[i] for i in keep]
    axes_shape = [x.shape[i] for i in axes]
    perm = keep + axes
    folded = x.permute(perm).reshape(*keep_shape, -1)
    out = torch.ops.aten.log_softmax(folded, -1)
    return out.reshape(*keep_shape, *axes_shape).permute(
        [perm.index(i) for i in range(x.dim())]
    )


# ---------------------------------------------------------------------------
# kernel / GEIR spec（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
class LogSoftmaxV2Spec:
    """LogSoftmaxV2 算子测试规范（kernel/GEIR 流程：numpy in → numpy out）。"""

    def golden(logits, *, axes=None, axis=None, **kwargs):
        """
        参数名与顺序跟随 log_softmax_v2_def.cpp 输入（不含输出），
        axes 为可选属性（ListInt，默认 [-1]）。

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(axes if axes is not None else axis, logits.ndim)

        # ---- 2. 前处理：numpy → torch，统一 cast 到计算精度 ----
        x_raw = _np_to_torch(logits)
        compute = _compute_dtype(x_raw)
        x = x_raw.to(compute)

        # ---- 3. 计算：aten 真值 ----
        y = _aten_log_softmax(x, dim)

        # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy ----
        out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
        target = out_dtypes[0] if out_dtypes else str(logits.dtype)
        return _torch_to_numpy(y, target)

    class ThirdPartyImpl:
        """torch 三方标杆：axes(ListInt) → torch.log_softmax（按算子语义）。"""

        def __init__(self, *, axes=None, **kwargs):
            self.dim = int(axes[0]) if axes else -1

        def __call__(self, logits, **kwargs):
            return [torch.log_softmax(logits, dim=self.dim)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# aclnn spec（torch CPU 张量入/出参）
# ---------------------------------------------------------------------------
class AclnnLogSoftmaxSpec:
    """aclnnLogSoftmax 测试规范（aclnn 流程：torch in → torch out）。"""

    def golden(selfT, dim, out=None, **kwargs):
        """
        参数名与顺序跟随 aclnn_logsoftmax.h 的 aclnnLogSoftmaxGetWorkspaceSize
        （不含 workspaceSize 与 executor）。
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(dim, selfT.dim())[0]

        # ---- 2. 前处理：统一 cast 到计算精度 ----
        compute = _compute_dtype(selfT)
        x = selfT.to(compute)

        # ---- 3. 计算：aten 真值 ----
        y = _aten_log_softmax(x, [dim])

        # ---- 4. 后处理：cast 到用例预分配的输出 dtype（CSV tensor_dtypes 决定）----
        target = out.dtype if out is not None else selfT.dtype
        return y.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim(int) → torch.log_softmax。"""

        def __init__(self, *, dim=-1, **kwargs):
            self.dim = int(dim)

        def __call__(self, *args, **kwargs):
            # 入参名 self 与 Python 保留名冲突，按位置兜底（args[0] 即 self 张量）
            return [torch.log_softmax(args[0], dim=self.dim)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ---------------------------------------------------------------------------
# e2e spec（torch 张量入/出参）
# ---------------------------------------------------------------------------
class AtenLogSoftmaxSpec:
    """torch.ops.aten.log_softmax 测试规范（e2e 流程：torch in → torch out）。"""

    def golden(selfT, dim, dtype=None, **kwargs):
        """
        参数名与顺序跟随 aten schema（log_softmax.int）。输出 dtype 遵循 torch 语义：
        dtype 入参指定时用之，否则同输入。
        """
        # ---- 1. 属性归一化 ----
        dim = _normalize_axes(dim, selfT.dim())[0]

        # ---- 2. 前处理：统一 CPU（NPU 路径传入设备张量），cast 到计算精度 ----
        x_raw = selfT.detach().cpu()
        compute = _compute_dtype(x_raw)
        x = x_raw.to(compute)

        # ---- 3. 计算：aten 真值 ----
        y = _aten_log_softmax(x, [dim])

        # ---- 4. 后处理：cast 回 torch 语义 dtype ----
        target = dtype if dtype is not None else selfT.dtype
        return y.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim/dtype 透传 aten.log_softmax。"""

        def __init__(self, *, dim=-1, dtype=None, **kwargs):
            self.dim = int(dim)
            self.dtype = dtype

        def __call__(self, *args, **kwargs):
            # 入参名 self 与 Python 保留名冲突，按位置兜底（args[0] 即 self 张量）
            kwargs = {} if self.dtype is None else {"dtype": self.dtype}
            return [torch.ops.aten.log_softmax(args[0], self.dim, **kwargs)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
