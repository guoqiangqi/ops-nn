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

"""ConfusionSoftmaxGrad golden（TTK 标准：kernel / GEIR）。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name = confusion_softmax_grad          （golden 收 numpy.ndarray）

无 aclnn / e2e 条目（说明）：
- CANN 包内无 aclnnConfusionSoftmaxGrad 接口（libopapi 符号表 nm 实锤，仓内亦无 op_api）
- aten 无等价算子（该算子是 mul/sum/sub 三算子融合的中间结果，最终乘 softmax
  由调用方融合进后续 matmul），e2e 无可执行入口

真值实现：cast 后整体升档（默认 fp32，对齐算子内部 fp32 累加；--golden-mode
Promote 时框架把 fp32 入参升为 fp64，据此探测整体用 fp64），直接按公式计算。

计算公式（README 与 kernel arch35/confusion_softmax_grad_ar_full_load.h
NormComputePostWithMul 实锤，无最终乘 x）：
    y = grad - sum(grad * x, axis=-1)
其中 x 语义为 softmax 前向输出（取值 [0, 1]）。

third_party（cross_check 三方标杆，在远端 XPU 服务器执行）：
- kernel : ConfusionSoftmaxGradSpec.ThirdPartyImpl —— torch 小算子拼接（mul/sum/sub）
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "confusion_softmax_grad": "ConfusionSoftmaxGradSpec",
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


# ---------------------------------------------------------------------------
# kernel / GEIR spec（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
class ConfusionSoftmaxGradSpec:
    """ConfusionSoftmaxGrad 算子测试规范（kernel/GEIR 流程：numpy in → numpy out）。"""

    def golden(grad, x, **kwargs):
        """
        参数名与顺序跟随 confusion_softmax_grad_def.cpp 输入（不含输出），无属性。

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
        """
        # ---- 1. 异常校验：两输入 shape 必须一致 ----
        if tuple(grad.shape) != tuple(x.shape):
            raise ValueError(f"grad/x shape mismatch: {grad.shape} vs {x.shape}")

        # ---- 2. 前处理：numpy → torch，统一 cast 到计算精度 ----
        g_raw = _np_to_torch(grad)
        x_raw = _np_to_torch(x)
        compute = _compute_dtype(g_raw, x_raw)
        g = g_raw.to(compute)
        p = x_raw.to(compute)

        # ---- 3. 计算：y = grad - sum(grad * x, axis=-1) ----
        y = g - (g * p).sum(dim=-1, keepdim=True)

        # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy ----
        out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
        target = out_dtypes[0] if out_dtypes else str(grad.dtype)
        return _torch_to_numpy(y, target)

    class ThirdPartyImpl:
        """torch 三方标杆：小算子拼接 y = grad - sum(grad*x, axis=-1)（无直配 API）。"""

        def __init__(self, **kwargs):
            pass

        def __call__(self, grad, x, **kwargs):
            return [grad - (grad * x).sum(dim=-1, keepdim=True)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
