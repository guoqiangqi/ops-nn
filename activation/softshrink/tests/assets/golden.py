# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ==========================================================================================================

"""Softshrink TestSpec — golden + third_party + tolerance.

按 TestSpec 规范编写，覆盖 Kernel 和 ACLNN 通路。

通路注册：
  - Kernel: softshrink → SoftshrinkTestSpec
  - ACLNN:  aclnnSoftshrink → AclnnSoftshrinkTestSpec

精度升精度策略：
  - golden: FP16/BF16 输入在计算前统一升精度到 FP32（计算前全部完成，不在计算过程中升精度），
    结果按 RNE 舍入回原 dtype —— 与 kernel 的升精计算路径（softshrink.h）逐位对齐。
  - third_party: 不升精度，按原始 dtype 计算（性能对标用）。

竞品情况：PyTorch 原生算子 torch.nn.functional.softshrink，golden 与 third_party 均直接复用。

精度标准：输出与输入同 dtype；golden 升精+RNE 回转后为 bit-exact，binary_equal（rtol=0 / atol=0）。
"""

import torch

__spec__ = {
    "softshrink": "SoftshrinkTestSpec",
    "aclnnSoftshrink": "AclnnSoftshrinkTestSpec",
}

_UPCAST_DTYPES = (torch.float16, torch.bfloat16)


def _softshrink_torch(x: torch.Tensor, lambd: float) -> torch.Tensor:
    """Softshrink 核心计算：升精到 FP32 计算后按 RNE 舍回原 dtype（对齐 kernel 路径）。"""
    orig_dtype = x.dtype
    if orig_dtype in _UPCAST_DTYPES:
        x = x.to(torch.float32)
    result = torch.nn.functional.softshrink(x, lambd=float(lambd))
    if orig_dtype in _UPCAST_DTYPES:
        result = result.to(orig_dtype)
    return result


def _to_torch(x):
    """numpy ndarray → torch.Tensor（含 bf16 视图类型）。"""
    if isinstance(x, torch.Tensor):
        return x
    try:
        from ttk.utilities.dtypes import numpy_to_torch_tensor
        return numpy_to_torch_tensor(x)
    except Exception:
        return torch.from_numpy(x)


def _to_numpy(t: torch.Tensor):
    try:
        from ttk.utilities.dtypes import torch_to_numpy_tensor
        return torch_to_numpy_tensor(t.detach().cpu())
    except Exception:
        return t.detach().cpu().numpy()


class SoftshrinkTestSpec:
    """Kernel 通路 — golden 收 numpy.ndarray，third_party 收 torch.Tensor。"""

    def golden(x, *, lambd=0.5, **kwargs):
        x_t = _to_torch(x)
        return [_to_numpy(_softshrink_torch(x_t, float(lambd)))]

    class ThirdPartyImpl:
        """三方标杆 — 不升精度，按原始 dtype 计算。"""

        def __init__(self, *, lambd=0.5, **kwargs):
            self.lambd = float(lambd)

        def __call__(self, x, **kwargs):
            return [torch.nn.functional.softshrink(x, lambd=self.lambd)]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }


class AclnnSoftshrinkTestSpec:
    """ACLNN 通路 — golden / third_party 均收 torch.Tensor。"""

    def golden(selfT, lambd, out=None, **kwargs):
        result = _softshrink_torch(selfT, float(lambd))
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]

    class ThirdPartyImpl:
        """三方标杆 — 不升精度，按原始 dtype 计算。"""

        def __init__(self, lambd, out=None, **kwargs):
            self.lambd = float(lambd)

        def __call__(self, selfT, out=None, **kwargs):
            return [torch.nn.functional.softshrink(selfT, lambd=self.lambd)]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }
