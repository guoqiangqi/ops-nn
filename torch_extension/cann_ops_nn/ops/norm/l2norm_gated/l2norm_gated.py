# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class L2normGatedOpBuilder(OpBuilder):
    """
    L2normGated 算子构建器。

    基于 aclnnL2normGated API 实现带门控权重的 RMS/LayerNorm：
        gate = z * sigmoid(z)
        pre-gate(norm_before_gate=False, 默认): x <- x*gate 再归一化
        post-gate(norm_before_gate=True): 归一化+weight(+bias) 后再 y*gate
        RMSNorm : rstd = 1/sqrt(mean(x²)+eps); x_hat = x*rstd
        LayerNorm: 含均值减法
        y = x_hat * weight (+ bias)
    """

    def __init__(self):
        super().__init__("l2norm_gated")

    def sources(self) -> list:
        return ["csrc/norm/l2norm_gated.cpp"]

    def schema(self) -> str:
        return (
            "l2norm_gated("
            "Tensor x, "
            "Tensor weight, "
            "Tensor? bias=None, "
            "Tensor? z=None, "
            "float eps=1e-6, "
            "int group_size=-1, "
            "bool norm_before_gate=False, "
            "bool is_rms_norm=True"
            ") -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def l2norm_gated_meta(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            z: Optional[torch.Tensor] = None,
            eps: float = 1e-6,
            group_size: int = -1,
            norm_before_gate: bool = False,
            is_rms_norm: bool = True,
        ) -> torch.Tensor:
            torch._check(x.dim() >= 1 and x.dim() <= 8,
                         lambda: f"x must be 1-8 dimensional, but got {x.dim()}-d")
            torch._check(weight.dim() == 1,
                         lambda: f"weight must be 1-dimensional, but got {weight.dim()}-d")
            torch._check(weight.shape[0] == x.shape[-1],
                         lambda: f"weight size mismatch: {weight.shape[0]} vs {x.shape[-1]}")
            torch._check(x.dtype in (torch.float16, torch.bfloat16),
                         lambda: f"x dtype must be float16 or bfloat16, but got {x.dtype}")
            torch._check(weight.dtype == x.dtype,
                         lambda: f"weight dtype mismatch: {x.dtype} vs {weight.dtype}")
            # y 与 x 同 shape / 同 dtype
            return torch.empty(x.shape, dtype=x.dtype, device="meta")


l2norm_gated_builder = L2normGatedOpBuilder()
l2norm_gated_builder._ensure_initialized()


@impl(get_as_library(), l2norm_gated_builder.name, "PrivateUse1")
def l2norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    group_size: int = -1,
    norm_before_gate: bool = False,
    is_rms_norm: bool = True,
) -> torch.Tensor:
    """NPU 上的 L2normGated — 带门控权重的 RMS/LayerNorm。"""
    op_module = l2norm_gated_builder.load()
    return op_module.l2norm_gated(x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm)
