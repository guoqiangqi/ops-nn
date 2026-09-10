# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class ClaGateBackwardOpBuilder(OpBuilder):
    """ClaGateBackward 五输入反向 Torch Extension 构建器。

    接口：
        d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits =
            cla_gate_backward(
                grad_merged, global_out, local_out,
                global_gate_logits, local_gate_logits,
                layout="TND",
            )
    高进高出：5 路输入同 dtype（BF16/FP16），4 路输出 dtype 与对应输入一致，不做量化。
    """

    def __init__(self):
        super().__init__("cla_gate_backward")

    def sources(self):
        return [self.resolve_source("cla_gate_backward.cpp")]

    def schema(self):
        return (
            "cla_gate_backward("
            "Tensor grad_merged, "
            "Tensor global_out, "
            "Tensor local_out, "
            "Tensor global_gate_logits, "
            "Tensor local_gate_logits, "
            "*, "
            "str layout='TND'"
            ") -> (Tensor, Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def cla_gate_backward_meta(
            grad_merged: torch.Tensor,
            global_out: torch.Tensor,
            local_out: torch.Tensor,
            global_gate_logits: torch.Tensor,
            local_gate_logits: torch.Tensor,
            *,
            layout: str = "TND",
        ):
            # grad_merged 允许 [T, N, D] 或等价 view [T, N*D]
            torch._check(grad_merged.dim() >= 2, lambda: f"grad_merged must be >=2D, but got {grad_merged.dim()}D")
            torch._check(global_out.dim() == 3, lambda: f"global_out must be 3D [T,N,D], but got {global_out.dim()}D")
            torch._check(local_out.dim() == 3, lambda: f"local_out must be 3D [T,N,D], but got {local_out.dim()}D")
            # 三路 TND 输入 shape 必须一致
            torch._check(
                local_out.shape == global_out.shape,
                lambda: f"local_out shape {tuple(local_out.shape)} must match global_out {tuple(global_out.shape)}",
            )
            # grad_merged 的前 N-1 维需与 global_out 的前两维一致（允许最后一维为 N*D 平铺）
            for i in range(global_out.dim() - 1):
                if i < grad_merged.dim() - 1:
                    torch._check(
                        grad_merged.shape[i] == global_out.shape[i],
                        lambda: f"grad_merged shape mismatch at dim {i}",
                    )

            # gate logits：[T, N] 或 [T, N, 1]
            gate_dim = global_gate_logits.dim()
            torch._check(
                gate_dim in (2, 3),
                lambda: f"global_gate_logits must be 2D [T,N] or 3D [T,N,1], but got {gate_dim}D",
            )
            torch._check(
                local_gate_logits.dim() == gate_dim,
                lambda: "local_gate_logits rank must match global_gate_logits",
            )
            torch._check(
                local_gate_logits.shape == global_gate_logits.shape,
                lambda: "local_gate_logits shape must match global_gate_logits",
            )
            t, n = global_out.shape[0], global_out.shape[1]
            torch._check(
                global_gate_logits.shape[0] == t and global_gate_logits.shape[1] == n,
                lambda: "gate logits shape must match [T,N]",
            )
            if gate_dim == 3:
                torch._check(
                    global_gate_logits.shape[2] == 1,
                    lambda: "3D gate logits must be [T,N,1]",
                )

            # dtype 校验：5 路同 dtype（BF16/FP16）
            input_dtype = global_out.scalar_type()
            torch._check(
                input_dtype in (torch.float16, torch.bfloat16),
                lambda: f"global_out dtype must be float16 or bfloat16, but got {input_dtype}",
            )
            for name, tensor in [
                ("grad_merged", grad_merged),
                ("local_out", local_out),
                ("global_gate_logits", global_gate_logits),
                ("local_gate_logits", local_gate_logits),
            ]:
                torch._check(
                    tensor.scalar_type() == input_dtype,
                    lambda: f"{name} dtype must match global_out dtype ({input_dtype})",
                )

            torch._check(layout == "TND", lambda: f"layout only supports 'TND', but got {layout}")

            # 高进高出：输出与对应输入同 shape/dtype
            d_global_out = torch.empty_like(global_out)
            d_local_out = torch.empty_like(local_out)
            d_global_gate_logits = torch.empty_like(global_gate_logits)
            d_local_gate_logits = torch.empty_like(local_gate_logits)
            return d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits


cla_gate_backward_builder = ClaGateBackwardOpBuilder()
cla_gate_backward_builder._ensure_initialized()


@impl(
    get_as_library(),
    cla_gate_backward_builder.name,
    "PrivateUse1",
)
def cla_gate_backward(
    grad_merged: torch.Tensor,
    global_out: torch.Tensor,
    local_out: torch.Tensor,
    global_gate_logits: torch.Tensor,
    local_gate_logits: torch.Tensor,
    *,
    layout: str = "TND",
):
    """NPU 上的 ClaGateBackward 反向融合算子（高进高出，不量化）。"""
    op_module = cla_gate_backward_builder.load()
    return op_module.cla_gate_backward(
        grad_merged,
        global_out,
        local_out,
        global_gate_logits,
        local_gate_logits,
        layout,
    )
