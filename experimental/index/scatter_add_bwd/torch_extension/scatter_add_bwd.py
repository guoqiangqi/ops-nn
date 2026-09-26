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
from cann_ops_nn.op_builder import OpBuilder, get_as_library
from torch.library import impl


class ScatterAddBwdOpBuilder(OpBuilder):
    """ScatterAddBwd 算子构建器。

    基于 aclnnScatterAddBwd API 实现。对于每个源行 i：
        x_grad[i, :] = y_grad[indices[i], :] * s[i]
        s_grad[i]    = sum_j y_grad[indices[i], j] * x[i, j]
    """

    def __init__(self):
        super().__init__("scatter_add_bwd")

    def sources(self) -> list:
        return [self.resolve_source("scatter_add_bwd.cpp")]

    def schema(self) -> str:
        return (
            "scatter_add_bwd("
            "Tensor y_grad, "
            "Tensor x, "
            "Tensor s, "
            "Tensor indices"
            ") -> (Tensor x_grad, Tensor s_grad)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def scatter_add_bwd_meta(
            y_grad: torch.Tensor,
            x: torch.Tensor,
            s: torch.Tensor,
            indices: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            torch._check(
                y_grad.dim() == 2,
                lambda: f"y_grad must be 2-dimensional, but got {y_grad.dim()}-d",
            )
            torch._check(
                x.dim() == 2, lambda: f"x must be 2-dimensional, but got {x.dim()}-d"
            )
            torch._check(
                s.dim() == 1, lambda: f"s must be 1-dimensional, but got {s.dim()}-d"
            )
            torch._check(
                indices.dim() == 1,
                lambda: f"indices must be 1-dimensional, but got {indices.dim()}-d",
            )
            torch._check(
                y_grad.shape[1] == x.shape[1],
                lambda: (
                    f"y_grad and x must share hidden dim, got {y_grad.shape[1]} vs {x.shape[1]}"
                ),
            )
            torch._check(
                x.shape[0] == s.shape[0] and x.shape[0] == indices.shape[0],
                lambda: (
                    f"x, s and indices must share row count, got "
                    f"{x.shape[0]} vs {s.shape[0]} vs {indices.shape[0]}"
                ),
            )
            torch._check(
                y_grad.dtype in (torch.float16, torch.bfloat16),
                lambda: (
                    f"y_grad dtype must be float16 or bfloat16, but got {y_grad.dtype}"
                ),
            )
            torch._check(
                x.dtype == y_grad.dtype and s.dtype == y_grad.dtype,
                lambda: "y_grad, x and s must have the same dtype",
            )
            torch._check(
                indices.dtype == torch.int32,
                lambda: f"indices dtype must be int32, but got {indices.dtype}",
            )
            return x.new_empty(x.shape), s.new_empty(s.shape)


scatter_add_bwd_builder = ScatterAddBwdOpBuilder()
scatter_add_bwd_builder._ensure_initialized()


@impl(get_as_library(), scatter_add_bwd_builder.name, "PrivateUse1")
def _scatter_add_bwd(
    y_grad: torch.Tensor,
    x: torch.Tensor,
    s: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    op_module = scatter_add_bwd_builder.load()
    return op_module.scatter_add_bwd(y_grad, x, s, indices)


def scatter_add_bwd(
    y_grad: torch.Tensor,
    x: torch.Tensor,
    s: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NPU ScatterAddBwd —— ScatterAdd 前向算子的反向。

    参数：
        y_grad (Tensor): 上游梯度张量，形状 ``(D, H)``，dtype 为 float16/bfloat16，需为连续内存。
        x (Tensor): 前向源张量，形状 ``(N, H)``，dtype 与 ``y_grad`` 一致，需为连续内存。
        s (Tensor): 前向逐行缩放因子，形状 ``(N,)``，dtype 与 ``y_grad`` 一致，需为连续内存。
        indices (Tensor): 目标行索引，形状 ``(N,)``，dtype 为 int32，需为连续内存。

    返回：
        (Tensor, Tensor): ``(x_grad, s_grad)``，形状分别为 ``(N, H)`` 与 ``(N,)``，dtype 与 ``x``/``s`` 一致。
    """
    return torch.ops.cann_ops_nn.scatter_add_bwd(y_grad, x, s, indices)


scatter_add_bwd._cann_ops_nn_public_entry_ = True
