# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.openhuawei.com
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _weight_logical_dims(
    weight_carrier: torch.Tensor, weight_dims: Optional[Tuple[int, int, int]]
) -> Tuple[int, int, int]:
    """Resolve the logical (E, K, N) of the int32 5D NZ carrier (E, n1, k2, 16, 8)."""
    if weight_carrier.dim() != 5:
        raise ValueError(
            f"weight_carrier must be the int32 5D NZ carrier (E, ceil(N/64), ceil(K/16), 16, 8), "
            f"got rank {weight_carrier.dim()}"
        )
    if weight_dims is not None:
        e, k, n = weight_dims
        n1 = (n + 63) // 64
        k2 = (k + 15) // 16
        expected = (e, n1, k2, 16, 8)
        if tuple(weight_carrier.shape) != expected:
            raise ValueError(
                f"weight_carrier shape {tuple(weight_carrier.shape)} does not match "
                f"weight_dims (E={e}, K={k}, N={n}): expected {expected}"
            )
        return e, k, n
    # Only exact when K % 16 == 0 and N % 64 == 0.
    e = weight_carrier.shape[0]
    n = weight_carrier.shape[1] * 64
    k = weight_carrier.shape[2] * 16
    if weight_carrier.shape[3:] != (16, 8):
        raise ValueError(f"weight_carrier trailing dims must be (16, 8), got {weight_carrier.shape[3:]}")
    return e, k, n


class GroupedMatmulSituQuantOpBuilder(OpBuilder):
    """grouped_matmul_situ_quant 构建器（aclnnGroupedMatmulSituQuant）。

    MoE W4A8 Grouped Matmul + Situ 激活 + 逐行动态 INT8 量化（ascend950 / arch35）。
    weight 以 legacy C0=64 KN-NZ int4 载体（int32 5D）传入，deq_scale 以
    950 FixPipe uint64 编码（fp32 低 32 位 + bit46）传入 int64 载体。
    """

    def __init__(self):
        super().__init__("grouped_matmul_situ_quant")

    def sources(self) -> list:
        return [self.resolve_source("grouped_matmul_situ_quant.cpp")]

    def schema(self) -> str:
        return (
            "grouped_matmul_situ_quant("
            "Tensor x, Tensor weight_carrier, Tensor deq_scale, Tensor per_token_scale, Tensor group_list, "
            "*, float beta=4.0, float linear_beta=25.0, bool activate_left=True, int group_list_type=1, "
            "int[3]? weight_dims=None"
            ") -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def grouped_matmul_situ_quant_meta(
            x: torch.Tensor,
            weight_carrier: torch.Tensor,
            deq_scale: torch.Tensor,
            per_token_scale: torch.Tensor,
            group_list: torch.Tensor,
            *,
            beta: float = 4.0,
            linear_beta: float = 25.0,
            activate_left: bool = True,
            group_list_type: int = 1,
            weight_dims: Optional[Tuple[int, int, int]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            e, k, n = _weight_logical_dims(weight_carrier, weight_dims)
            torch._check(n % 2 == 0, lambda: f"weight N ({n}) must be even for the Situ gate/up split")
            torch._check(x.dim() == 2, lambda: f"x must be 2D (totalM, K), got rank {x.dim()}")
            torch._check(x.size(1) == k, lambda: f"x K ({x.size(1)}) must equal weight K ({k})")
            total_m = x.size(0)
            torch._check(
                deq_scale.numel() == e * n,
                lambda: f"deq_scale numel ({deq_scale.numel()}) must equal E*N ({e * n})",
            )
            torch._check(
                per_token_scale.numel() == total_m,
                lambda: f"per_token_scale numel must equal totalM ({total_m})",
            )
            torch._check(group_list.numel() == e, lambda: f"group_list numel must equal E ({e})")
            y = torch.empty((total_m, n // 2), dtype=torch.int8, device="meta")
            y_scale = torch.empty((total_m,), dtype=torch.float32, device="meta")
            return y, y_scale


grouped_matmul_situ_quant_builder = GroupedMatmulSituQuantOpBuilder()
grouped_matmul_situ_quant_builder._ensure_initialized()


@impl(get_as_library(), grouped_matmul_situ_quant_builder.name, "PrivateUse1")
def grouped_matmul_situ_quant(
    x: torch.Tensor,
    weight_carrier: torch.Tensor,
    deq_scale: torch.Tensor,
    per_token_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    beta: float = 4.0,
    linear_beta: float = 25.0,
    activate_left: bool = True,
    group_list_type: int = 1,
    weight_dims: Optional[Tuple[int, int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NPU 上的 GroupedMatmulSituQuant — W4A8 GMM + Situ + 逐行动态 INT8 量化。"""
    op_module = grouped_matmul_situ_quant_builder.load()
    return op_module.grouped_matmul_situ_quant(
        x,
        weight_carrier,
        deq_scale,
        per_token_scale,
        group_list,
        beta,
        linear_beta,
        activate_left,
        group_list_type,
        weight_dims,
    )
