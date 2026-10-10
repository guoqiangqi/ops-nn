# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from typing import Optional

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _check_tensor(
    tensor: torch.Tensor, dtype: torch.dtype, rank: int, device: torch.device, name: str
) -> None:
    torch._check(tensor.dim() == rank, lambda: f"{name} must have rank {rank}")
    torch._check(tensor.dtype == dtype, lambda: f"{name} must have dtype {dtype}")
    torch._check(tensor.layout == torch.strided, lambda: f"{name} must be strided")
    torch._check(
        tensor.device == device, lambda: f"{name} must be on the same device as hidden"
    )
    for dim in tensor.shape:
        torch._check(dim <= 0xFFFFFFFF, lambda: f"{name} dimensions must fit UINT32")


class ConfidenceHeadFusedOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("confidence_head_fused")

    def sources(self) -> list:
        return [self.resolve_source("confidence_head_fused.cpp")]

    def schema(self) -> str:
        return (
            "confidence_head_fused(Tensor hidden, Tensor weight, *, "
            "Tensor? markov_emb=None, Tensor? temperature=None, "
            "Tensor? clamp_low=None, Tensor? clamp_high=None) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def confidence_head_fused_meta(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            *,
            markov_emb: Optional[torch.Tensor] = None,
            temperature: Optional[torch.Tensor] = None,
            clamp_low: Optional[torch.Tensor] = None,
            clamp_high: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            _check_tensor(hidden, torch.bfloat16, 2, hidden.device, "hidden")
            _check_tensor(weight, torch.bfloat16, 1, hidden.device, "weight")
            k_markov = 0
            if markov_emb is not None:
                _check_tensor(
                    markov_emb, torch.bfloat16, 2, hidden.device, "markov_emb"
                )
                torch._check(
                    markov_emb.shape[0] == hidden.shape[0],
                    lambda: "hidden and markov_emb batch sizes must match",
                )
                k_markov = markov_emb.shape[1]
            torch._check(
                hidden.shape[1] + k_markov <= 0xFFFFFFFF,
                lambda: "K1+K2 must fit UINT32",
            )
            torch._check(
                weight.shape[0] == hidden.shape[1] + k_markov,
                lambda: "weight length must equal K1+K2",
            )
            for name, tensor in (
                ("temperature", temperature),
                ("clamp_low", clamp_low),
                ("clamp_high", clamp_high),
            ):
                if tensor is not None:
                    _check_tensor(tensor, torch.float32, 1, hidden.device, name)
                    torch._check(
                        tensor.shape[0] == 1, lambda: f"{name} must have shape [1]"
                    )
            return hidden.new_empty((hidden.shape[0],), dtype=torch.float32)


confidence_head_fused_builder = ConfidenceHeadFusedOpBuilder()
confidence_head_fused_builder._ensure_initialized()


@impl(get_as_library(), confidence_head_fused_builder.name, "PrivateUse1")
def _confidence_head_fused(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    markov_emb: Optional[torch.Tensor] = None,
    temperature: Optional[torch.Tensor] = None,
    clamp_low: Optional[torch.Tensor] = None,
    clamp_high: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return confidence_head_fused_builder.load().confidence_head_fused(
        hidden, weight, markov_emb, temperature, clamp_low, clamp_high
    )


def confidence_head_fused(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    markov_emb: Optional[torch.Tensor] = None,
    temperature: Optional[torch.Tensor] = None,
    clamp_low: Optional[torch.Tensor] = None,
    clamp_high: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute confidence probabilities from BF16 hidden and optional Markov features."""
    return torch.ops.cann_ops_nn.confidence_head_fused(
        hidden,
        weight,
        markov_emb=markov_emb,
        temperature=temperature,
        clamp_low=clamp_low,
        clamp_high=clamp_high,
    )
