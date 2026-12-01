# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class LayerNormQuantOpBuilder(OpBuilder):
    """
    LayerNormQuant 算子的构建器

    基于 aclnnLayerNormQuant API 实现，融合 LayerNorm 与 INT8 静态量化（当前仅支持 quant_mode=0）。
    """

    def __init__(self):
        super().__init__("layer_norm_quant")

    def sources(self) -> list:
        return [self.resolve_source("layer_norm_quant.cpp")]

    def schema(self) -> str:
        # zero_points 在静态量化下为必选（aclnn 要求非空指针），故不作可选；属性 keyword-only。
        return (
            "layer_norm_quant("
            "Tensor x, "
            "Tensor gamma, "
            "Tensor beta, "
            "Tensor scale, "
            "Tensor zero_points, "
            "*, "
            "float epsilon=1e-5, "
            "int quant_mode=0"
            ") -> (Tensor res, Tensor scale_out)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def layer_norm_quant_meta(
            x: torch.Tensor,
            gamma: torch.Tensor,
            beta: torch.Tensor,
            scale: torch.Tensor,
            zero_points: torch.Tensor,
            *,
            epsilon: float = 1e-5,
            quant_mode: int = 0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # 与 csrc/layer_norm_quant.cpp 的 TORCH_CHECK 保持同口径（stay in lockstep）
            torch._check(
                x.dim() >= 1 and x.dim() <= 8,
                lambda: f"x must be 1-8 dimensional, but got {x.dim()}-d",
            )
            torch._check(
                gamma.dim() == 1 or (gamma.dim() == 2 and gamma.shape[0] == 1),
                lambda: (
                    f"gamma must be 1D or 2D with first dim 1, but got {tuple(gamma.shape)}"
                ),
            )
            torch._check(
                gamma.shape[-1] == x.shape[-1],
                lambda: (
                    f"gamma last dim {gamma.shape[-1]} must match x last dim {x.shape[-1]}"
                ),
            )
            torch._check(
                tuple(beta.shape) == tuple(gamma.shape),
                lambda: (
                    f"beta shape {tuple(beta.shape)} must match gamma shape {tuple(gamma.shape)}"
                ),
            )
            torch._check(
                scale.dim() == 1 and scale.shape[0] == 1,
                lambda: f"scale must have shape [1], but got {tuple(scale.shape)}",
            )
            torch._check(
                zero_points.dtype == torch.int8,
                lambda: f"zero_points dtype must be int8, but got {zero_points.dtype}",
            )
            torch._check(
                tuple(zero_points.shape) == tuple(scale.shape),
                lambda: (
                    f"zero_points shape {tuple(zero_points.shape)} must match scale shape {tuple(scale.shape)}"
                ),
            )
            torch._check(
                x.dtype in (torch.float16, torch.bfloat16, torch.float32),
                lambda: (
                    f"x dtype must be float16 / bfloat16 / float32, but got {x.dtype}"
                ),
            )
            torch._check(
                gamma.dtype == x.dtype,
                lambda: f"gamma dtype must match x dtype: {x.dtype} vs {gamma.dtype}",
            )
            torch._check(
                beta.dtype == x.dtype,
                lambda: f"beta dtype must match x dtype: {x.dtype} vs {beta.dtype}",
            )
            torch._check(
                scale.dtype == x.dtype,
                lambda: f"scale dtype must match x dtype: {x.dtype} vs {scale.dtype}",
            )
            torch._check(
                quant_mode == 0,
                lambda: (
                    f"quant_mode only supports 0 (static) currently, but got {quant_mode}"
                ),
            )

            res = torch.empty(x.shape, dtype=torch.int8, device="meta")
            scale_out = torch.empty(x.shape[:-1], dtype=torch.float32, device="meta")
            return res, scale_out


layer_norm_quant_builder = LayerNormQuantOpBuilder()
layer_norm_quant_builder._ensure_initialized()


@impl(get_as_library(), layer_norm_quant_builder.name, "PrivateUse1")
def layer_norm_quant(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    scale: torch.Tensor,
    zero_points: torch.Tensor,
    *,
    epsilon: float = 1e-5,
    quant_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 LayerNormQuant — 融合 LayerNorm 与 INT8 静态量化
    """
    op_module_norm = layer_norm_quant_builder.load()
    return op_module_norm.layer_norm_quant(
        x, gamma, beta, scale, zero_points, epsilon, quant_mode
    )
