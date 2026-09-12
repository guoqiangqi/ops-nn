# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch
from torch.library import impl


FP8_E5M2 = 35
FP8_E4M3FN = 36

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class SwigluGroupQuantBackwardOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("swiglu_group_quant_backward")

    def sources(self):
        return [self.resolve_source("swiglu_group_quant_grad.cpp")]

    def schema(self):
        return (
            "swiglu_group_quant_backward(Tensor grad_y, Tensor x, *, "
            "Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, "
            "float clamp_limit=-1.0) -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def swiglu_group_quant_backward_meta(
            grad_y, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=-1.0
        ):
            grad_x = x.new_empty(x.shape)
            if weight is not None:
                grad_weight = x.new_empty(weight.shape, dtype=torch.float32)
            else:
                grad_weight = x.new_empty([0], dtype=torch.float32)
            return grad_x, grad_weight



class SwigluGroupDualQuantBackwardOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("swiglu_group_dual_quant_backward")

    def sources(self):
        return [self.resolve_source("swiglu_group_dual_quant_backward.cpp")]

    def schema(self):
        return (
            "swiglu_group_dual_quant_backward("
            "Tensor grad_y, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, "
            "Tensor? group_index=None, float clamp_limit=-1.0, int dim=-1, "
            "float alpha=1.702, float bias=1.0, bool interleaved=False, "
            "int quant_mode=5, int dst_type=36, int block_size=32) "
            "-> (Tensor, Tensor?, Tensor, Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def meta(
            grad_y, x, *, weight=None, y_origin=None, group_index=None,
            clamp_limit=-1.0, dim=-1, alpha=1.702, bias=1.0,
            interleaved=False, quant_mode=5, dst_type=36, block_size=32,
        ):
            if dim != -1:
                raise ValueError("only dim=-1 is supported")
            width = x.shape[-1]
            hidden = width // 2
            keep = grad_y.numel() // hidden
            grad_x = x.new_empty(x.shape)
            grad_weight = None if weight is None else x.new_empty(weight.shape, dtype=torch.float32)
            if quant_mode not in (-1, 5) or dst_type not in (FP8_E5M2, FP8_E4M3FN):
                raise ValueError("quant_mode must be -1 or 5 and dst_type must be 35 or 36")
            if quant_mode == 5 and x.dtype == torch.float32:
                raise ValueError("quant_mode=5 MX quantization does not support float32 input")
            fp8_dtype = torch.float8_e5m2 if dst_type == FP8_E5M2 else torch.float8_e4m3fn
            if quant_mode == -1:
                empty_fp8 = x.new_empty((0,), dtype=fp8_dtype)
                empty_scale = x.new_empty((0,), dtype=torch.float8_e8m0fnu)
                return grad_x, grad_weight, empty_fp8, empty_scale, empty_fp8, empty_scale
            scale2_rows = (
                (keep + 63) // 64
                if group_index is None
                else keep // 64 + group_index.numel()
            )
            y1 = x.new_empty((keep, width), dtype=fp8_dtype)
            scale1 = x.new_empty((keep, (width + 63) // 64, 2), dtype=torch.float8_e8m0fnu)
            y2 = x.new_empty((keep, width), dtype=fp8_dtype)
            scale2 = x.new_empty((scale2_rows, width, 2), dtype=torch.float8_e8m0fnu)
            return grad_x, grad_weight, y1, scale1, y2, scale2

builder = SwigluGroupQuantBackwardOpBuilder()
builder._ensure_initialized()
dual_builder = SwigluGroupDualQuantBackwardOpBuilder()
dual_builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _swiglu_group_quant_backward(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    *,
    weight: torch.Tensor = None,
    y_origin: torch.Tensor = None,
    group_index: torch.Tensor = None,
    clamp_limit: float = -1.0,
):
    op_module = builder.load()
    return op_module.swiglu_group_quant_backward(
        grad_y, x, weight, y_origin, group_index, clamp_limit
    )


def swiglu_group_quant_backward(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    *,
    weight: torch.Tensor = None,
    y_origin: torch.Tensor = None,
    group_index: torch.Tensor = None,
    clamp_limit: float = -1.0,
):
    return torch.ops.cann_ops_nn.swiglu_group_quant_backward(
        grad_y,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=clamp_limit,
    )


@impl(get_as_library(), dual_builder.name, "PrivateUse1")
def _swiglu_group_dual_quant_backward(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    y_origin: Optional[torch.Tensor] = None,
    group_index: Optional[torch.Tensor] = None,
    clamp_limit: float = -1.0,
    dim: int = -1,
    alpha: float = 1.702,
    bias: float = 1.0,
    interleaved: bool = False,
    quant_mode: int = 5,
    dst_type: int = 36,
    block_size: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    module = dual_builder.load()
    return module.swiglu_group_dual_quant_backward(
        grad_y, x, weight, y_origin, group_index, clamp_limit, dim,
        alpha, bias, interleaved, quant_mode, dst_type, block_size,
    )


def swiglu_group_dual_quant_backward(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    y_origin: Optional[torch.Tensor] = None,
    group_index: Optional[torch.Tensor] = None,
    clamp_limit: float = -1.0,
    dim: int = -1,
    alpha: float = 1.702,
    bias: float = 1.0,
    interleaved: bool = False,
    quant_mode: int = 5,
    dst_type: int = 36,
    block_size: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.cann_ops_nn.swiglu_group_dual_quant_backward(
        grad_y, x, weight=weight, y_origin=y_origin, group_index=group_index,
        clamp_limit=clamp_limit, dim=dim, alpha=alpha, bias=bias,
        interleaved=interleaved, quant_mode=quant_mode, dst_type=dst_type,
        block_size=block_size,
    )
