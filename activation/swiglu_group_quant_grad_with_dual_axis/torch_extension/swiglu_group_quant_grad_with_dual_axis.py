# Copyright (c) 2026 Huawei Technologies Co., Ltd.

from typing import List, Optional

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


FP8_E5M2 = 35
FP8_E4M3FN = 36


class SwigluGroupQuantGradWithDualAxisOpBuilder(OpBuilder):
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
            "int quant_mode=1, int dst_type=36, int block_size=32) -> Tensor[]"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def meta(
            grad_y,
            x,
            *,
            weight=None,
            y_origin=None,
            group_index=None,
            clamp_limit=-1.0,
            dim=-1,
            alpha=1.702,
            bias=1.0,
            interleaved=False,
            quant_mode=1,
            dst_type=36,
            block_size=32,
        ):
            if dim != -1:
                raise ValueError("only dim=-1 is supported")
            if quant_mode != 1:
                raise ValueError("quant_mode must be 1")
            if dst_type not in (FP8_E5M2, FP8_E4M3FN):
                raise ValueError("dst_type must be 35 or 36")
            if group_index is None and (weight is not None or y_origin is not None):
                raise ValueError(
                    "weight and y_origin must be None when group_index is None"
                )
            if (weight is None) != (y_origin is None):
                raise ValueError("weight and y_origin must be provided together")

            width = x.shape[-1]
            rows = grad_y.numel() // (width // 2)
            fp8_dtype = (
                torch.float8_e5m2 if dst_type == FP8_E5M2
                else torch.float8_e4m3fn
            )
            y1 = x.new_empty((rows, width), dtype=fp8_dtype)
            scale1 = x.new_empty(
                (rows, (width + 63) // 64, 2), dtype=torch.float8_e8m0fnu
            )
            y2 = x.new_empty((rows, width), dtype=fp8_dtype)
            scale2_rows = (
                (rows + 63) // 64
                if group_index is None
                else rows // 64 + group_index.numel()
            )
            scale2 = x.new_empty(
                (scale2_rows, width, 2), dtype=torch.float8_e8m0fnu
            )
            outputs = [y1, scale1, y2, scale2]
            if group_index is not None:
                grad_weight = (
                    x.new_empty((0,), dtype=torch.float32)
                    if weight is None
                    else x.new_empty(weight.shape, dtype=torch.float32)
                )
                outputs.append(grad_weight)
            return outputs


builder = SwigluGroupQuantGradWithDualAxisOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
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
    quant_mode: int = 1,
    dst_type: int = 36,
    block_size: int = 32,
) -> List[torch.Tensor]:
    module = builder.load()
    return module.swiglu_group_dual_quant_backward(
        grad_y,
        x,
        weight,
        y_origin,
        group_index,
        clamp_limit,
        dim,
        alpha,
        bias,
        interleaved,
        quant_mode,
        dst_type,
        block_size,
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
    quant_mode: int = 1,
    dst_type: int = 36,
    block_size: int = 32,
) -> List[torch.Tensor]:
    return torch.ops.cann_ops_nn.swiglu_group_dual_quant_backward(
        grad_y,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=clamp_limit,
        dim=dim,
        alpha=alpha,
        bias=bias,
        interleaved=interleaved,
        quant_mode=quant_mode,
        dst_type=dst_type,
        block_size=block_size,
    )
