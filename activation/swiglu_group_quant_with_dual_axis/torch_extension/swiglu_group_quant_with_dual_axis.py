# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Torch registration for the forward-only SwigluGroupQuantWithDualAxis operator."""

import math
import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

E4M3FN_GE_DTYPE = 36
DUAL_AXIS = 5


def _geometry(x, dim):
    rank = x.dim()
    if rank < 1 or rank > 8:
        raise RuntimeError("x rank must be in [1,8]")
    if dim != -1:
        raise RuntimeError("only dim=-1 is supported")
    for size in x.shape:
        torch._check(size > 0, lambda: "x dimensions must be positive")
    torch._check(
        x.shape[-1] % 2 == 0,
        lambda: "x split dimension must be even",
    )
    rows = math.prod(x.shape[:-1]) if rank > 1 else 1
    cols = x.shape[-1] // 2
    return rows, cols


def _validate_static(
    x,
    weight,
    group_index,
    scale,
    dst_type,
    quant_mode,
    block_size,
    round_scale,
    clamp_limit,
    dst_type_max,
    output_origin,
    dim,
    alpha,
    bias,
    interleaved,
):
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("x must be float16 or bfloat16")
    if dst_type != E4M3FN_GE_DTYPE:
        raise RuntimeError("dst_type must be 36 (FLOAT8_E4M3FN)")
    if quant_mode != DUAL_AXIS:
        raise RuntimeError("quant_mode must be 5")
    if block_size not in (0, 32):
        raise RuntimeError("block_size must be 0 or 32")
    if not round_scale:
        raise RuntimeError("round_scale must be true")
    if interleaved:
        raise RuntimeError("interleaved=True is not supported")
    if scale is not None:
        raise RuntimeError("scale must be None for V2 MX modes")
    if not math.isfinite(alpha) or alpha <= 0:
        raise RuntimeError("alpha must be positive and finite")
    if not math.isfinite(bias) or not math.isfinite(dst_type_max):
        raise RuntimeError("bias and dst_type_max must be finite")
    if not math.isfinite(clamp_limit) or (clamp_limit != -1.0 and clamp_limit <= 0):
        raise RuntimeError("clamp_limit must be -1 or positive")
    rows, cols = _geometry(x, dim)
    if weight is not None:
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise RuntimeError("weight must be float16, bfloat16 or float32")
        torch._check(
            weight.numel() == rows,
            lambda: "weight must have T elements",
        )
    if group_index is not None and (
        group_index.dtype != torch.int64
        or group_index.dim() != 1
        or group_index.numel() == 0
    ):
        raise RuntimeError("group_index must be a non-empty int64 vector")
    if weight is not None and group_index is None:
        raise RuntimeError("weight is only supported when group_index is provided")
    return rows, cols


def _output_shapes(rows, cols, groups, has_group, output_origin):
    y = [rows, cols]
    scale1 = [rows, (cols + 63) // 64, 2]
    scale2_rows = rows // 64 + groups if has_group else (rows + 63) // 64
    return y, scale1, y, [scale2_rows, cols, 2], y if output_origin else [0]


def _check_forward_only(x, weight):
    if x.requires_grad or (weight is not None and weight.requires_grad):
        raise RuntimeError("swiglu_group_quant_with_dual_axis is forward-only and does not support autograd")


class SwigluGroupQuantWithDualAxisOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("swiglu_group_quant_with_dual_axis")

    def sources(self):
        return [self.resolve_source("swiglu_group_quant_with_dual_axis.cpp")]

    def schema(self):
        return (
            "swiglu_group_quant_with_dual_axis(Tensor x, Tensor? weight=None, Tensor? group_index=None, Tensor? scale=None, *, "
            "int dst_type=36, int quant_mode=5, int block_size=32, bool round_scale=True, "
            "float clamp_limit=-1.0, float dst_type_max=15.0, bool output_origin=False, int dim=-1, "
            "float alpha=1.702, float bias=1.0, bool interleaved=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def swiglu_group_quant_with_dual_axis_meta(
            x,
            weight=None,
            group_index=None,
            scale=None,
            *,
            dst_type=36,
            quant_mode=5,
            block_size=32,
            round_scale=True,
            clamp_limit=-1.0,
            dst_type_max=15.0,
            output_origin=False,
            dim=-1,
            alpha=1.702,
            bias=1.0,
            interleaved=False,
        ):
            rows, cols = _validate_static(
                x,
                weight,
                group_index,
                scale,
                dst_type,
                quant_mode,
                block_size,
                round_scale,
                clamp_limit,
                dst_type_max,
                output_origin,
                dim,
                alpha,
                bias,
                interleaved,
            )
            _check_forward_only(x, weight)
            shapes = _output_shapes(
                rows,
                cols,
                group_index.numel() if group_index is not None else 1,
                group_index is not None,
                output_origin,
            )
            return (
                x.new_empty(shapes[0], dtype=torch.float8_e4m3fn),
                x.new_empty(shapes[1], dtype=torch.float8_e8m0fnu),
                x.new_empty(shapes[2], dtype=torch.float8_e4m3fn),
                x.new_empty(shapes[3], dtype=torch.float8_e8m0fnu),
                x.new_empty(shapes[4]),
            )


builder = SwigluGroupQuantWithDualAxisOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _swiglu_group_quant_with_dual_axis_npu(
    x,
    weight=None,
    group_index=None,
    scale=None,
    *,
    dst_type=36,
    quant_mode=5,
    block_size=32,
    round_scale=True,
    clamp_limit=-1.0,
    dst_type_max=15.0,
    output_origin=False,
    dim=-1,
    alpha=1.702,
    bias=1.0,
    interleaved=False,
):
    _check_forward_only(x, weight)
    outputs = builder.load().swiglu_group_quant_with_dual_axis(
        x,
        weight,
        group_index,
        scale,
        dst_type,
        quant_mode,
        block_size,
        round_scale,
        clamp_limit,
        dst_type_max,
        output_origin,
        dim,
        alpha,
        bias,
        interleaved,
    )
    return tuple(output.detach() for output in outputs)


def swiglu_group_quant_with_dual_axis(
    x,
    weight=None,
    group_index=None,
    scale=None,
    *,
    dst_type=36,
    quant_mode=5,
    block_size=32,
    round_scale=True,
    clamp_limit=-1.0,
    dst_type_max=15.0,
    output_origin=False,
    dim=-1,
    alpha=1.702,
    bias=1.0,
    interleaved=False,
):
    """Dispatch through torch.library so Meta/Fake and GE conversion remain visible."""
    _check_forward_only(x, weight)
    return torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis.default(
        x,
        weight,
        group_index,
        scale,
        dst_type=dst_type,
        quant_mode=quant_mode,
        block_size=block_size,
        round_scale=round_scale,
        clamp_limit=clamp_limit,
        dst_type_max=dst_type_max,
        output_origin=output_origin,
        dim=dim,
        alpha=alpha,
        bias=bias,
        interleaved=interleaved,
    )
