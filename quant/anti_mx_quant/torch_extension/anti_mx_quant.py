#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

MX_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16
FP8_BLOCK_SIZE_64 = 64
FP4_PACK_FACTOR = 2
SCALE_ALIGN = 2
MIN_X_RANK = 1
MAX_X_RANK = 7

SRC_TYPE_FLOAT8_E5M2 = 291
SRC_TYPE_FLOAT8_E4M3FN = 292
SRC_TYPE_FLOAT4_E2M1 = 296
SRC_TYPE_FLOAT4_E1M2 = 297

DST_TYPE_FLOAT16 = 5
DST_TYPE_FLOAT32 = 6
DST_TYPE_BFLOAT16 = 15

_DST_TYPE_TO_DTYPE = {
    DST_TYPE_FLOAT16: torch.float16,
    DST_TYPE_FLOAT32: torch.float32,
    DST_TYPE_BFLOAT16: torch.bfloat16,
}
_SRC_TYPE_TO_DTYPE = {
    SRC_TYPE_FLOAT8_E5M2: torch.float8_e5m2,
    SRC_TYPE_FLOAT8_E4M3FN: torch.float8_e4m3fn,
}


def _ceil_div(value: int, factor: int) -> int:
    return (value + factor - 1) // factor


def _is_fp4_src(src_type: int) -> bool:
    return src_type in (SRC_TYPE_FLOAT4_E2M1, SRC_TYPE_FLOAT4_E1M2)


def _logical_last_dim(x: torch.Tensor, src_type: int) -> int:
    return x.shape[-1] * FP4_PACK_FACTOR if _is_fp4_src(src_type) else x.shape[-1]


def _resolve_block_size(mxscale: torch.Tensor, block_size: Optional[int]) -> int:
    if block_size is not None:
        return block_size
    return NVFP4_BLOCK_SIZE if mxscale.dtype == torch.float8_e4m3fn else MX_BLOCK_SIZE


def _validate_inputs(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    axis: int,
    dst_type: int,
    src_type: int,
    block_size: Optional[int],
) -> None:
    torch._check(
        x.dim() >= MIN_X_RANK and x.dim() <= MAX_X_RANK,
        lambda: f"x rank must be in [{MIN_X_RANK}, {MAX_X_RANK}], but got {x.dim()}",
    )
    torch._check(
        mxscale.dim() == x.dim() + 1,
        lambda: (
            f"mxscale rank must be x rank + 1, but got mxscale rank {mxscale.dim()} "
            f"for x rank {x.dim()}"
        ),
    )
    torch._check(
        axis == -1 or axis == x.dim() - 1,
        lambda: f"axis only supports -1 or rank(x)-1, but got {axis}",
    )
    torch._check(
        dst_type in _DST_TYPE_TO_DTYPE,
        lambda: f"dst_type must be 5, 6 or 15, but got {dst_type}",
    )
    torch._check(
        src_type
        in (
            SRC_TYPE_FLOAT8_E5M2,
            SRC_TYPE_FLOAT8_E4M3FN,
            SRC_TYPE_FLOAT4_E2M1,
            SRC_TYPE_FLOAT4_E1M2,
        ),
        lambda: f"src_type must be 291, 292, 296 or 297, but got {src_type}",
    )

    if _is_fp4_src(src_type):
        torch._check(
            x.dtype == torch.uint8,
            lambda: f"when src_type is float4, x dtype must be uint8, but got {x.dtype}",
        )
        torch._check(
            x.is_contiguous(),
            lambda: "float4 x does not support non-contiguous tensor",
        )
    else:
        torch._check(
            x.dtype == _SRC_TYPE_TO_DTYPE[src_type],
            lambda: (
                f"for float8, x dtype must be same as src_type "
                f"({_SRC_TYPE_TO_DTYPE[src_type]}), but got {x.dtype}"
            ),
        )

    torch._check(
        mxscale.dtype
        in (torch.float8_e8m0fnu, torch.float8_e4m3fn, torch.uint8),
        lambda: (
            "mxscale dtype must be float8_e8m0fnu, float8_e4m3fn or uint8, "
            f"but got {mxscale.dtype}"
        ),
    )

    effective_block_size = _resolve_block_size(mxscale, block_size)
    is_nvfp4 = mxscale.dtype == torch.float8_e4m3fn or (
        mxscale.dtype == torch.uint8 and effective_block_size == NVFP4_BLOCK_SIZE
    )
    if is_nvfp4:
        torch._check(
            src_type == SRC_TYPE_FLOAT4_E2M1
            and effective_block_size == NVFP4_BLOCK_SIZE,
            lambda: "NVFP4 requires src_type=float4_e2m1 and block_size=16",
        )
    elif _is_fp4_src(src_type):
        torch._check(
            effective_block_size == MX_BLOCK_SIZE,
            lambda: "float4 x with float8_e8m0 scale requires block_size=32",
        )
    else:
        torch._check(
            effective_block_size in (MX_BLOCK_SIZE, FP8_BLOCK_SIZE_64),
            lambda: "float8 x with float8_e8m0 scale requires block_size 32 or 64",
        )

    logical_last_dim = _logical_last_dim(x, src_type)
    expected_scale_dim = _ceil_div(_ceil_div(logical_last_dim, effective_block_size), SCALE_ALIGN)
    torch._check(
        mxscale.shape[-1] == SCALE_ALIGN,
        lambda: f"the last dim of mxscale must be 2, but got {mxscale.shape[-1]}",
    )
    torch._check(
        mxscale.shape[-2] == expected_scale_dim,
        lambda: (
            f"mxscale.shape[-2] must be ceil(ceil(x.shape[-1] / block_size) / 2)="
            f"{expected_scale_dim}, but got {mxscale.shape[-2]}"
        ),
    )


class AntiMxQuantOpBuilder(OpBuilder):
    """AntiMxQuant 算子的构建器"""

    def __init__(self):
        super().__init__("anti_mx_quant")

    def sources(self) -> list:
        return [self.resolve_source("anti_mx_quant.cpp")]

    def schema(self) -> str:
        return (
            "anti_mx_quant("
            "Tensor x, "
            "Tensor mxscale, "
            "*, "
            "int axis=-1, "
            f"int dst_type={DST_TYPE_BFLOAT16}, "
            f"int src_type={SRC_TYPE_FLOAT8_E4M3FN}, "
            "int? block_size=None"
            ") -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def anti_mx_quant_meta(
            x: torch.Tensor,
            mxscale: torch.Tensor,
            *,
            axis: int = -1,
            dst_type: int = DST_TYPE_BFLOAT16,
            src_type: int = SRC_TYPE_FLOAT8_E4M3FN,
            block_size: Optional[int] = None,
        ) -> torch.Tensor:
            _validate_inputs(x, mxscale, axis, dst_type, src_type, block_size)
            y_shape = list(x.shape)
            y_shape[-1] = _logical_last_dim(x, src_type)
            return torch.empty(y_shape, dtype=_DST_TYPE_TO_DTYPE[dst_type], device="meta")


anti_mx_quant_builder = AntiMxQuantOpBuilder()
anti_mx_quant_builder._ensure_initialized()


@impl(get_as_library(), anti_mx_quant_builder.name, "PrivateUse1")
def anti_mx_quant(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    *,
    axis: int = -1,
    dst_type: int = DST_TYPE_BFLOAT16,
    src_type: int = SRC_TYPE_FLOAT8_E4M3FN,
    block_size: Optional[int] = None,
) -> torch.Tensor:
    """NPU 设备上的 AntiMxQuant 实现"""
    op_module_quant = anti_mx_quant_builder.load()
    return op_module_quant.anti_mx_quant(
        x, mxscale, axis, dst_type, src_type, block_size
    )
