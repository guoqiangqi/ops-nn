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

X_TYPE_FLOAT8_E5M2 = 291
X_TYPE_FLOAT8_E4M3FN = 292
X_TYPE_FLOAT4_E2M1 = 296
X_TYPE_FLOAT4_E1M2 = 297

DST_TYPE_FLOAT32 = 0
DST_TYPE_FLOAT16 = 1
DST_TYPE_BFLOAT16 = 27

_DST_TYPE_TO_DTYPE = {
    DST_TYPE_FLOAT32: torch.float32,
    DST_TYPE_FLOAT16: torch.float16,
    DST_TYPE_BFLOAT16: torch.bfloat16,
}


def _ceil_div(value: int, factor: int) -> int:
    return (value + factor - 1) // factor


def _is_packed_fp4(x: torch.Tensor) -> bool:
    return x.dtype == torch.uint8


def _logical_last_dim(x: torch.Tensor) -> int:
    return x.shape[-1] * FP4_PACK_FACTOR if _is_packed_fp4(x) else x.shape[-1]


def _validate_inputs(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    axis: int,
    dst_type: int,
    block_size: int,
    x_type: int,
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
    if _is_packed_fp4(x):
        torch._check(
            x_type in (X_TYPE_FLOAT4_E2M1, X_TYPE_FLOAT4_E1M2),
            lambda: (
                f"x_type must be {X_TYPE_FLOAT4_E2M1} (float4_e2m1fn_x2) or "
                f"{X_TYPE_FLOAT4_E1M2} (float4_e1m2fn_x2) when x is uint8, but got {x_type}"
            ),
        )
    else:
        torch._check(
            x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2),
            lambda: (
                "x dtype must be float8_e4m3fn, float8_e5m2 or uint8 "
                f"(packed float4), but got {x.dtype}"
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
    torch._check(
        dst_type in _DST_TYPE_TO_DTYPE,
        lambda: f"dst_type must be 0, 1 or 27, but got {dst_type}",
    )

    is_nvfp4 = mxscale.dtype == torch.float8_e4m3fn or (
        mxscale.dtype == torch.uint8 and block_size == NVFP4_BLOCK_SIZE
    )
    is_fp4 = _is_packed_fp4(x)
    if is_nvfp4:
        torch._check(
            is_fp4
            and x_type == X_TYPE_FLOAT4_E2M1
            and block_size == NVFP4_BLOCK_SIZE,
            lambda: "NVFP4 requires x=float4_e2m1 and block_size=16",
        )
    elif is_fp4:
        torch._check(
            block_size == MX_BLOCK_SIZE,
            lambda: "FLOAT4 x with float8_e8m0 scale requires block_size=32",
        )
    else:
        torch._check(
            block_size in (MX_BLOCK_SIZE, FP8_BLOCK_SIZE_64),
            lambda: "FP8 x with float8_e8m0 scale requires block_size 32 or 64",
        )

    logical_last_dim = _logical_last_dim(x)
    expected_scale_dim = _ceil_div(_ceil_div(logical_last_dim, block_size), SCALE_ALIGN)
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
            "int dst_type=27, "
            "int block_size=32, "
            f"int x_type={X_TYPE_FLOAT4_E2M1}"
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
            block_size: int = MX_BLOCK_SIZE,
            x_type: int = X_TYPE_FLOAT4_E2M1,
        ) -> torch.Tensor:
            _validate_inputs(x, mxscale, axis, dst_type, block_size, x_type)
            y_shape = list(x.shape)
            y_shape[-1] = _logical_last_dim(x)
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
    block_size: int = MX_BLOCK_SIZE,
    x_type: int = X_TYPE_FLOAT4_E2M1,
) -> torch.Tensor:
    """NPU 设备上的 AntiMxQuant 实现"""
    op_module_quant = anti_mx_quant_builder.load()
    return op_module_quant.anti_mx_quant(x, mxscale, axis, dst_type, block_size, x_type)
