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
import math
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library


TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP = {
    0: torch.uint8,
    1: torch.int8,
    2: torch.int16,
    3: torch.int32,
    4: torch.int64,
    5: torch.float16,
    6: torch.float32,
    7: torch.float64,
    8: torch.complex32,
    9: torch.complex64,
    10: torch.complex128,
    11: torch.bool,
    12: torch.qint8,
    13: torch.quint8,
    14: torch.qint32,
    15: torch.bfloat16,
    16: torch.quint4x2,
    21: torch.bits8,
    23: torch.float8_e5m2,
    24: torch.float8_e4m3fn,
    285: torch.uint8,  # torch_npu.int4 use torch.uint8
    290: torch.uint8,  # torch_npu.hifloat8 use torch.uint8
    291: torch.float8_e5m2,
    292: torch.float8_e4m3fn,
    296: torch.uint8,  # torch_npu.float4_e2m1fn_x2 use torch.uint8
    297: torch.uint8,  # torch_npu.float4_e1m2fn_x2 use torch.uint8
}


class ClippedSwigluOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("clipped_swiglu")

    def sources(self) -> list:
        return [self.resolve_source("clipped_swiglu.cpp")]

    def schema(self) -> str:
        return (
            "clipped_swiglu("
            "Tensor x, *, Tensor? group_index=None, "
            "int dim=-1, float alpha=1.702, float limit=7.0, float bias=1.0, bool interleaved=True, int clamp_mode=0"
            ") -> Tensor "
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def clipped_swiglu_meta(
            x: torch.Tensor,
            *,
            group_index=None,
            dim=-1,
            alpha=1.702,
            limit=7.0,
            bias=1.0,
            interleaved=True,
            clamp_mode=0,
        ):
            output_size = []
            for i in range(x.dim()):
                output_size.append(x.size(i))
            output_size[dim] = math.floor(output_size[dim] / 2)
            return torch.empty(output_size, dtype=x.dtype, device=x.device)


clipped_swiglu_builder = ClippedSwigluOpBuilder()
clipped_swiglu_builder._ensure_initialized()


@impl(get_as_library(), clipped_swiglu_builder.name, "PrivateUse1")
def clipped_swiglu(
    x: torch.Tensor,
    *,
    group_index=None,
    dim=-1,
    alpha=1.702,
    limit=7.0,
    bias=1.0,
    interleaved=True,
    clamp_mode=0,
):
    op_module = clipped_swiglu_builder.load()
    return op_module.clipped_swiglu(
        x, group_index, dim, alpha, limit, bias, interleaved, clamp_mode
    )
