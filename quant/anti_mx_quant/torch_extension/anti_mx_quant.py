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


# Public torch dtype enum values used by torch_npu's npu_anti_mx_quant API.
# Native torch dtype enum values are 5/6/15.  The corresponding GE/ACL
# attributes use 1/0/27 and are handled by the graph converter's dtype map.
_DST_TYPE_TO_DTYPE = {
    5: torch.float16,
    6: torch.float32,
    15: torch.bfloat16,
    256: torch.float32,
    257: torch.float16,
    283: torch.bfloat16,
}
_FLOAT8_SRC_TYPES = {
    23: torch.float8_e5m2,
    24: torch.float8_e4m3fn,
    291: torch.float8_e5m2,
    292: torch.float8_e4m3fn,
}
_FLOAT4_SRC_TYPES = {296, 297}


class AntiMxQuantOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("anti_mx_quant")

    def sources(self) -> list:
        return [self.resolve_source("anti_mx_quant.cpp")]

    def schema(self) -> str:
        return (
            "anti_mx_quant(Tensor x, Tensor mxscale, *, "
            "int? axis=-1, int? dst_type=15, int? src_type=292) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def anti_mx_quant_meta(
            x: torch.Tensor,
            mxscale: torch.Tensor,
            *,
            axis: Optional[int] = -1,
            dst_type: Optional[int] = 15,
            src_type: Optional[int] = 292,
        ):
            axis_value = -1 if axis is None else axis
            dst_type_value = 15 if dst_type is None else dst_type
            src_type_value = 296 if src_type is None else src_type

            torch._check(
                1 <= x.dim() <= 7,
                lambda: f"X dimNum should be between 1 and 7, got {x.dim()}",
            )
            torch._check(
                2 <= mxscale.dim() <= 8,
                lambda: f"Mxscale dimNum should be between 2 and 8, got {mxscale.dim()}",
            )
            torch._check(
                -x.dim() <= axis_value < x.dim(),
                lambda: "Param (axis) is out of x dimension range",
            )
            torch._check(
                dst_type_value in _DST_TYPE_TO_DTYPE,
                lambda: (
                    "Parameter dst_type only supports torch.float16, torch.float32, "
                    f"torch.bfloat16, got {dst_type_value}"
                ),
            )
            torch._check(
                src_type_value in _FLOAT8_SRC_TYPES or src_type_value in _FLOAT4_SRC_TYPES,
                lambda: f"Unsupported src_type {src_type_value}",
            )
            torch._check(
                mxscale.dtype in (torch.uint8, torch.float8_e8m0fnu),
                lambda: "mxscale dtype must be uint8 or float8_e8m0fnu",
            )

            if src_type_value in _FLOAT4_SRC_TYPES:
                torch._check(
                    x.dtype == torch.uint8,
                    lambda: "When src_type is float4, x dtype must be uint8",
                )
                torch._check(
                    x.is_contiguous(),
                    lambda: "When src_type is float4, x must be contiguous",
                )
                output_shape = list(x.shape)
                torch._check(
                    output_shape[-1] <= ((1 << 63) - 1) // 2,
                    lambda: "When src_type is float4, unpacked last dimension exceeds int64 range",
                )
                output_shape[-1] *= 2
            else:
                torch._check(
                    x.dtype == _FLOAT8_SRC_TYPES[src_type_value],
                    lambda: "For float8, x dtype must be same as src_type, please check",
                )
                output_shape = list(x.shape)

            return torch.empty(
                output_shape,
                dtype=_DST_TYPE_TO_DTYPE[dst_type_value],
                device="meta",
            )


builder = AntiMxQuantOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _anti_mx_quant(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    *,
    axis: Optional[int] = -1,
    dst_type: Optional[int] = 15,
    src_type: Optional[int] = 292,
) -> torch.Tensor:
    op_module = builder.load()
    return op_module.anti_mx_quant(x, mxscale, axis, dst_type, src_type)


def anti_mx_quant(
    x: torch.Tensor,
    mxscale: torch.Tensor,
    *,
    axis: Optional[int] = -1,
    dst_type: Optional[int] = 15,
    src_type: Optional[int] = 292,
) -> torch.Tensor:
    """Dequantize FLOAT4/FLOAT8 MX data on NPU.

    Args:
        x: A 1-7 dimensional NPU tensor. FLOAT8 data uses the matching native
            torch dtype. FLOAT4 data uses contiguous uint8 storage, with two
            values packed in each byte of the last dimension.
        mxscale: A 2-8 dimensional NPU tensor containing E8M0 scale bits, stored
            as uint8 or float8_e8m0fnu. Its rank is x.dim() + 1 and the last
            dimension is 2. The quantization axis is grouped in blocks of 64
            logical x elements; remaining dimensions match x.
        axis: Quantization axis. Defaults to -1; None is also interpreted as -1.
            The currently supported axis values are determined by ACLNN.
        dst_type: torch dtype enum: 5 (float16), 6 (float32), or 15 (bfloat16).
            The corresponding torch_npu enum values 257, 256, and 283 are also
            accepted. None selects bfloat16.
        src_type: 23/291 (float8_e5m2), 24/292 (float8_e4m3fn), 296
            (float4_e2m1fn_x2), or 297 (float4_e1m2fn_x2). The default is 292.
            As in torch_npu.npu_anti_mx_quant, an explicit None selects 296.

    Returns:
        A tensor of the requested output dtype on x.device. FLOAT8 preserves
        x.shape; FLOAT4 doubles its last dimension to unpack the logical values.
    """
    return torch.ops.cann_ops_nn.anti_mx_quant(
        x,
        mxscale,
        axis=axis,
        dst_type=dst_type,
        src_type=src_type,
    )
