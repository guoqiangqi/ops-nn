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
import torch_npu
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

DT_HIFLOAT8 = 34
DT_FLOAT8_E5M2 = 35
DT_FLOAT8_E4M3FN = 36
DT_FLOAT8_E8M0 = 37
DT_FLOAT4_E2M1 = 40
DT_FLOAT4_E1M2 = 41

TORCH_NPU_HIFLOAT8 = 290
TORCH_NPU_FLOAT8_E5M2 = 291
TORCH_NPU_FLOAT8_E4M3FN = 292
TORCH_NPU_FLOAT4_E2M1 = 296
TORCH_NPU_FLOAT4_E1M2 = 297


def _quant_y_dtype(dst_type: int):
    if dst_type == DT_FLOAT8_E5M2:
        return torch.float8_e5m2
    if dst_type == DT_FLOAT8_E4M3FN:
        return torch.float8_e4m3fn
    if dst_type in (DT_HIFLOAT8, DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
        return torch.uint8
    raise RuntimeError(f"unsupported dst_type: {dst_type}")


def _dst_type_value_to_ge_type(dst_type: int):
    if dst_type in (DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
        return dst_type
    if dst_type in (
        TORCH_NPU_HIFLOAT8,
        TORCH_NPU_FLOAT8_E5M2,
        TORCH_NPU_FLOAT8_E4M3FN,
        TORCH_NPU_FLOAT4_E2M1,
        TORCH_NPU_FLOAT4_E1M2,
    ):
        return dst_type - 256
    if dst_type == 23:
        return DT_FLOAT8_E5M2
    if dst_type == 24:
        return DT_FLOAT8_E4M3FN
    raise RuntimeError(f"unsupported dst_type: {dst_type}")


class SwigluGroupQuantOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("swiglu_group_quant")
        self._ensure_initialized()

    def sources(self):
        return ["csrc/activation/swiglu_group_quant.cpp", "csrc/common/aclnn_common.cpp"]

    def schema(self) -> str:
        return (
            "swiglu_group_quant(Tensor x, *, Tensor? weight=None, Tensor? group_index=None, Tensor? scale=None, "
            "int dst_type=292, int quant_mode=0, int block_size=0, bool round_scale=False, "
            "float clamp_limit=-1.0, float dst_type_max=448.0, bool output_origin=False) -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def swiglu_group_quant_meta(
            x,
            *,
            weight=None,
            group_index=None,
            scale=None,
            dst_type=TORCH_NPU_FLOAT8_E4M3FN,
            quant_mode=0,
            block_size=0,
            round_scale=False,
            clamp_limit=-1.0,
            dst_type_max=448.0,
            output_origin=False,
        ):
            dst_type = _dst_type_value_to_ge_type(dst_type)
            torch._check(not output_origin, lambda: "output_origin must be false.")
            torch._check(x.dim() > 0, lambda: "x rank should be greater than 0.")
            torch._check(x.size(-1) >= 256 and x.size(-1) % 256 == 0,
                         lambda: "x last dim should be greater than or equal to 256 and divisible by 256.")
            torch._check(dst_type in (DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT4_E1M2),
                         lambda: "unsupported dst_type.")
            torch._check(quant_mode in (0, 1, 3), lambda: "unsupported quant_mode.")
            torch._check(quant_mode != 3 or dst_type in (DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN),
                         lambda: "quant_mode=3 only supports HIFLOAT8 or FP8 dst_type.")
            torch._check(dst_type not in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2) or quant_mode == 1,
                         lambda: "FP4 dst_type requires quant_mode=1.")
            torch._check(quant_mode != 1 or round_scale, lambda: "round_scale should be true when quant_mode=1.")
            if weight is not None:
                torch._check(weight.dtype == torch.float32, lambda: "weight dtype should be float32.")
                bs = 1
                for dim in x.shape[:-1]:
                    bs *= dim
                torch._check(weight.numel() == bs, lambda: "weight numel should equal x outer dim product.")
            if group_index is not None:
                torch._check(group_index.dtype == torch.int64, lambda: "group_index dtype should be int64.")
            if scale is not None:
                torch._check(scale.dtype == torch.float32, lambda: "scale dtype should be float32.")

            swiglu_last_dim = x.size(-1) // 2
            effective_dst_type = DT_HIFLOAT8 if quant_mode == 3 else dst_type
            y_shape = list(x.shape)
            y_shape[-1] = (
                (swiglu_last_dim + 1) // 2
                if effective_dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2)
                else swiglu_last_dim
            )

            if quant_mode == 3:
                y_scale_shape = [group_index.size(0) if group_index is not None else 1]
                y_scale_dtype = torch.float32
            else:
                y_scale_shape = list(x.shape[:-1])
                if quant_mode == 1:
                    y_scale_shape.extend([((swiglu_last_dim + 31) // 32 + 1) // 2, 2])
                    y_scale_dtype = torch.float8_e8m0fnu
                else:
                    y_scale_shape.append((swiglu_last_dim + 127) // 128)
                    y_scale_dtype = torch.float32

            y = x.new_empty(y_shape, dtype=_quant_y_dtype(effective_dst_type))
            y_scale = x.new_empty(y_scale_shape, dtype=y_scale_dtype)
            return y, y_scale


builder = SwigluGroupQuantOpBuilder()


@impl(get_as_library(), builder.name, "PrivateUse1")
def swiglu_group_quant(
    x,
    *,
    weight=None,
    group_index=None,
    scale=None,
    dst_type=TORCH_NPU_FLOAT8_E4M3FN,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=-1.0,
    dst_type_max=448.0,
    output_origin=False,
):
    dst_type = _dst_type_value_to_ge_type(dst_type)
    return builder.load().swiglu_group_quant(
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
    )
