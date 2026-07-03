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
from typing import Optional, Tuple


class RmsNormDynamicQuantOpBuilder(OpBuilder):
    """
    RmsNormDynamicQuant 算子的构建器

    基于 aclnnRmsNormDynamicQuant API 实现，融合 RMS Normalization 与对称动态量化，
    常用于大语言模型（LLM）推理加速。
    """

    def __init__(self):
        super().__init__("rms_norm_dynamic_quant")

    def sources(self) -> list:
        return ['csrc/norm/rms_norm_dynamic_quant.cpp']

    def schema(self) -> str:
        return (
            "rms_norm_dynamic_quant("
            "Tensor x, "
            "Tensor gamma, "
            "Tensor? smooth_scales=None, "
            "Tensor? beta=None, "
            "float epsilon=1e-6, "
            "int dst_type=2"
            ") -> (Tensor y, Tensor scale)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def rms_norm_dynamic_quant_meta(
            x: torch.Tensor,
            gamma: torch.Tensor,
            smooth_scales: Optional[torch.Tensor] = None,
            beta: Optional[torch.Tensor] = None,
            epsilon: float = 1e-6,
            dst_type: int = 2,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # 维度检查
            torch._check(
                x.dim() >= 2 and x.dim() <= 8,
                lambda: f"x must be 2-8 dimensional, but got {x.dim()}-d"
            )
            torch._check(
                gamma.dim() == 1,
                lambda: f"gamma must be 1-dimensional, but got {gamma.dim()}-d"
            )
            torch._check(
                gamma.shape[0] == x.shape[-1],
                lambda: f"gamma size ({gamma.shape[0]}) must match x last dimension ({x.shape[-1]})"
            )
            torch._check(
                x.dtype in (torch.float16, torch.bfloat16),
                lambda: f"x dtype must be float16 or bfloat16, but got {x.dtype}"
            )
            torch._check(
                gamma.dtype == x.dtype,
                lambda: f"gamma dtype must match x dtype: {x.dtype} vs {gamma.dtype}"
            )

            # 输出 y: 与 x 同形状, dtype=int8
            y = torch.empty(x.shape, dtype=torch.int8, device="meta")
            # 输出 scale: x 去掉最后一维, dtype=float32
            scale_shape = x.shape[:-1]
            scale = torch.empty(scale_shape, dtype=torch.float32, device="meta")

            return y, scale


rms_norm_dynamic_quant_builder = RmsNormDynamicQuantOpBuilder()
op_module_norm = rms_norm_dynamic_quant_builder.load()


@impl(get_as_library(), rms_norm_dynamic_quant_builder.name, "PrivateUse1")
def rms_norm_dynamic_quant(
    x: torch.Tensor,
    gamma: torch.Tensor,
    smooth_scales: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
    dst_type: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 设备上的 RmsNormDynamicQuant 实现

    融合 RMS Normalization 与动态量化：
    1. 计算 RMSNorm: y = (x / sqrt(mean(x^2) + epsilon)) * gamma + beta
    2. 若提供 smooth_scales，则进行平滑缩放: input = y * smooth_scales
    3. 动态量化: scale = row_max(abs(input)) / 127.0, yOut = round(input / scale)

    参数:
        x: 输入张量 (2-8维, dtype=float16/bfloat16)
        gamma: 权重张量 (1维, 大小 = x 最后一维)
        smooth_scales: 平滑缩放权重 (可选, 1维)
        beta: 偏置项 (可选, 1维)
        epsilon: RMSNorm 中的 epsilon 值 (默认 1e-6)
        dst_type: 输出 y 的数据类型枚举值 (默认 2 = INT8)

    返回:
        (y, scale): y 为 INT8 量化结果 (与 x 同形状),
                    scale 为 FLOAT32 量化缩放因子 (x 去掉最后一维的形状)
    """
    return op_module_norm.rms_norm_dynamic_quant(
        x, gamma, smooth_scales, beta, epsilon, dst_type
    )
