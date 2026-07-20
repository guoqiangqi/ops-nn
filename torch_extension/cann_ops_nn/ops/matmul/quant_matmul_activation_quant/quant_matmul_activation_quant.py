# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple, List
import torch
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library


class QuantMatmulActivationQuantOpBuilder(OpBuilder):
    """
    QuantMatmulActivationQuant 算子的构建器
    基于 aclnnQuantMatmulActivationQuant API 实现，融合量化矩阵乘法、激活函数与输出量化。
    """

    def __init__(self):
        super().__init__("quant_matmul_activation_quant")

    def sources(self) -> list:
        return ["csrc/matmul/quant_matmul_activation_quant.cpp"]

    def schema(self) -> str:
        return (
            "quant_matmul_activation_quant("
            "Tensor x1, Tensor x2, *, Tensor? x1_scale=None, Tensor? x2_scale=None, Tensor? bias=None, "
            "int? x1_dtype=None, int? x2_dtype=None, int? x1scale_dtype=None, int? x2scale_dtype=None, "
            "bool? transpose_x1=None, bool? transpose_x2=None, int[]? group_sizes=None, str activation_type=\"gelu_tanh\", "
            "int? y_dtype=None, str quant_mode=\"mx\", str round_mode=\"rint\", int? scale_alg=0, float dst_type_max=0.0)"
            " -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def quant_matmul_activation_quant_meta(
            x1: torch.Tensor,
            x2: torch.Tensor,
            *,
            x1_scale: Optional[torch.Tensor] = None,
            x2_scale: Optional[torch.Tensor] = None,
            bias: Optional[torch.Tensor] = None,
            y_dtype: Optional[int] = None,
            x1_dtype: Optional[int] = None,
            x2_dtype: Optional[int] = None,
            x1scale_dtype: Optional[int] = None,
            x2scale_dtype: Optional[int] = None,
            transpose_x1: Optional[bool] = None,
            transpose_x2: Optional[bool] = None,
            group_sizes: Optional[List[int]] = None,
            activation_type: str = "gelu_tanh",
            quant_mode: str = "mx",
            round_mode: str = "rint",
            scale_alg: Optional[int] = 0,
            dst_type_max: float = 0.0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x1_dim_num = x1.dim()
            x2_dim_num = x2.dim()
            m = x1.size(x1_dim_num - 2)
            k = x1.size(x1_dim_num - 1)  # k 在后续 shape 推导中未使用，可省略
            n = x2.size(x2_dim_num - 1)

            # 2. 计算 output_size (Batch dims + M + N)
            output_size = list(x1.shape[:-2]) + [m, n]

            # 3. 计算 scale_size (包含分块与对齐逻辑)
            scale_size = list(output_size)
            axis_change = len(output_size) - 1

            ALIGN_NUM = 2
            BLOCK_SIZE = 32

            # 等价于 C++ 的 op_infer::CeilDiv(a, b) -> (a + b - 1) // b
            dim_size = (scale_size[axis_change] + BLOCK_SIZE - 1) // BLOCK_SIZE
            dim_size = (dim_size + ALIGN_NUM - 1) // ALIGN_NUM

            scale_size[axis_change] = dim_size
            scale_size.append(ALIGN_NUM)

            # 4. 判断特殊输出类型 (FLOAT4)
            y_dtype_val = y_dtype if y_dtype is not None else 0
            DTYPE_FLOAT4_E2M1 = 30
            DTYPE_FLOAT4_E1M2 = 31
            special_output_type = (y_dtype_val == DTYPE_FLOAT4_E2M1 or y_dtype_val == DTYPE_FLOAT4_E1M2)

            # 5. 分配 output tensor
            if special_output_type:
                last_dim_val = output_size[-1]
                torch._check(
                    last_dim_val % 2 == 0,
                    lambda: "The last dim output shape must be divisible by 2 if output dtype is FLOAT4_E2M1 or FLOAT4_E1M2"
                )
                output_size[-1] = last_dim_val // 2
                y = torch.empty(output_size, dtype=torch.uint8, device='meta')
            else:
                y = torch.empty(output_size, dtype=x1.dtype, device='meta')

            # 6. 分配 scale tensor (C++ 中固定为 Byte / uint8)
            scale = torch.empty(scale_size, dtype=torch.uint8, device='meta')

            return y, scale


# 实例化 Builder 并加载 C++ 扩展模块
quant_matmul_activation_quant_builder = QuantMatmulActivationQuantOpBuilder()
op_module_matmul = quant_matmul_activation_quant_builder.load()


# 注册 NPU (PrivateUse1) 后端的具体实现
@impl(get_as_library(), quant_matmul_activation_quant_builder.name, "PrivateUse1")
def quant_matmul_activation_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    *,
    x1_scale: Optional[torch.Tensor] = None,
    x2_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    x1_dtype: Optional[int] = None,
    x2_dtype: Optional[int] = None,
    x1scale_dtype: Optional[int] = None,
    x2scale_dtype: Optional[int] = None,
    transpose_x1: Optional[bool] = None,
    transpose_x2: Optional[bool] = None,
    group_sizes: Optional[List[int]] = None,
    activation_type: str = "gelu_tanh",
    y_dtype: Optional[int] = None,
    quant_mode: str = "mx",
    round_mode: str = "rint",
    scale_alg: Optional[int] = 0,
    dst_type_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 QuantMatmulActivationQuant — 融合量化矩阵乘法、激活函数与输出量化
    """
    return op_module_matmul.quant_matmul_activation_quant(
        x1, x2, bias, x1_scale, x2_scale, x1_dtype, x2_dtype,
        x1scale_dtype, x2scale_dtype, transpose_x1, transpose_x2,
        group_sizes, activation_type, y_dtype, quant_mode, round_mode, scale_alg, dst_type_max
    )
