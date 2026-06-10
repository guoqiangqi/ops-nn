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
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder.builder import OpBuilder, AS_LIBRARY


class FusedMatMulOpBuilder(OpBuilder):
    """
    FusedMatMul算子的构建器

    负责：
    1. 定义算子schema
    2. 实现Meta函数（形状推导）
    3. JIT编译C++代码
    """

    def __init__(self):
        super().__init__("fused_mat_mul")

    def sources(self) -> list:
        return ['csrc/matmul/fused_mat_mul.cpp']

    def schema(self) -> str:
        return (
            "fused_mat_mul("
            "Tensor x1, "
            "Tensor x2, "
            "Tensor? bias=None, "
            "Tensor? x3=None, "
            "str fusedOpType=\"\", "
            "int cubeMathType=0"
            ") -> Tensor"
        )

    def register_meta(self):
        """
        注册Meta函数

        Meta函数用于：
        1. 形状推导：根据输入形状计算输出形状
        2. 类型推导：根据输入类型计算输出类型
        3. Autograd支持：提供FakeTensor支持
        """
        @impl(AS_LIBRARY, self.name, "Meta")
        def fused_mat_mul_meta(
            x1: torch.Tensor,
            x2: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            x3: Optional[torch.Tensor] = None,
            fusedOpType: str = "",
            cubeMathType: int = 0
        ) -> torch.Tensor:
            torch._check(
                x1.dim() >= 2 and x1.dim() <= 6,
                lambda: f"x1维度必须在2-6之间, 但得到{x1.dim()}-d"
            )
            torch._check(
                x2.dim() >= 2 and x2.dim() <= 6,
                lambda: f"x2维度必须在2-6之间, 但得到{x2.dim()}-d"
            )
            torch._check(
                x1.size(-1) == x2.size(-2),
                lambda: f"x1和x2维度必须匹配: {x1.size(-1)} vs {x2.size(-2)}"
            )
            valid_ops = ["", "add", "mul", "gelu_erf", "gelu_tanh", "relu"]
            torch._check(
                fusedOpType in valid_ops,
                lambda: f"fusedOpType必须是{valid_ops}之一, 但得到'{fusedOpType}'"
            )
            output_shape = list(x1.shape)
            output_shape[-1] = x2.shape[-1]
            output_dtype = x1.dtype
            return torch.empty(
                output_shape,
                dtype=output_dtype,
                device="meta"
            )


fused_mat_mul_builder = FusedMatMulOpBuilder()
op_module = fused_mat_mul_builder.load()


@impl(AS_LIBRARY, fused_mat_mul_builder.name, "PrivateUse1")
def fused_mat_mul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    x3: Optional[torch.Tensor] = None,
    fusedOpType: str = "",
    cubeMathType: int = 0
) -> torch.Tensor:
    """
    NPU设备上的FusedMatMul实现

    'PrivateUse1' 是PyTorch用于自定义NPU后端的dispatch key
    当调用torch.ops.cann_ops_nn.fused_mat_mul时，
    如果输入张量在NPU设备上，会路由到此函数
    """
    return op_module.fused_mat_mul(
        x1, x2, bias, x3, fusedOpType, cubeMathType
    )


try:
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.fused_mat_mul.default)
    def convert_fused_mat_mul(
        x1: Tensor,
        x2: Tensor,
        bias: Optional[Tensor] = None,
        x3: Optional[Tensor] = None,
        fusedOpType: str = "",
        cubeMathType: int = 0,
        meta_outputs=None
    ):
        return ge.FusedMatMul(
            x1, x2,
            bias=bias,
            x3=x3,
            fusedOpType=fusedOpType,
            cubeMathType=cubeMathType
        )
except Exception:
    pass