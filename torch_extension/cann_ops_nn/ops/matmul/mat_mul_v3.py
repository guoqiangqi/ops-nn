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
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder.builder import OpBuilder, AS_LIBRARY


class MatMulOpBuilder(OpBuilder):
    """
    MatMul算子的构建器

    基于aclnnMatmul API实现，支持1D-6D张量的矩阵乘运算，
    内部由MatMulV3/BatchMatMulV3算子执行，910b芯片已安装kernel包。
    """

    def __init__(self):
        super().__init__("mat_mul_v3")

    def sources(self) -> list:
        return ['csrc/matmul/mat_mul_v3.cpp']

    def schema(self) -> str:
        return (
            "mat_mul_v3("
            "Tensor self, "
            "Tensor mat2, "
            "int cubeMathType=0"
            ") -> Tensor"
        )

    def register_meta(self):
        @impl(AS_LIBRARY, self.name, "Meta")
        def mat_mul_v3_meta(
            self: torch.Tensor,
            mat2: torch.Tensor,
            cubeMathType: int = 0,
        ) -> torch.Tensor:
            torch._check(
                self.dim() >= 1 and self.dim() <= 6,
                lambda: f"self must be 1-6 dimensional, but got {self.dim()}-d"
            )
            torch._check(
                mat2.dim() >= 1 and mat2.dim() <= 6,
                lambda: f"mat2 must be 1-6 dimensional, but got {mat2.dim()}-d"
            )
            torch._check(
                self.dtype == mat2.dtype,
                lambda: f"self and mat2 must have the same dtype: {self.dtype} vs {mat2.dtype}"
            )

            if self.dim() == 1 and mat2.dim() == 1:
                output_shape: list = []
            elif self.dim() == 1 and mat2.dim() == 2:
                output_shape = [mat2.shape[-1]]
            elif self.dim() == 2 and mat2.dim() == 1:
                output_shape = [self.shape[-2]]
            elif self.dim() == 2 and mat2.dim() == 2:
                output_shape = [self.shape[-2], mat2.shape[-1]]
            else:
                batch_shape = list(torch.broadcast_shapes(self.shape[:-2], mat2.shape[:-2]))
                output_shape = batch_shape + [self.shape[-2], mat2.shape[-1]]

            return torch.empty(output_shape, dtype=self.dtype, device="meta")


mat_mul_v3_builder = MatMulOpBuilder()
op_module_matmul = mat_mul_v3_builder.load()


@impl(AS_LIBRARY, mat_mul_v3_builder.name, "PrivateUse1")
def mat_mul_v3(
    self: torch.Tensor,
    mat2: torch.Tensor,
    cubeMathType: int = 0,
) -> torch.Tensor:
    """
    NPU设备上的MatMul实现

    当调用torch.ops.cann_ops_nn.mat_mul_v3时，
    如果输入张量在NPU设备上，会路由到此函数
    """
    return op_module_matmul.mat_mul_v3(self, mat2, cubeMathType)


try:
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.mat_mul_v3.default)
    def convert_mat_mul_v3(
        self: Tensor,
        mat2: Tensor,
        cubeMathType: int = 0,
        meta_outputs=None,
    ):
        if self.rank >= 3 or mat2.rank >= 3:
            return ge.BatchMatMul(self, mat2)
        if self.rank == 1 and mat2.rank == 1:
            self_2d = ge.Unsqueeze(self, axes=[0])
            mat2_2d = ge.Unsqueeze(mat2, axes=[1])
            result_2d = ge.MatMul(self_2d, mat2_2d, None)
            return ge.Squeeze(result_2d, axis=[0, 1])
        if self.rank == 1:
            self_2d = ge.Unsqueeze(self, axes=[0])
            result_2d = ge.MatMul(self_2d, mat2, None)
            return ge.Squeeze(result_2d, axis=[0])
        if mat2.rank == 1:
            mat2_2d = ge.Unsqueeze(mat2, axes=[1])
            result_2d = ge.MatMul(self, mat2_2d, None)
            return ge.Squeeze(result_2d, axis=[1])
        return ge.MatMul(self, mat2, None)

except Exception:
    pass