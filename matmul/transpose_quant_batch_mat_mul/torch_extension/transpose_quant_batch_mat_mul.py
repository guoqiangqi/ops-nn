# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, List
import torch
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library

_FLOAT4_E2M1 = torch_npu.float4_e2m1fn_x2


class TransposeQuantBatchMatMulOpBuilder(OpBuilder):

    def __init__(self):
        super().__init__("transpose_quant_batch_mat_mul")

    def sources(self) -> list:
        return [self.resolve_source("transpose_quant_batch_mat_mul.cpp")]

    def schema(self) -> str:
        return (
            "transpose_quant_batch_mat_mul("
            "Tensor x1, Tensor x2, *, int dtype, Tensor? bias=None, Tensor? x1_scale=None, "
            "Tensor? x2_scale=None, int[]? group_sizes=None, int[]? perm_x1=None, "
            "int[]? perm_x2=None, int[]? perm_y=None, int? batch_split_factor=None, "
            "int? x1_dtype=None, int? x2_dtype=None, "
            "int? x1_scale_dtype=None, int? x2_scale_dtype=None"
            ") -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def transpose_quant_batch_mat_mul_meta(
            x1: torch.Tensor,
            x2: torch.Tensor,
            *,
            dtype: int,
            bias: Optional[torch.Tensor] = None,
            x1_scale: Optional[torch.Tensor] = None,
            x2_scale: Optional[torch.Tensor] = None,
            group_sizes: Optional[List[int]] = None,
            perm_x1: Optional[List[int]] = None,
            perm_x2: Optional[List[int]] = None,
            perm_y: Optional[List[int]] = None,
            batch_split_factor: Optional[int] = None,
            x1_dtype: Optional[int] = None,
            x2_dtype: Optional[int] = None,
            x1_scale_dtype: Optional[int] = None,
            x2_scale_dtype: Optional[int] = None,
        ) -> torch.Tensor:
            default_perm_x1 = [1, 0, 2]
            default_perm_x2 = [0, 1, 2]
            default_perm_y = [1, 0, 2]

            perm_x1_real = perm_x1 if perm_x1 is not None else default_perm_x1
            perm_x2_real = perm_x2 if perm_x2 is not None else default_perm_x2
            perm_y_real = perm_y if perm_y is not None else default_perm_y
            batch_split_factor_value = batch_split_factor if batch_split_factor is not None else 1

            m_dim = x1.size(perm_x1_real[1])
            batch_dim = x1.size(perm_x1_real[0])
            n_dim = x2.size(perm_x2_real[2])

            output_size = [m_dim, batch_dim, n_dim]

            if batch_split_factor_value > 1:
                output_size = [
                    batch_split_factor_value,
                    m_dim,
                    batch_dim * n_dim // batch_split_factor_value,
                ]

            return torch.empty(output_size, dtype=x1.dtype, device="meta")


transpose_quant_batch_mat_mul_builder = TransposeQuantBatchMatMulOpBuilder()
transpose_quant_batch_mat_mul_builder._ensure_initialized()


@impl(get_as_library(), transpose_quant_batch_mat_mul_builder.name, "PrivateUse1")
def transpose_quant_batch_mat_mul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    *,
    dtype: int,
    bias: Optional[torch.Tensor] = None,
    x1_scale: Optional[torch.Tensor] = None,
    x2_scale: Optional[torch.Tensor] = None,
    group_sizes: Optional[List[int]] = None,
    perm_x1: Optional[List[int]] = None,
    perm_x2: Optional[List[int]] = None,
    perm_y: Optional[List[int]] = None,
    batch_split_factor: Optional[int] = None,
    x1_dtype: Optional[int] = None,
    x2_dtype: Optional[int] = None,
    x1_scale_dtype: Optional[int] = None,
    x2_scale_dtype: Optional[int] = None,
) -> torch.Tensor:
    op_module_matmul = transpose_quant_batch_mat_mul_builder.load()
    return op_module_matmul.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype,
        bias,
        x1_scale,
        x2_scale,
        group_sizes,
        perm_x1,
        perm_x2,
        perm_y,
        batch_split_factor,
        x1_dtype,
        x2_dtype,
        x1_scale_dtype,
        x2_scale_dtype,
    )
