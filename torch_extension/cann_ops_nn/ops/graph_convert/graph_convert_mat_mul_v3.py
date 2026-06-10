# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for MatMulV3

try:
    import torch
    import torch_npu
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from typing import Optional
    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

if _TORCHAIR_AVAILABLE:
    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.mat_mul_v3.default)
    def convert_mat_mul_v3(
        self: Tensor,
        mat2: Tensor,
        cubeMathType: int = 0,
        meta_outputs=None,
    ):
        if self.rank >= 3 or mat2.rank >= 3:
            if self.rank == 1:
                self_2d = ge.Unsqueeze(self, axes=[0])
                result = ge.BatchMatMul(self_2d, mat2)
                return ge.Squeeze(result, axis=[mat2.rank - 2])
            elif mat2.rank == 1:
                mat2_2d = ge.Unsqueeze(mat2, axes=[1])
                result = ge.BatchMatMul(self, mat2_2d)
                return ge.Squeeze(result, axis=[self.rank - 1])
            else:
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
