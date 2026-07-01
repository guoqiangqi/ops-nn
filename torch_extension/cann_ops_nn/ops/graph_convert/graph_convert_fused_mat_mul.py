# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for FusedMatMul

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
