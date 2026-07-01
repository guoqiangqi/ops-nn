# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for SwigluGroupGrad

try:
    import torch
    import torch_npu
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair.ge import attr
    from typing import Optional, Any
    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

if _TORCHAIR_AVAILABLE:
    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.swiglu_group_grad.default)
    def convert_swiglu_group_grad(
        grad_y: Tensor,
        x: Tensor,
        weight: Optional[Tensor] = None,
        y_origin: Optional[Tensor] = None,
        group_index: Optional[Tensor] = None,
        clamp_limit: float = 0.0,
        meta_outputs: Any = None,
    ):
        return torchair.ge.custom_op(
            "SwigluGroupGrad",
            inputs={
                "grad_y": grad_y,
                "x": x,
                "weight": weight,
                "y_origin": y_origin,
                "group_index": group_index,
            },
            attrs={"clamp_limit": attr.Float(clamp_limit)},
            outputs=['grad_x', 'grad_weight']
        )
