# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import torch
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder.builder import OpBuilder, get_as_library


class SwigluGroupGradOpBuilder(OpBuilder):

    def __init__(self):
        super().__init__("swiglu_group_grad")

    def sources(self) -> list:
        return ['csrc/quant/swiglu_group_grad.cpp']

    def schema(self) -> str:
        return (
            "swiglu_group_grad("
            "Tensor grad_y, "
            "Tensor x, "
            "*, "
            "Tensor? weight=None, "
            "Tensor? y_origin=None, "
            "Tensor? group_index=None, "
            "float clamp_limit=0.0"
            ") -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def swiglu_group_grad_meta(
            grad_y: torch.Tensor,
            x: torch.Tensor,
            weight: torch.Tensor = None,
            y_origin: torch.Tensor = None,
            group_index: torch.Tensor = None,
            clamp_limit: float = 0.0,
        ):
            torch._check(
                grad_y.numel() > 0,
                lambda: "grad_y should not be empty"
            )
            torch._check(
                x.numel() > 0,
                lambda: "x should not be empty"
            )
            torch._check(
                x.shape[-1] % 2 == 0,
                lambda: f"x last dim must be even, but got {x.shape[-1]}"
            )
            torch._check(
                clamp_limit >= 0.0,
                lambda: f"clamp_limit must be >= 0.0, but got {clamp_limit}"
            )

            grad_x = torch.empty(x.shape, dtype=grad_y.dtype, device="meta")

            if weight is not None and weight.numel() > 0:
                grad_weight = torch.empty(weight.shape, dtype=torch.float32, device="meta")
            else:
                grad_weight = torch.empty([0], dtype=torch.float32, device="meta")

            return (grad_x, grad_weight)


swiglu_group_grad_builder = SwigluGroupGradOpBuilder()
op_module = swiglu_group_grad_builder.load()


@impl(get_as_library(), swiglu_group_grad_builder.name, "PrivateUse1")
def swiglu_group_grad(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor = None,
    y_origin: torch.Tensor = None,
    group_index: torch.Tensor = None,
    clamp_limit: float = 0.0,
):
    return op_module.swiglu_group_grad(grad_y, x, weight, y_origin, group_index, clamp_limit)


try:
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair.ge import attr
    from typing import Optional, Any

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
    print("[cann_ops_nn] swiglu_group_grad converter registered")
except Exception as e:
    print(f"[cann_ops_nn] swiglu_group_grad converter failed: {e}")
