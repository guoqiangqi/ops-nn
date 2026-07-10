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
from torch.library import Library, impl


_meta_lib = Library("ascend_ops_nn", "IMPL", "Meta")


@impl(_meta_lib, "swiglu_group_backward")
def swiglu_group_backward_meta(grad_y, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=0.0):
    if grad_y.dim() != 2:
        raise RuntimeError("grad_y must be 2D")
    if x.dim() != 2:
        raise RuntimeError("x must be 2D")
    if x.shape[0] != grad_y.shape[0]:
        raise RuntimeError("x.shape[0] must equal grad_y.shape[0]")
    if x.shape[1] != grad_y.shape[1] * 2:
        raise RuntimeError("x.shape[1] must equal 2 * grad_y.shape[1]")
    if weight is not None:
        if weight.dim() != 2:
            raise RuntimeError("weight must be 2D")
        if weight.shape[0] != grad_y.shape[0] or weight.shape[1] != 1:
            raise RuntimeError("weight shape must be [grad_y.shape[0], 1]")
        grad_weight = torch.empty_like(weight, dtype=torch.float32)
    else:
        grad_weight = torch.empty((0,), device=grad_y.device, dtype=torch.float32)
    return torch.empty_like(x), grad_weight


try:
    import torchair
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair.ge._ge_graph import Tensor
    from torchair.ge import attr

    @register_fx_node_ge_converter(torch.ops.ascend_ops_nn.swiglu_group_backward.default)
    def convert_swiglu_group_backward(
        grad_y: Tensor,
        x: Tensor,
        *,
        weight: Tensor = None,
        y_origin: Tensor = None,
        group_index: Tensor = None,
        clamp_limit: float = 0.0,
        meta_outputs=None,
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
            outputs=["grad_x", "grad_weight"],
        )
except BaseException:
    pass
