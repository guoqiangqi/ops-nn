# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for FlatQuant

try:
    from typing import Optional

    import torch
    from torchair.ge import attr
    from torchair.ge._ge_graph import Tensor, TensorSpec
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

if _TORCHAIR_AVAILABLE:

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.flat_quant.default)
    def convert_flat_quant(
        x: Tensor,
        kronecker_p1: Tensor,
        kronecker_p2: Tensor,
        clip_ratio: float = 1.0,
        dst_type: int = 280,
        dst_type_max: float = 0.0,
        group_list: Optional[Tensor] = None,
        group_list_type: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        inputs = {"x": x, "kronecker_p1": kronecker_p1, "kronecker_p2": kronecker_p2}
        if group_list is not None:
            inputs["group_list"] = group_list

        return ge_op(
            op_type="FlatQuant",
            inputs=inputs,
            attrs={
                "clip_ratio": attr.Float(clip_ratio),
                "dst_type": attr.Int(dst_type),
                "dst_type_max": attr.Float(dst_type_max),
                "group_list_type": attr.Int(group_list_type),
            },
            outputs=["out", "quant_scale"],
            ir=IrDef("FlatQuant")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("kronecker_p1", "DT_FLOAT16, DT_BF16")
            .input("kronecker_p2", "DT_FLOAT16, DT_BF16")
            .optional_input("group_list", "DT_INT64")
            .attr("clip_ratio", attr.Float(1.0))
            .attr("dst_type", attr.Int(280))
            .attr("dst_type_max", attr.Float(0.0))
            .attr("group_list_type", attr.Int(0))
            .output("out", "DT_INT32, DT_INT4")
            .output("quant_scale", "DT_FLOAT"),
        )

else:

    def convert_flat_quant(*args, **kwargs):
        raise RuntimeError("FlatQuant graph converter: torchair is not available.")
