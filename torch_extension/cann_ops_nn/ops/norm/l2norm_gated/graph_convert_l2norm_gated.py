# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for Graph Mode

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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.l2norm_gated.default)
    def convert_l2norm_gated(
        x: Tensor,
        weight: Tensor,
        *,
        bias: Optional[Tensor] = None,
        z: Optional[Tensor] = None,
        eps: float = 1e-6,
        group_size: int = -1,
        norm_before_gate: bool = False,
        is_rms_norm: bool = True,
        meta_outputs: TensorSpec = None,
    ):
        inputs = {"x": x, "weight": weight}
        if bias is not None:
            inputs["bias"] = bias
        if z is not None:
            inputs["z"] = z

        return ge_op(
            op_type="L2normGated",
            inputs=inputs,
            attrs={
                "eps": attr.Float(eps),
                "group_size": attr.Int(group_size),
                "norm_before_gate": attr.Bool(norm_before_gate),
                "is_rms_norm": attr.Bool(is_rms_norm),
            },
            outputs=["y"],
            ir=IrDef("L2normGated")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("weight", "DT_FLOAT16, DT_BF16")
            .optional_input("bias", "DT_FLOAT16, DT_BF16")
            .optional_input("z", "DT_FLOAT16, DT_BF16")
            .attr("eps", attr.Float(1e-6))
            .attr("group_size", attr.Int(-1))
            .attr("norm_before_gate", attr.Bool(False))
            .attr("is_rms_norm", attr.Bool(True))
            .output("y", "DT_FLOAT16, DT_BF16"),
        )
else:

    def convert_l2norm_gated(*args, **kwargs):
        raise RuntimeError("L2normGated graph converter: torchair is not available.")
