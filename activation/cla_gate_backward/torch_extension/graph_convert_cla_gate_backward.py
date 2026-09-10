# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for Graph Mode

try:
    import torch
    from torchair.ge import attr
    from torchair.ge._ge_graph import Tensor, TensorSpec
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:

    @register_fx_node_ge_converter(
        torch.ops.cann_ops_nn.cla_gate_backward.default
    )
    def convert_cla_gate_backward(
        grad_merged: Tensor,
        global_out: Tensor,
        local_out: Tensor,
        global_gate_logits: Tensor,
        local_gate_logits: Tensor,
        layout: str = "TND",
        meta_outputs: TensorSpec = None,
    ):
        d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits = ge_op(
            op_type="ClaGateBackward",
            inputs={
                "grad_merged": grad_merged,
                "global_out": global_out,
                "local_out": local_out,
                "global_gate_logits": global_gate_logits,
                "local_gate_logits": local_gate_logits,
            },
            attrs={"layout": attr.Str(layout)},
            outputs=[
                "d_global_out",
                "d_local_out",
                "d_global_gate_logits",
                "d_local_gate_logits",
            ],
            ir=IrDef("ClaGateBackward")
            .input("grad_merged", "DT_FLOAT16, DT_BF16")
            .input("global_out", "DT_FLOAT16, DT_BF16")
            .input("local_out", "DT_FLOAT16, DT_BF16")
            .input("global_gate_logits", "DT_FLOAT16, DT_BF16")
            .input("local_gate_logits", "DT_FLOAT16, DT_BF16")
            .output("d_global_out", "DT_FLOAT16, DT_BF16")
            .output("d_local_out", "DT_FLOAT16, DT_BF16")
            .output("d_global_gate_logits", "DT_FLOAT16, DT_BF16")
            .output("d_local_gate_logits", "DT_FLOAT16, DT_BF16")
            .attr("layout", attr.Str("TND")),
        )

        return d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits

else:

    def convert_cla_gate_backward(*args, **kwargs):
        raise RuntimeError(
            "ClaGateBackward graph converter: torchair is not available."
        )
