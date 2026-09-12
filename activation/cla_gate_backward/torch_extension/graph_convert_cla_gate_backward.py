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
        global_attn: Tensor,
        local_attn: Tensor,
        global_gate_logits: Tensor,
        local_gate_logits: Tensor,
        input_attn_layout: str = "TND",
        meta_outputs: TensorSpec = None,
    ):
        grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out = ge_op(
            op_type="ClaGateBackward",
            inputs={
                "grad_merged": grad_merged,
                "global_attn": global_attn,
                "local_attn": local_attn,
                "global_gate_logits": global_gate_logits,
                "local_gate_logits": local_gate_logits,
            },
            attrs={"input_attn_layout": attr.Str(input_attn_layout)},
            outputs=[
                "grad_global_attn_out",
                "grad_local_attn_out",
                "grad_global_gate_logits_out",
                "grad_local_gate_logits_out",
            ],
            ir=IrDef("ClaGateBackward")
            .input("grad_merged", "DT_FLOAT16, DT_BF16")
            .input("global_attn", "DT_FLOAT16, DT_BF16")
            .input("local_attn", "DT_FLOAT16, DT_BF16")
            .input("global_gate_logits", "DT_FLOAT16, DT_BF16")
            .input("local_gate_logits", "DT_FLOAT16, DT_BF16")
            .output("grad_global_attn_out", "DT_FLOAT16, DT_BF16")
            .output("grad_local_attn_out", "DT_FLOAT16, DT_BF16")
            .output("grad_global_gate_logits_out", "DT_FLOAT16, DT_BF16")
            .output("grad_local_gate_logits_out", "DT_FLOAT16, DT_BF16")
            .attr("input_attn_layout", attr.Str("TND")),
        )

        return grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out

else:

    def convert_cla_gate_backward(*args, **kwargs):
        raise RuntimeError(
            "ClaGateBackward graph converter: torchair is not available."
        )
