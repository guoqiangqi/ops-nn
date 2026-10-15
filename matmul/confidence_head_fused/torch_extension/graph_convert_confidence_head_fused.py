# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# FP32 conversion of INT32_MAX rounds to 2**31.
_CLAMP_LIMIT = float(1 << 31)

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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.confidence_head_fused.default)
    def convert_confidence_head_fused(
        hidden: Tensor,
        weight: Tensor,
        *,
        markov_emb: Optional[Tensor] = None,
        temperature: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
        clamp_low: Optional[float] = None,
        clamp_high: Optional[float] = None,
        meta_outputs: TensorSpec = None,
    ):
        inputs = {"hidden": hidden, "weight": weight}
        for name, tensor in (
            ("markov_emb", markov_emb),
            ("temperature", temperature),
            ("bias", bias),
        ):
            if tensor is not None:
                inputs[name] = tensor
        return ge_op(
            op_type="ConfidenceHeadFused",
            inputs=inputs,
            attrs={
                "clamp_low": attr.Float(
                    -_CLAMP_LIMIT if clamp_low is None else float(clamp_low)
                ),
                "clamp_high": attr.Float(
                    _CLAMP_LIMIT if clamp_high is None else float(clamp_high)
                ),
            },
            outputs=["out"],
            ir=IrDef("ConfidenceHeadFused")
            .input("hidden", "DT_FLOAT16, DT_BF16")
            .input("weight", "DT_FLOAT16, DT_BF16")
            .optional_input("markov_emb", "DT_FLOAT16, DT_BF16")
            .optional_input("temperature", "DT_FLOAT")
            .optional_input("bias", "DT_FLOAT")
            .attr("clamp_low", attr.Float(-_CLAMP_LIMIT))
            .attr("clamp_high", attr.Float(_CLAMP_LIMIT))
            .output("out", "DT_FLOAT"),
        )

else:

    def convert_confidence_head_fused(*args, **kwargs):
        raise RuntimeError(
            "ConfidenceHeadFused graph converter: torchair is not available."
        )
