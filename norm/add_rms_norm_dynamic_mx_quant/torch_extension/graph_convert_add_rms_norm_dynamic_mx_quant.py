# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for AddRmsNormDynamicMxQuant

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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.add_rms_norm_dynamic_mx_quant.default)
    def convert_add_rms_norm_dynamic_mx_quant(
        x1: Tensor,
        x2: Tensor,
        gamma: Tensor,
        beta: Optional[Tensor] = None,
        x0: Optional[Tensor] = None,
        epsilon: float = 1e-6,
        scale_alg: int = 0,
        round_mode: str = "rint",
        dst_type: int = 40,
        output_rstd: bool = False,
        meta_outputs: TensorSpec = None,
    ):
        inputs = {"x1": x1, "x2": x2, "gamma": gamma}
        if beta is not None:
            inputs["beta"] = beta
        if x0 is not None:
            inputs["x0"] = x0

        return ge_op(
            op_type="AddRmsNormDynamicMxQuant",
            inputs=inputs,
            attrs={
                "epsilon": attr.Float(epsilon),
                "scale_alg": attr.Int(scale_alg),
                "round_mode": attr.String(round_mode),
                "dst_type": attr.Int(dst_type),
                "output_rstd": attr.Bool(False),  # Graph mode: always False
            },
            outputs=["y", "x", "mxscale", "rstd"],
            ir=IrDef("AddRmsNormDynamicMxQuant")
            .input("x1", "DT_FLOAT16, DT_BF16")
            .input("x2", "DT_FLOAT16, DT_BF16")
            .input("gamma", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .optional_input("beta", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .optional_input("x0", "DT_FLOAT16, DT_BF16")
            .attr("epsilon", attr.Float(1e-6))
            .attr("scale_alg", attr.Int(0))
            .attr("round_mode", attr.String("rint"))
            .attr("dst_type", attr.Int(40))
            .attr("output_rstd", attr.Bool(False))
            .output("y", "DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2")
            .output("x", "DT_FLOAT16, DT_BF16")
            .output("mxscale", "DT_FLOAT8_E8M0")
            .output("rstd", "DT_FLOAT"),
        )

else:

    def convert_add_rms_norm_dynamic_mx_quant(*args, **kwargs):
        raise RuntimeError(
            "AddRmsNormDynamicMxQuant graph converter: torchair is not available."
        )
