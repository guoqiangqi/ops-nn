# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for LayerNormQuant

try:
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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.layer_norm_quant.default)
    def convert_layer_norm_quant(
        x: Tensor,
        gamma: Tensor,
        beta: Tensor,
        scale: Tensor,
        zero_points: Tensor,
        epsilon: float = 1e-5,
        quant_mode: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        # IR 名称与 op_host/layer_norm_quant_def.cpp 一致：可选输入名为 offset，属性为 proto snake_case。
        return ge_op(
            op_type="LayerNormQuant",
            inputs={
                "x": x,
                "gamma": gamma,
                "beta": beta,
                "scale": scale,
                "offset": zero_points,
            },
            attrs={
                "epsilon": attr.Float(epsilon),
                "quant_mode": attr.Int(quant_mode),
            },
            outputs=["result", "scale_out"],
            ir=IrDef("LayerNormQuant")
            .input("x", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .input("gamma", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .input("beta", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .input("scale", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .optional_input("offset", "DT_INT8")
            .attr("epsilon", attr.Float(1e-5))
            .attr("quant_mode", attr.Int(0))
            .output("result", "DT_INT8")
            .output("scale_out", "DT_FLOAT"),
        )

else:

    def convert_layer_norm_quant(*args, **kwargs):
        raise RuntimeError("LayerNormQuant graph converter: torchair is not available.")
