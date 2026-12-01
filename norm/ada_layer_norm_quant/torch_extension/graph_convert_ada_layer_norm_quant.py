# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for AdaLayerNormQuant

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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.ada_layer_norm_quant.default)
    def convert_ada_layer_norm_quant(
        x: Tensor,
        scale: Tensor,
        shift: Tensor,
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
        smooth_scales: Optional[Tensor] = None,
        epsilon: float = 1e-5,
        dst_type: int = 2,
        meta_outputs: TensorSpec = None,
    ):
        # IR 名称与 op_host/ada_layer_norm_quant_def.cpp 一致；IR 仅有 epsilon 属性，输出 dtype 由 out 的 IrDef 决定。
        inputs = {"x": x, "scale": scale, "shift": shift}
        if weight is not None:
            inputs["weight"] = weight
        if bias is not None:
            inputs["bias"] = bias
        if smooth_scales is not None:
            inputs["smooth_scales"] = smooth_scales

        return ge_op(
            op_type="AdaLayerNormQuant",
            inputs=inputs,
            attrs={"epsilon": attr.Float(epsilon)},
            outputs=["out", "quant_scale"],
            ir=IrDef("AdaLayerNormQuant")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("scale", "DT_FLOAT16, DT_BF16")
            .input("shift", "DT_FLOAT16, DT_BF16")
            .optional_input("weight", "DT_FLOAT16, DT_BF16")
            .optional_input("bias", "DT_FLOAT16, DT_BF16")
            .optional_input("smooth_scales", "DT_FLOAT16, DT_BF16")
            .attr("epsilon", attr.Float(1e-5))
            .output("out", "DT_INT8, DT_HIFLOAT8, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2")
            .output("quant_scale", "DT_FLOAT"),
        )

else:

    def convert_ada_layer_norm_quant(*args, **kwargs):
        raise RuntimeError(
            "AdaLayerNormQuant graph converter: torchair is not available."
        )
