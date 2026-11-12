# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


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

# 整行chunk上限（EPR），与 csrc/meta 的防呆约束一致
MAX_EPR = 3072

if _TORCHAIR_AVAILABLE:

    def GroupedSituMxQuant(
        x: Tensor,
        expert_tokens: Tensor = None,
        weight: Tensor = None,
        *,
        beta: float = 1.0,
        alpha: float = 1.0,
        high_precision: bool = False,
    ):
        """
        GroupedSituMxQuant 的 GE op 封装，REG_OP 的 IR 定义如下（独立移植自
        cann-recipes-infer GroupedSituMxQuant；非合并版，无 dst_type/axis/round_mode）：

        REG_OP(GroupedSituMxQuant)
            .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
            .OPTIONAL_INPUT(expert_tokens, TensorType({DT_INT64}))
            .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
            .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN}))
            .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
            .ATTR(beta, Float, 1.0f)
            .ATTR(alpha, Float, 1.0f)
            .ATTR(high_precision, Bool, false)
            .OP_END_FACTORY_REG(GroupedSituMxQuant)
        """
        inputs = {"x": x}
        if expert_tokens is not None:
            inputs["expert_tokens"] = expert_tokens
        if weight is not None:
            inputs["weight"] = weight
        return ge_op(
            op_type="GroupedSituMxQuant",
            inputs=inputs,
            attrs={
                "beta": attr.Float(beta),
                "alpha": attr.Float(alpha),
                "high_precision": attr.Bool(high_precision),
            },
            outputs=["y", "mxscale"],
            ir=IrDef("GroupedSituMxQuant")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("expert_tokens", "DT_INT64")
            .attr("beta", attr.Float(1.0))
            .attr("alpha", attr.Float(1.0))
            .attr("high_precision", attr.Bool(False))
            .output("y", "DT_FLOAT8_E4M3FN")
            .output("mxscale", "DT_FLOAT8_E8M0"),
        )

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.grouped_situ_mx_quant.default)
    def convert_grouped_situ_mx_quant(
        x: Tensor,
        expert_tokens: Tensor = None,
        weight: Tensor = None,
        *,
        beta: float = 1.0,
        alpha: float = 1.0,
        high_precision: bool = False,
        meta_outputs: TensorSpec = None,
    ):
        """grouped_situ_mx_quant 图模式 Converter，参数顺序与 schema 一致。"""
        return GroupedSituMxQuant(
            x,
            expert_tokens,
            weight,
            beta=beta,
            alpha=alpha,
            high_precision=high_precision,
        )

else:

    def convert_grouped_situ_mx_quant(*args, **kwargs):
        raise RuntimeError(
            "GroupedSituMxQuant graph converter: torchair is not available."
        )
