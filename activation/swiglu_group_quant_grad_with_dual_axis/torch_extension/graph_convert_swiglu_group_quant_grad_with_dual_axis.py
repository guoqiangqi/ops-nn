# ------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ------------------------------------------------------------------------------
# GE converter for graph mode.

try:
    from typing import Optional

    import torch
    from torchair.ge import attr
    from torchair.ge._ge_graph import (
        DataType,
        Tensor,
        TensorSpec,
        _ge_dtype_to_ge_proto_dtype,
    )
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.compat_ir import IrDef, ge_op
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:

    @register_fx_node_ge_converter(
        torch.ops.cann_ops_nn.swiglu_group_dual_quant_backward.default
    )
    def convert_swiglu_group_dual_quant_backward(
        grad_y: Tensor,
        x: Tensor,
        *,
        weight: Optional[Tensor] = None,
        y_origin: Optional[Tensor] = None,
        group_index: Optional[Tensor] = None,
        clamp_limit: float = -1.0,
        dim: int = -1,
        alpha: float = 1.702,
        bias: float = 1.0,
        interleaved: bool = False,
        quant_mode: int = 1,
        dst_type: int = 36,
        block_size: int = 32,
        meta_outputs: TensorSpec = None,
    ):
        inputs = {"grad_y": grad_y, "x": x}
        if weight is not None:
            inputs["weight"] = weight
            inputs["y_origin"] = y_origin
        if group_index is not None:
            inputs["group_index"] = group_index

        outputs = list(
            ge_op(
                op_type="SwigluGroupQuantGradWithDualAxis",
                inputs=inputs,
                attrs={
                    "clamp_limit": attr.Float(clamp_limit),
                    "dim": attr.Int(dim),
                    "alpha": attr.Float(alpha),
                    "bias": attr.Float(bias),
                    "interleaved": attr.Bool(interleaved),
                    "quant_mode": attr.Int(quant_mode),
                    "dst_type": attr.Int(dst_type),
                    "block_size": attr.Int(block_size),
                },
                outputs=["y1", "mxscale1", "y2", "mxscale2", "grad_weight"],
                ir=IrDef("SwigluGroupQuantGradWithDualAxis")
                .input("grad_y", "DT_FLOAT16, DT_BF16")
                .input("x", "DT_FLOAT16, DT_BF16")
                .optional_input("weight", "DT_FLOAT")
                .optional_input("y_origin", "DT_FLOAT16, DT_BF16")
                .optional_input("group_index", "DT_INT64")
                .attr("clamp_limit", attr.Float(-1.0))
                .attr("dim", attr.Int(-1))
                .attr("alpha", attr.Float(1.702))
                .attr("bias", attr.Float(1.0))
                .attr("interleaved", attr.Bool(False))
                .attr("quant_mode", attr.Int(1))
                .attr("dst_type", attr.Int(36))
                .attr("block_size", attr.Int(32))
                .output("y1", "DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2")
                .output("mxscale1", "DT_FLOAT8_E8M0")
                .output("y2", "DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2")
                .output("mxscale2", "DT_FLOAT8_E8M0")
                .output("grad_weight", "DT_FLOAT"),
            )
        )

        specs = (
            meta_outputs
            if isinstance(meta_outputs, (list, tuple))
            else [meta_outputs]
        )
        for output, spec in zip(outputs, specs):
            if spec is not None:
                output.desc.dtype = _ge_dtype_to_ge_proto_dtype(spec.dtype)

        if group_index is None:
            return outputs[:4]
        if weight is None:
            outputs[4] = ge.Fill(
                [0], ge.Cast(0.0, dst_type=DataType.DT_FLOAT)
            )
        else:
            outputs[4].desc.dtype = _ge_dtype_to_ge_proto_dtype(
                DataType.DT_FLOAT
            )
        return outputs

else:

    def convert_swiglu_group_dual_quant_backward(*args, **kwargs):
        raise RuntimeError(
            "SwigluGroupQuantGradWithDualAxis graph converter: "
            "torchair is not available."
        )
