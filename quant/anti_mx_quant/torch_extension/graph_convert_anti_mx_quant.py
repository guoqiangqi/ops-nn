# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional

try:
    import torch
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge import attr
    from torchair.ge._ge_graph import (
        DataType,
        Tensor,
        TensorSpec,
        torch_dtype_value_to_ge_proto_type,
        torch_dtype_value_to_ge_type,
    )
    from torchair._ge_concrete_graph.compat_ir import IrDef, ge_op
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:

    def AntiMxQuant(
        x: Tensor,
        mxscale: Tensor,
        *,
        axis: int = -1,
        dst_type: int = 27,
    ):
        """GE AntiMxQuant wrapper matching quant/anti_mx_quant/op_graph/anti_mx_quant_proto.h."""
        return ge_op(
            op_type="AntiMxQuant",
            inputs={"x": x, "mxscale": mxscale},
            attrs={"axis": attr.Int(axis), "dst_type": attr.Int(dst_type)},
            outputs=["y"],
            ir=IrDef("AntiMxQuant")
            .input("x", "DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN")
            .input("mxscale", "DT_FLOAT8_E8M0")
            .attr("axis", attr.Int(-1))
            .attr("dst_type", attr.Int(27))
            .output("y", "DT_FLOAT16, DT_BF16, DT_FLOAT"),
        )

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.anti_mx_quant.default)
    def convert_anti_mx_quant(
        x: Tensor,
        mxscale: Tensor,
        *,
        axis: Optional[int] = -1,
        dst_type: Optional[int] = 15,
        src_type: Optional[int] = 292,
        meta_outputs: TensorSpec = None,
    ):
        axis_value = -1 if axis is None else axis
        dst_type_value = 15 if dst_type is None else dst_type
        src_type_value = 296 if src_type is None else src_type
        dst_type_value = {256: 6, 257: 5, 283: 15}.get(dst_type_value, dst_type_value)

        ge_dst_type = torch_dtype_value_to_ge_type(dst_type_value)
        ge_src_type = torch_dtype_value_to_ge_type(src_type_value)
        if ge_dst_type not in (DataType.DT_FLOAT16, DataType.DT_FLOAT, DataType.DT_BF16):
            raise RuntimeError(
                "Parameter dst_type only supports torch.float16, torch.float32, torch.bfloat16, got "
                + str(dst_type_value)
            )
        if x.rank < 1 or x.rank > 7:
            raise RuntimeError(f"Input x dimNum should be between 1 and 7, got {x.rank}")
        if mxscale.rank < 2 or mxscale.rank > 8:
            raise RuntimeError(f"Input mxscale dimNum should be between 2 and 8, got {mxscale.rank}")
        if axis_value < -x.rank or axis_value >= x.rank:
            raise RuntimeError("Parameter axis is out of x dimension range, got " + str(axis_value))

        if x.dtype == DataType.DT_UINT8:
            if src_type_value not in (296, 297):
                raise RuntimeError(
                    "torch.ops.cann_ops_nn.anti_mx_quant: when x is uint8, src_type must be float4"
                )
            dim_num = x.rank
            bit_shape = [1] * (dim_num - 1) + [2]
            const = ge.Const(bit_shape)
            x_shape_float8 = ge.Shape(x)
            x_shape_float4 = ge.Mul(x_shape_float8, const)
            x = ge.Bitcast(x, type=ge_src_type)
            x = ge.Reshape(x, x_shape_float4)
        elif src_type_value not in (23, 24, 291, 292):
            raise RuntimeError("For non-uint8 x, src_type must be float8")
        elif x.dtype != ge_src_type:
            raise RuntimeError("src_type should be match to x dtype")

        if mxscale.dtype == DataType.DT_UINT8:
            mxscale = ge.Bitcast(mxscale, type=DataType.DT_FLOAT8_E8M0)
        elif mxscale.dtype != DataType.DT_FLOAT8_E8M0:
            raise RuntimeError("mxscale dtype must be uint8 or float8_e8m0fnu")

        y = AntiMxQuant(x, mxscale, axis=axis_value, dst_type=ge_dst_type)
        y.desc.dtype = torch_dtype_value_to_ge_proto_type(dst_type_value)
        return y

else:

    def convert_anti_mx_quant(*args, **kwargs):
        raise RuntimeError("AntiMxQuant graph converter: torchair is not available.")
