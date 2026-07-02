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
    import torchair
    from torch.library import impl
    from torchair.ge._ge_graph import Tensor, TensorSpec
    from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
    from torchair._ge_concrete_graph.supported_declaration import Support
    from typing import Any, Dict, List, Tuple, Union, Callable, Optional
    from torchair._ge_concrete_graph.ge_ir_pb2 import GraphDef, OpDef, TensorDescriptor, TensorDef
    from torchair.ge._ge_graph import get_default_ge_graph, next_unique_name
    from torchair.ge._ge_graph import auto_convert_to_tensor
    from torchair.ge._ge_graph import Tensor, TensorSpec, DataType, TensorType
    from torchair.ge._ge_graph import compat_as_bytes, compat_as_bytes_list
    from torchair.ge._ge_graph import trans_to_list_list_int, trans_to_list_list_float
    from torchair.ge._ge_graph import get_invalid_desc
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair.ge import attr
    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

if _TORCHAIR_AVAILABLE:
    def MatMulV3(x1: Tensor, x2: Tensor, *, cube_math_type: int = 0):
        """REG_OP(MatMulV3)\n
        .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))\n
        .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))\n
        .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))\n
        .ATTR(cube_math_type, Int, 0)\n
        """
        inputs = {
            "x1": x1,
            "x2": x2,
        }

        attrs = {
            "cube_math_type": attr.Int(cube_math_type),
        }

        outputs = [
            "y",
        ]

        return ge_op(
            op_type="MatMulV3",
            inputs=inputs,
            attrs=attrs,
            outputs=outputs,
            ir=IrDef("MatMulV3") \
            .input("x1", "DT_FLOAT16, DT_BF16, DT_FLOAT") \
            .input("x2", "DT_FLOAT16, DT_BF16, DT_FLOAT") \
            .attr("cube_math_type", attr.Int(0)) \
            .output("y", "DT_FLOAT16, DT_BF16, DT_FLOAT")
        )

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.mat_mul_v3.default)
    def convert_mat_mul_v3(
        self: Tensor,
        mat2: Tensor,
        cubeMathType: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        return MatMulV3(x1=self, x2=mat2, cube_math_type=cubeMathType)
