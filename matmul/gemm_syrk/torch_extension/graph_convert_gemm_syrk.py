# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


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

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.gemm_syrk.default)
    def convert_gemm_syrk(
        a: Tensor,
        c: Tensor,
        alpha: Optional[torch.Scalar] = None,
        beta: Optional[torch.Scalar] = None,
        transpose_x: bool = False,
        fill_mode: str = "full",
        meta_outputs: TensorSpec = None,
    ):
        if fill_mode != "full":
            raise RuntimeError(
                f'fill_mode only supports "full" currently, but got "{fill_mode}"'
            )
        alpha_value = 1.0 if alpha is None else float(alpha)
        beta_value = 1.0 if beta is None else float(beta)

        # GemmSyrk carries the in-place c twice (same-name input and output
        # ports): the ge op consumes c and produces the updated c.
        return ge_op(
            op_type="GemmSyrk",
            inputs={"a": a, "c": c},
            attrs={
                "alpha": attr.Float(alpha_value),
                "beta": attr.Float(beta_value),
                "transpose_x": attr.Bool(transpose_x),
                "fill_mode": attr.Str(fill_mode),
            },
            outputs=["c"],
            ir=IrDef("GemmSyrk")
            .input("a", "DT_FLOAT16, DT_BF16")
            .input("c", "DT_FLOAT16, DT_BF16")
            .attr("alpha", attr.Float(1.0))
            .attr("beta", attr.Float(1.0))
            .attr("transpose_x", attr.Bool(False))
            .attr("fill_mode", attr.Str("full"))
            .output("c", "DT_FLOAT16, DT_BF16"),
        )

else:

    def convert_gemm_syrk(*args, **kwargs):
        raise RuntimeError("GemmSyrk graph converter: torchair is not available.")
