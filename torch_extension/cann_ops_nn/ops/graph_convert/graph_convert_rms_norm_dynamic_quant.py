# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for RmsNormDynamicQuant

try:
    import torch
    import torchair
    from torchair.ge._ge_graph import Tensor, TensorSpec
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op, IrDef
    from torchair.ge import attr
    from typing import Optional
    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

if _TORCHAIR_AVAILABLE:
    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.rms_norm_dynamic_quant.default)
    def convert_rms_norm_dynamic_quant(
        x: Tensor,
        gamma: Tensor,
        smooth_scales: Optional[Tensor] = None,
        beta: Optional[Tensor] = None,
        epsilon: float = 1e-6,
        dst_type: int = 2,
        scale_alg: int = 0,
        round_mode: str = "rint",
        output_rstd: bool = False,
        meta_outputs: TensorSpec = None,
    ):
        if dst_type == 2:
            inputs = {"x": x, "gamma": gamma}
            if smooth_scales is not None:
                inputs["smooth_scales"] = smooth_scales
            if beta is not None:
                inputs["beta"] = beta

            y_ge, scale_ge = ge_op(
                op_type="RmsNormDynamicQuant",
                inputs=inputs,
                attrs={
                    "epsilon": attr.Float(epsilon),
                    "dst_type": attr.Int(dst_type),
                },
                outputs=["y", "scale"],
                ir=IrDef("RmsNormDynamicQuant")
                .input("x", "DT_FLOAT16, DT_BF16")
                .input("gamma", "DT_FLOAT16, DT_BF16")
                .optional_input("smooth_scales", "DT_FLOAT16, DT_BF16")
                .optional_input("beta", "DT_FLOAT16, DT_BF16")
                .attr("epsilon", attr.Float(1e-6))
                .attr("dst_type", attr.Int(2))
                .output("y", "DT_INT8")
                .output("scale", "DT_FLOAT")
            )
            # scale_ge 复用给 rstd 占位，补齐 schema 的 3 输出
            return y_ge, scale_ge, scale_ge

        # ==== MX 路径 ====
        # dst_type=35/36/40/41 走 GE 算子 RmsNormDynamicMxQuant
        inputs_mx = {"x": x, "gamma": gamma}
        if beta is not None:
            inputs_mx["beta"] = beta

        y_ge, mxscale_ge, rstd_ge = ge_op(
            op_type="RmsNormDynamicMxQuant",
            inputs=inputs_mx,
            attrs={
                "epsilon": attr.Float(epsilon),
                "dst_type": attr.Int(dst_type),
                "scale_alg": attr.Int(scale_alg),
                "round_mode": attr.String(round_mode),
                "output_rstd": attr.Bool(output_rstd),
            },
            outputs=["y", "mxscale", "rstd"],
            ir=IrDef("RmsNormDynamicMxQuant")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("gamma", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .optional_input("beta", "DT_FLOAT16, DT_BF16, DT_FLOAT")
            .attr("epsilon", attr.Float(1e-6))
            .attr("dst_type", attr.Int(40))
            .attr("scale_alg", attr.Int(0))
            .attr("round_mode", attr.String("rint"))
            .attr("output_rstd", attr.Bool(False))
            .output("y", "DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2")
            .output("mxscale", "DT_FLOAT8_E8M0")
            .output("rstd", "DT_FLOAT")
        )
        # mxscale → schema[1]=scale, 语义对齐
        return y_ge, mxscale_ge, rstd_ge

else:
    def convert_rms_norm_dynamic_quant(*args, **kwargs):
        raise RuntimeError(
            "RmsNormDynamicQuant graph converter: torchair is not available."
        )
