# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for Graph Mode (arch35 only)

try:
    import torch
    from torchair._ge_concrete_graph import ge_converter
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False

# Ascend950 (arch35)'s SoC version threshold. See torch_npu._inductor.config: Ascend950 = 260.
_ARCH35_SOC_VERSION = 260


def _is_arch35():
    try:
        from torch_npu.npu._backends import get_soc_version

        return get_soc_version() >= _ARCH35_SOC_VERSION
    except (ImportError, RuntimeError):
        return False


if _TORCHAIR_AVAILABLE:

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.avg_pool3_d_grad.default)
    def convert_avg_pool3_d_grad(
        grad_output,
        self,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override=None,
        meta_outputs=None,
    ):
        if not _is_arch35():
            raise RuntimeError(
                "avg_pool3_d_grad graph mode is only supported on arch35 (Ascend950)."
            )

        k_d = kernel_size[0]
        k_h = k_d if len(kernel_size) == 1 else kernel_size[1]
        k_w = k_d if len(kernel_size) == 1 else kernel_size[2]
        ksize = [k_d, k_h, k_w]

        s_d = k_d if len(stride) == 0 else stride[0]
        s_h = k_h if len(stride) == 0 else s_d if len(stride) == 1 else stride[1]
        s_w = k_w if len(stride) == 0 else s_d if len(stride) == 1 else stride[2]
        strides = [s_d, s_h, s_w]

        pad_d = padding[0]
        pad_h = pad_d if len(padding) == 1 else padding[1]
        pad_w = pad_d if len(padding) == 1 else padding[2]
        pads = [pad_d, pad_d, pad_h, pad_h, pad_w, pad_w]

        divisor_override_value = 0 if not divisor_override else divisor_override

        from torchair._ge_concrete_graph import ge_apis as ge

        output = ge.AvgPool3DGrad(
            ge.Shape(self),
            grad_output,
            ksize=ksize,
            strides=strides,
            pads=pads,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=divisor_override_value,
            data_format="NCDHW",
        )
        from torchair._ge_concrete_graph.utils import (
            specific_op_input_layout,
            specific_op_output_layout,
        )

        specific_op_input_layout(output, indices=[0, 1], layout="NCDHW")
        specific_op_output_layout(output, indices=0, layout="NCDHW")
        return output

else:

    def convert_avg_pool3_d_grad(*args, **kwargs):
        raise RuntimeError("avg_pool3_d_grad graph converter: torchair is not available.")