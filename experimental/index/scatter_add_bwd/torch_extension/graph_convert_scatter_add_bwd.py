#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


try:
    import torch
    from torchair._ge_concrete_graph.compat_ir import IrDef, ge_op
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )
    from torchair.ge._ge_graph import Tensor

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:

    @register_fx_node_ge_converter(torch.ops.cann_ops_nn.scatter_add_bwd.default)
    def convert_scatter_add_bwd(
        y_grad: Tensor,
        x: Tensor,
        s: Tensor,
        indices: Tensor,
        meta_outputs=None,
    ):
        return ge_op(
            op_type="ScatterAddBwd",
            inputs={"y_grad": y_grad, "x": x, "s": s, "indices": indices},
            attrs={},
            outputs=["x_grad", "s_grad"],
            ir=IrDef("ScatterAddBwd")
            .input("y_grad", "DT_FLOAT16, DT_BF16")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("s", "DT_FLOAT16, DT_BF16")
            .input("indices", "DT_INT32")
            .output("x_grad", "DT_FLOAT16, DT_BF16")
            .output("s_grad", "DT_FLOAT16, DT_BF16"),
        )

else:

    def convert_scatter_add_bwd(*args, **kwargs):
        raise RuntimeError("ScatterAddBwd graph converter: torchair is not available.")
