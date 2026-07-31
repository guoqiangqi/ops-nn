# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _check_tensor_contract(x1, x2, bias):
    torch._check(x1.dim() == 3, lambda: f"x1 must be 3-dimensional, but got {x1.dim()}-d")
    torch._check(x2.dim() == 3, lambda: f"x2 must be 3-dimensional, but got {x2.dim()}-d")
    torch._check(bias.dim() == 3, lambda: f"bias must be 3-dimensional, but got {bias.dim()}-d")
    torch._check(x1.dtype == torch.bfloat16, lambda: f"x1 dtype must be bfloat16, but got {x1.dtype}")
    torch._check(x2.dtype == torch.bfloat16, lambda: f"x2 dtype must be bfloat16, but got {x2.dtype}")
    torch._check(bias.dtype == torch.bfloat16, lambda: f"bias dtype must be bfloat16, but got {bias.dtype}")
    torch._check(x1.shape[0] > 0, lambda: "batch dimension must be greater than 0")
    torch._check(x1.shape[1] > 0, lambda: "M dimension must be greater than 0")
    torch._check(x1.shape[2] > 0, lambda: "K dimension must be greater than 0")
    torch._check(x2.shape[2] > 0, lambda: "N dimension must be greater than 0")
    torch._check(x1.shape[0] == x2.shape[0], lambda: "x1 and x2 batch dimensions must match")
    torch._check(x1.shape[2] == x2.shape[1], lambda: "x1 K dimension must match x2 K dimension")
    torch._check(bias.shape[0] == x1.shape[0], lambda: "bias batch dimension must match x1")
    torch._check(bias.shape[1] == x1.shape[1], lambda: "bias M dimension must match x1")
    torch._check(bias.shape[2] == x2.shape[2], lambda: "bias N dimension must match x2")


class MuonBmmScaleAddOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("muon_bmm_scale_add")

    def sources(self):
        return ["csrc/matmul/muon_bmm_scale_add.cpp"]

    def schema(self):
        return (
            "muon_bmm_scale_add(Tensor x1, Tensor x2, Tensor bias, "
            "float alpha=1.0, *, float beta=1.0) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def muon_bmm_scale_add_meta(x1, x2, bias, alpha=1.0, *, beta=1.0):
            _check_tensor_contract(x1, x2, bias)
            return x1.new_empty((x1.shape[0], x1.shape[1], x2.shape[2]))


builder = MuonBmmScaleAddOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def muon_bmm_scale_add(x1, x2, bias, alpha=1.0, *, beta=1.0):
    op_module = builder.load()
    return op_module.muon_bmm_scale_add(x1, x2, bias, alpha, beta)
