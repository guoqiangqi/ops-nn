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


_MAX_DIM_SIZE = (1 << 32) - 1


def _check_gemv_sigmoid_inputs(x: torch.Tensor, weight: torch.Tensor):
    torch._check(
        x.dim() == 2, lambda: f"x must be 2-dimensional [N, K], but got {x.dim()}"
    )
    torch._check(
        weight.dim() == 1,
        lambda: f"weight must be 1-dimensional [K], but got {weight.dim()}",
    )
    torch._check(
        x.dtype == torch.bfloat16,
        lambda: f"x must have bfloat16 dtype, but got {x.dtype}",
    )
    torch._check(
        weight.dtype == torch.bfloat16,
        lambda: f"weight must have bfloat16 dtype, but got {weight.dtype}",
    )
    torch._check(
        x.layout == torch.strided and weight.layout == torch.strided,
        lambda: "x and weight must have strided layout",
    )
    torch._check(
        x.device == weight.device,
        lambda: f"x and weight must be on the same device, but got {x.device} and {weight.device}",
    )
    torch._check(
        x.shape[1] == weight.shape[0],
        lambda: f"x and weight K dimensions must match, but got {x.shape[1]} and {weight.shape[0]}",
    )
    for dim in x.shape:
        torch._check(
            dim <= _MAX_DIM_SIZE,
            lambda: "x dimensions must not exceed UINT32_MAX",
        )


class GemvSigmoidOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("gemv_sigmoid")

    def sources(self) -> list:
        return [self.resolve_source("gemv_sigmoid.cpp")]

    def schema(self) -> str:
        return "gemv_sigmoid(Tensor x, Tensor weight) -> Tensor"

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def gemv_sigmoid_meta(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            _check_gemv_sigmoid_inputs(x, weight)
            return x.new_empty((x.shape[0],), dtype=torch.float32)


gemv_sigmoid_builder = GemvSigmoidOpBuilder()
gemv_sigmoid_builder._ensure_initialized()


@impl(get_as_library(), gemv_sigmoid_builder.name, "PrivateUse1")
def _gemv_sigmoid(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    op_module = gemv_sigmoid_builder.load()
    return op_module.gemv_sigmoid(x, weight)


def gemv_sigmoid(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute sigmoid(x @ weight) on Ascend 950 and Ascend 350.

    Args:
        x: BF16 tensor of shape [N, K] on NPU. Non-contiguous inputs are supported.
        weight: BF16 tensor of shape [K] on the same NPU as x.

    Returns:
        FP32 tensor of shape [N]. An empty K produces 0.5 for each output element;
        N == 0 produces an empty tensor. Dimensions must fit uint32, and a nonempty
        computation requires the full weight and staging buffers to fit in L1.
    """
    return torch.ops.cann_ops_nn.gemv_sigmoid(x, weight)
