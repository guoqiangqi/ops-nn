# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import torch
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _check(input, target):
    torch._check(input.dim() == 2)
    torch._check(target.dim() == 1)
    torch._check(input.shape[0] == target.shape[0])
    torch._check(input.shape[1] > 0 or input.shape[0] == 0)
    torch._check(input.dtype in (torch.float16, torch.bfloat16, torch.float32))
    torch._check(target.dtype in (torch.int32, torch.int64))


class CrossEntropyLossGradV2OpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("cross_entropy_loss_grad_v2")

    def sources(self):
        return [self.resolve_source("cross_entropy_loss_grad_v2.cpp")]

    def schema(self):
        return [
            "cross_entropy_loss_grad_v2(Tensor input, Tensor target, Tensor grad_loss, Tensor lse, *, int ignore_index=-100) -> Tensor",
            "cross_entropy_loss_grad_v2_out(Tensor input, Tensor target, Tensor grad_loss, Tensor lse, Tensor(a!) output, *, int ignore_index=-100) -> ()",
        ]

    def register_meta(self):
        @impl(get_as_library(), "cross_entropy_loss_grad_v2", "Meta")
        def meta(input, target, grad_loss, lse, *, ignore_index=-100):
            _check(input, target)
            for vector in (grad_loss, lse):
                torch._check(vector.dim() == 1)
                torch._check(vector.shape[0] == input.shape[0])
                torch._check(vector.dtype == torch.float32)
            return torch.empty_like(input)

        @impl(get_as_library(), "cross_entropy_loss_grad_v2_out", "Meta")
        def meta_out(input, target, grad_loss, lse, output, *, ignore_index=-100):
            _check(input, target)


builder = CrossEntropyLossGradV2OpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), "cross_entropy_loss_grad_v2", "PrivateUse1")
def _impl(input, target, grad_loss, lse, *, ignore_index=-100):
    return builder.load().cross_entropy_loss_grad_v2(
        input, target, grad_loss, lse, ignore_index
    )


@impl(get_as_library(), "cross_entropy_loss_grad_v2_out", "PrivateUse1")
def _out_impl(input, target, grad_loss, lse, output, *, ignore_index=-100):
    builder.load().cross_entropy_loss_grad_v2_out(
        input, target, grad_loss, lse, output, ignore_index
    )


def cross_entropy_loss_grad_v2(input, target, grad_loss, lse, *, ignore_index=-100):
    """Explicit CE backward; no automatic logits retention or recomputation."""
    return torch.ops.cann_ops_nn.cross_entropy_loss_grad_v2(
        input, target, grad_loss, lse, ignore_index=ignore_index
    )


def cross_entropy_loss_grad_v2_out(
    input, target, grad_loss, lse, output, *, ignore_index=-100
):
    torch.ops.cann_ops_nn.cross_entropy_loss_grad_v2_out(
        input, target, grad_loss, lse, output, ignore_index=ignore_index
    )
