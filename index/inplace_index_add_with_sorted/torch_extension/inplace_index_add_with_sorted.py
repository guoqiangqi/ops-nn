# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class InplaceIndexAddWithSortedOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("inplace_index_add_with_sorted")

    def sources(self):
        return [self.resolve_source("inplace_index_add_with_sorted.cpp")]

    def schema(self) -> str:
        return (
            "inplace_index_add_with_sorted(Tensor(a!) self, int dim, "
            "Tensor index, Tensor source) -> Tensor(a!)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def inplace_index_add_with_sorted_meta(self, dim, index, source):
            return self


builder = InplaceIndexAddWithSortedOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _inplace_index_add_with_sorted(self, dim, index, source):
    return builder.load().inplace_index_add_with_sorted(self, dim, index, source)


class _InplaceIndexAddWithSorted(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, dim, index, source):
        ctx.save_for_backward(index)
        ctx.dim = dim
        ctx.mark_dirty(self)
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.cann_ops_nn.inplace_index_add_with_sorted(self, dim, index, source)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        source_grad = grad.index_select(ctx.dim, index.long()) if ctx.needs_input_grad[3] else None
        return grad, None, None, source_grad


@impl(get_as_library(), builder.name, "AutogradPrivateUse1")
def _inplace_index_add_with_sorted_autograd(self, dim, index, source):
    return _InplaceIndexAddWithSorted.apply(self, dim, index, source)


def inplace_index_add_with_sorted(
    self: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """Accumulate source rows in place using an already sorted index.

    On Ascend 950 this accepts contiguous ND FP32 tensors shaped
    (1, I, 768) and (1, N, 768), with (N, I) equal to (64, 16),
    (128, 32), or (2800, 200). The scatter axis is 1 (or -2).
    Index is a nondecreasing contiguous ND int32 or int64 vector of
    length N with values in [0, I). All inputs must be on the same NPU.
    Returns the updated input tensor self.
    """
    return torch.ops.cann_ops_nn.inplace_index_add_with_sorted(self, dim, index, source)
