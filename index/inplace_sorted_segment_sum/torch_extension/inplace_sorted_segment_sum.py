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


def _segment_axis(rank, dim):
    torch._check(rank >= 1, lambda: "source must have at least one dimension")
    if dim is None:
        return max(rank - 2, 0)
    torch._check(-rank <= dim < rank, lambda: "dim is out of range for source")
    return dim % rank


def _validate(self, source, segment_ids, dim):
    axis = _segment_axis(source.ndim, dim)
    torch._check(
        self.ndim == source.ndim, lambda: "self and source must have the same rank"
    )
    torch._check(
        self.dtype == source.dtype
        and self.dtype in (torch.float32, torch.float16, torch.bfloat16),
        lambda: "self and source must have matching float32, float16 or bfloat16 dtypes",
    )
    torch._check(self.is_contiguous(), lambda: "self must be contiguous")
    for i in range(source.ndim):
        if i != axis:
            torch._check(
                self.shape[i] == source.shape[i],
                lambda: "self and source must match along all non-segment axes",
            )
    torch._check(
        segment_ids.dtype in (torch.int32, torch.int64),
        lambda: "segment_ids must have dtype torch.int32 or torch.int64",
    )
    torch._check(
        self.device == source.device == segment_ids.device,
        lambda: "self, source and segment_ids must be on the same device",
    )
    torch._check(segment_ids.ndim == 1, lambda: "segment_ids must be a vector")
    torch._check(
        segment_ids.shape[0] == source.shape[axis],
        lambda: "segment_ids must have one element per source row",
    )
    num_segments = self.shape[axis]
    torch._check(
        num_segments <= 2**31 - 1, lambda: "the destination row count must fit in int32"
    )
    torch._check(
        source.shape[axis] <= 2**31 - 1,
        lambda: "the source row count must fit in int32",
    )
    torch._check(
        (num_segments != 0) | (source.shape[axis] == 0),
        lambda: "a nonempty segment axis requires at least one segment",
    )
    return axis


class InplaceSortedSegmentSumOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("sorted_segment_sum_")

    def sources(self):
        return [self.resolve_source("inplace_sorted_segment_sum.cpp")]

    def schema(self):
        return "sorted_segment_sum_(Tensor(a!) self, Tensor source, Tensor segment_ids, int? dim=None) -> Tensor(a!)"

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def sorted_segment_sum_meta(self, source, segment_ids, dim=None):
            _validate(self, source, segment_ids, dim)
            return self


builder = InplaceSortedSegmentSumOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _sorted_segment_sum_npu(self, source, segment_ids, dim=None):
    axis = _validate(self, source, segment_ids, dim)
    if source.numel() != 0:
        builder.load().inplace_sorted_segment_sum(self, source, segment_ids, axis)
    if torch.is_inference_mode_enabled():
        # Inference dispatch bypasses mark_dirty for ordinary tensors.
        torch.autograd.graph.increment_version(self)
    return self


class _SortedSegmentSumInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, source, segment_ids, dim):
        ctx.axis = _segment_axis(source.ndim, dim)
        ctx.save_for_backward(segment_ids)
        with torch._C._AutoDispatchBelowAutograd():
            result = torch.ops.cann_ops_nn.sorted_segment_sum_(
                self, source, segment_ids, dim
            )
        ctx.mark_dirty(self)
        return result

    @staticmethod
    def backward(ctx, grad):
        (segment_ids,) = ctx.saved_tensors
        source_grad = (
            grad.index_select(ctx.axis, segment_ids.long())
            if ctx.needs_input_grad[1]
            else None
        )
        return grad, source_grad, None, None


@impl(get_as_library(), builder.name, "AutogradPrivateUse1")
def _sorted_segment_sum_autograd(self, source, segment_ids, dim=None):
    if torch.is_grad_enabled() and self.requires_grad:
        base = self._base
        if self.is_leaf or (base is not None and base.is_leaf and base.requires_grad):
            raise RuntimeError(
                "sorted_segment_sum_ cannot update a leaf requiring grad or a view of one"
            )
    return _SortedSegmentSumInplace.apply(self, source, segment_ids, dim)


def sorted_segment_sum_(
    self: torch.Tensor,
    source: torch.Tensor,
    segment_ids: torch.Tensor,
    dim: int | None = None,
) -> torch.Tensor:
    """Accumulate FP32, FP16 or BF16 source slices by sorted segment ID into self and return self.

    The contiguous destination determines the number of segments. Segment IDs
    are a nondecreasing INT32 or INT64 vector in [0, self.size(dim)). The same
    IDs apply to every slice across the other axes. The segment axis defaults
    to the penultimate axis (axis 0 for vectors). Missing segments keep their
    original values. FP16 and BF16 inputs accumulate in FP32 before conversion
    back to the destination dtype. The destination must not overlap either input.
    """
    return torch.ops.cann_ops_nn.sorted_segment_sum_(self, source, segment_ids, dim)
