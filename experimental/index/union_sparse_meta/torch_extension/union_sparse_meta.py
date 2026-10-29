# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch
import torch_npu  # noqa: F401
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class UnionSparseMetaOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("union_sparse_meta_launch")

    def sources(self) -> list:
        return ["csrc/union_sparse_meta.cpp"]

    def schema(self) -> str:
        return (
            "union_sparse_meta_launch("
            "Tensor sparse_idx, Tensor sparse_count, Tensor cu_sqlen_q, Tensor cu_sqlen_kv, "
            "Tensor? seq_used_q=None, Tensor? seq_used_kv=None, "
            "int block_x=1, int block_y=8, int union_size=8, bool is_causal=True, "
            "int max_union_sparse_count=0, int num_q_union_groups=0, int max_logical_blocks=1"
            ") -> (Tensor union_sparse_idx, Tensor union_sparse_count, Tensor exact_mask)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def union_sparse_meta_launch_meta(
            sparse_idx: torch.Tensor,
            sparse_count: torch.Tensor,
            cu_sqlen_q: torch.Tensor,
            cu_sqlen_kv: torch.Tensor,
            seq_used_q: Optional[torch.Tensor] = None,
            seq_used_kv: Optional[torch.Tensor] = None,
            block_x: int = 1,
            block_y: int = 8,
            union_size: int = 8,
            is_causal: bool = True,
            max_union_sparse_count: int = 0,
            num_q_union_groups: int = 0,
            max_logical_blocks: int = 1,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del sparse_count, cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv
            del block_x, union_size, is_causal, max_logical_blocks
            torch._check(sparse_idx.dim() == 3, lambda: "sparse_idx must be rank 3")
            torch._check(block_y in (8, 16, 128), lambda: "block_y must be 8, 16, or 128")
            torch._check(
                max_union_sparse_count > 0,
                lambda: "max_union_sparse_count must be positive",
            )
            torch._check(max_union_sparse_count <= 9223372036854775807 // block_y,
                         lambda: "mask dimension exceeds int64 range")
            torch._check(
                num_q_union_groups >= 0,
                lambda: "num_q_union_groups must be nonnegative",
            )
            options = {"dtype": torch.int32, "device": "meta"}
            heads = sparse_idx.shape[0]
            return (
                torch.empty((heads, num_q_union_groups, max_union_sparse_count), **options),
                torch.empty((heads, num_q_union_groups), **options),
                torch.empty(
                    (heads, num_q_union_groups, max_union_sparse_count * block_y),
                    **options,
                ),
            )


union_sparse_meta_builder = UnionSparseMetaOpBuilder()
union_sparse_meta_builder._ensure_initialized()


@impl(get_as_library(), union_sparse_meta_builder.name, "PrivateUse1")
def union_sparse_meta_launch(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor,
    cu_sqlen_kv: torch.Tensor,
    seq_used_q: Optional[torch.Tensor] = None,
    seq_used_kv: Optional[torch.Tensor] = None,
    block_x: int = 1,
    block_y: int = 8,
    union_size: int = 8,
    is_causal: bool = True,
    max_union_sparse_count: int = 0,
    num_q_union_groups: int = 0,
    max_logical_blocks: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    op_module = union_sparse_meta_builder.load()
    return op_module.union_sparse_meta_launch(
        sparse_idx,
        sparse_count,
        cu_sqlen_q,
        cu_sqlen_kv,
        seq_used_q,
        seq_used_kv,
        block_x,
        block_y,
        union_size,
        is_causal,
        max_union_sparse_count,
        num_q_union_groups,
        max_logical_blocks,
    )


def _cpu_lengths(name: str, tensor: torch.Tensor) -> list[int]:
    torch._check(
        tensor.device.type == "cpu",
        lambda: f"{name} must be CPU-visible metadata",
    )
    torch._check(
        tensor.dtype in (torch.int32, torch.int64),
        lambda: f"{name} must be int32 or int64",
    )
    torch._check(tensor.dim() == 1, lambda: f"{name} must be rank 1")
    values = [int(v) for v in tensor.tolist()]
    torch._check(
        all(0 <= value <= 2147483647 for value in values),
        lambda: f"{name} values must fit nonnegative int32 metadata",
    )
    return values


def union_sparse_meta(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor,
    cu_sqlen_kv: torch.Tensor,
    seq_used_q: Optional[torch.Tensor] = None,
    seq_used_kv: Optional[torch.Tensor] = None,
    *,
    block_x: int = 1,
    block_y: int = 8,
    union_size: int = 8,
    is_causal: bool = True,
    max_union_sparse_count: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the logical union and token-wise query bitmask metadata."""
    torch._check(
        sparse_idx.device.type == "npu",
        lambda: "sparse_idx must be an NPU tensor",
    )
    torch._check(
        sparse_count.device == sparse_idx.device,
        lambda: "sparse_count device mismatch",
    )
    torch._check(
        sparse_idx.dtype == torch.int32 and sparse_count.dtype == torch.int32,
        lambda: "sparse_idx and sparse_count must be int32",
    )
    torch._check(sparse_idx.dim() == 3, lambda: "sparse_idx must be [H,T,K]")
    torch._check(
        sparse_count.shape == sparse_idx.shape[:2],
        lambda: "sparse_count must be [H,T]",
    )
    torch._check(block_x == 1, lambda: "block_x currently only supports 1")
    torch._check(block_y in (8, 16, 128), lambda: "block_y must be 8, 16, or 128")
    torch._check(
        union_size in (8, 16, 32),
        lambda: "union_size must be 8, 16, or 32",
    )
    torch._check(is_causal, lambda: "is_causal currently only supports True")
    torch._check(
        sparse_idx.shape[2] > 0,
        lambda: "sparse_idx top-k capacity must be positive",
    )

    q_offsets = _cpu_lengths("cu_sqlen_q", cu_sqlen_q)
    kv_offsets = _cpu_lengths("cu_sqlen_kv", cu_sqlen_kv)
    torch._check(
        len(q_offsets) == len(kv_offsets),
        lambda: "cu length vectors must have the same length",
    )
    torch._check(
        len(q_offsets) >= 1 and q_offsets[0] == 0 and kv_offsets[0] == 0,
        lambda: "cu length vectors must start at 0",
    )
    torch._check(
        all(b >= a for a, b in zip(q_offsets, q_offsets[1:])),
        lambda: "cu_sqlen_q must be nondecreasing",
    )
    torch._check(
        all(b >= a for a, b in zip(kv_offsets, kv_offsets[1:])),
        lambda: "cu_sqlen_kv must be nondecreasing",
    )
    batch = len(q_offsets) - 1
    torch._check(
        q_offsets[-1] == sparse_idx.shape[1],
        lambda: "cu_sqlen_q must cover T",
    )
    q_lens = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
    kv_lens = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
    q_capacity = list(q_lens)
    kv_capacity = list(kv_lens)

    if seq_used_q is not None:
        q_lens = _cpu_lengths("seq_used_q", seq_used_q)
        torch._check(
            len(q_lens) == batch,
            lambda: "seq_used_q must contain one length per batch",
        )
        torch._check(
            all(0 <= length <= capacity for length, capacity in zip(q_lens, q_capacity)),
            lambda: "seq_used_q must satisfy 0 <= seq_used_q[b] <= cu_sqlen_q capacity",
        )
    if seq_used_kv is not None:
        kv_lens = _cpu_lengths("seq_used_kv", seq_used_kv)
        torch._check(
            len(kv_lens) == batch,
            lambda: "seq_used_kv must contain one length per batch",
        )
        torch._check(
            all(0 <= length <= capacity for length, capacity in zip(kv_lens, kv_capacity)),
            lambda: "seq_used_kv must satisfy 0 <= seq_used_kv[b] <= cu_sqlen_kv capacity",
        )

    num_groups = sum((length + union_size - 1) // union_size for length in q_lens)
    max_logical_blocks = max(
        1,
        max(((length + block_y - 1) // block_y for length in kv_lens), default=0),
    )
    safe_capacity = min(union_size * sparse_idx.shape[2], max_logical_blocks)
    capacity = safe_capacity if max_union_sparse_count == 0 else max_union_sparse_count
    torch._check(capacity <= 9223372036854775807 // block_y,
                 lambda: "mask dimension exceeds int64 range")
    torch._check(
        capacity >= safe_capacity,
        lambda: (
            f"maxUnionSparseCount={capacity} is smaller than safe lower bound "
            f"{safe_capacity}"
        ),
    )

    def to_npu(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=sparse_idx.device, dtype=torch.int32).contiguous()

    npu_cu_q = to_npu(cu_sqlen_q)
    npu_cu_kv = to_npu(cu_sqlen_kv)
    npu_seq_q = to_npu(seq_used_q) if seq_used_q is not None else None
    npu_seq_kv = to_npu(seq_used_kv) if seq_used_kv is not None else None
    torch._check(len(q_lens) == batch, lambda: "unreachable batch mismatch")
    return torch.ops.cann_ops_nn.union_sparse_meta_launch(
        sparse_idx,
        sparse_count,
        npu_cu_q,
        npu_cu_kv,
        npu_seq_q,
        npu_seq_kv,
        block_x,
        block_y,
        union_size,
        is_causal,
        capacity,
        num_groups,
        max_logical_blocks,
    )
