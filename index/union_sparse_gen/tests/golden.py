# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Clean-room CPU reference for UnionSparseGen Sheet2 semantics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class UnionSparseGenReference:
    union_sparse_idx: torch.Tensor
    union_sparse_count: torch.Tensor
    exact_mask: torch.Tensor


def _lengths(name: str, value: torch.Tensor) -> list[int]:
    if (
        value.device.type != "cpu"
        or value.dtype not in (torch.int32, torch.int64)
        or value.dim() != 1
    ):
        raise ValueError(f"{name} must be a rank-1 int32/int64 CPU tensor")
    return [int(v) for v in value.tolist()]


def _reference_lengths(total_q, cu_q, cu_kv, used_q, used_kv):
    if cu_q is None:
        if used_q is None or used_kv is None:
            raise ValueError("fixed slots require seq_used_q and seq_used_kv")
        q_lens = _lengths("seq_used_q", used_q)
        kv_lens = _lengths("seq_used_kv", used_kv)
        batch = len(q_lens)
        if (
            len(kv_lens) != batch
            or (batch == 0 and total_q != 0)
            or (batch and total_q % batch)
        ):
            raise ValueError("fixed slots require matching batch and T divisible by B")
        slot = total_q // batch if batch else 0
        if any(n < 0 or n > slot for n in q_lens) or any(n < 0 for n in kv_lens):
            raise ValueError(
                "seq_used lengths exceed fixed slot capacity or are negative"
            )
        if cu_kv is not None:
            # Compatibility input: validate its descriptor, never read contents.
            if (
                cu_kv.device.type != "cpu"
                or cu_kv.dtype not in (torch.int32, torch.int64)
                or cu_kv.dim() != 1
                or cu_kv.numel() != batch + 1
            ):
                raise ValueError("cu_sqlen_kv must have matching batch geometry")
        return [b * slot for b in range(batch + 1)], q_lens, kv_lens
    q_offsets = _lengths("cu_sqlen_q", cu_q)
    if not q_offsets or q_offsets[0] != 0 or q_offsets[-1] != total_q:
        raise ValueError("cu_sqlen_q must start at 0 and cover T")
    q_capacity = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
    if any(n < 0 for n in q_capacity):
        raise ValueError("Q prefix must be nondecreasing")
    batch = len(q_capacity)
    q_lens = q_capacity if used_q is None else _lengths("seq_used_q", used_q)
    if len(q_lens) != batch or any(n < 0 or n > c for n, c in zip(q_lens, q_capacity)):
        raise ValueError("seq_used_q must be within cu_sqlen_q capacity")
    if cu_kv is None:
        if used_kv is None:
            raise ValueError("cu_sqlen_kv or seq_used_kv is required")
        kv_lens = _lengths("seq_used_kv", used_kv)
        if len(kv_lens) != batch or any(n < 0 for n in kv_lens):
            raise ValueError("seq_used_kv must match batch with nonnegative lengths")
    else:
        kv_offsets = _lengths("cu_sqlen_kv", cu_kv)
        if len(kv_offsets) != batch + 1 or kv_offsets[0] != 0:
            raise ValueError("cu length vectors must start at 0 and have equal length")
        capacity = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
        if any(n < 0 for n in capacity):
            raise ValueError("KV prefix must be nondecreasing")
        kv_lens = capacity if used_kv is None else _lengths("seq_used_kv", used_kv)
        if len(kv_lens) != batch or any(
            n < 0 or n > c for n, c in zip(kv_lens, capacity)
        ):
            raise ValueError("seq_used_kv must be within cu_sqlen_kv capacity")
    return q_offsets, q_lens, kv_lens


def build_union_sparse_gen(
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor | None = None,
    cu_sqlen_kv: torch.Tensor | None = None,
    *,
    seq_used_q: torch.Tensor | None = None,
    seq_used_kv: torch.Tensor | None = None,
    block_shape: tuple[int, int] = (1, 128),
    union_size: int = 8,
    mask_type: int = 0,
    max_q_seqlen: int = -1,
    max_kv_seqlen: int = -1,
    layout_sparse_pattern: int = 4,
    is_input_idx_sorted: bool = True,
    residual_block_mode: int = 0,
) -> UnionSparseGenReference:
    if (
        sparse_block_idx.dim() != 3
        or sparse_block_count.shape != sparse_block_idx.shape[:2]
    ):
        raise ValueError(
            "sparse_block_idx must be [H,T,K] and sparse_block_count [H,T]"
        )
    if not isinstance(block_shape, (list, tuple)) or tuple(block_shape) != (1, 128):
        raise ValueError("block_shape must be [1,128]")
    block_y = block_shape[1]
    if union_size != 8 or mask_type not in (0, 1):
        raise ValueError("unsupported block/union/mask_type attributes")
    if (
        layout_sparse_pattern != 4
        or residual_block_mode != 0
        or not is_input_idx_sorted
    ):
        raise ValueError("unsupported sparse layout or residual mode")
    if sparse_block_idx.shape[2] <= 0:
        raise ValueError("invalid input capacity")
    heads, total_q, top_k = (int(v) for v in sparse_block_idx.shape)
    q_offsets, q_lens, kv_lens = _reference_lengths(
        total_q, cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv
    )
    groups = sum((q_len + union_size - 1) // union_size for q_len in q_lens)
    max_logical = max(
        1,
        max(((kv_len + block_y - 1) // block_y for kv_len in kv_lens), default=0),
    )
    capacity = min(union_size * (top_k + residual_block_mode), max_logical)
    if heads * groups * capacity * block_y * 4 > (1 << 63) - 1:
        raise ValueError("output byte size overflows int64")

    union_idx = torch.full((heads, groups, capacity), -1, dtype=torch.int32)
    union_count = torch.zeros((heads, groups), dtype=torch.int32)
    exact_mask = torch.zeros((heads, groups, capacity * block_y), dtype=torch.int32)
    group = 0
    for request, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        for local_start in range(0, q_len, union_size):
            rows = min(union_size, q_len - local_start)
            q_base = q_offsets[request] + local_start
            for head in range(heads):
                # Scalar set reference: enumerate only each query's effective
                # prefix, independent of vector sorting and compacting algorithms.
                membership: dict[int, int] = {}
                for slot in range(rows):
                    count = max(
                        0, min(top_k, int(sparse_block_count[head, q_base + slot]))
                    )
                    visible = kv_len - q_len + local_start + slot + 1
                    complete = max(0, visible) // block_y
                    bit = 1 << slot
                    for value in sparse_block_idx[head, q_base + slot, :count].tolist():
                        block = int(value)
                        if 0 <= block < (kv_len + block_y - 1) // block_y and (
                            residual_block_mode == 0 or block < complete
                        ):
                            membership[block] = membership.get(block, 0) | bit
                    if residual_block_mode and visible > 0 and visible % block_y:
                        block = visible // block_y
                        membership[block] = membership.get(block, 0) | bit
                ordered = sorted(membership)
                if len(ordered) > capacity:
                    raise ValueError("automatic union capacity is insufficient")
                union_count[head, group] = len(ordered)
                for rank, block in enumerate(ordered):
                    union_idx[head, group, rank] = block
                    for lane in range(block_y):
                        token = block * block_y + lane
                        bits = 0
                        for slot in range(rows):
                            if (
                                (membership[block] & (1 << slot))
                                and token < kv_len
                                and (
                                    mask_type == 0
                                    or token < kv_len - q_len + local_start + slot + 1
                                )
                            ):
                                bits |= 1 << slot
                        exact_mask[head, group, rank * block_y + lane] = (
                            bits if bits < (1 << 31) else bits - (1 << 32)
                        )
            group += 1
    return UnionSparseGenReference(union_idx, union_count, exact_mask)


def build_union_sparse_gen_fast(
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor | None = None,
    cu_sqlen_kv: torch.Tensor | None = None,
    *,
    seq_used_q: torch.Tensor | None = None,
    seq_used_kv: torch.Tensor | None = None,
    block_shape: tuple[int, int] = (1, 128),
    union_size: int = 8,
    mask_type: int = 0,
    max_q_seqlen: int = -1,
    max_kv_seqlen: int = -1,
    layout_sparse_pattern: int = 4,
    is_input_idx_sorted: bool = True,
    residual_block_mode: int = 0,
) -> UnionSparseGenReference:
    """Vectorized set reference, independent of input order.

    This is mathematically equivalent to ``build_union_sparse_gen`` under the
    operator's sorted-input contract. It avoids per-query/per-block Python set
    membership, which makes full-size model dumps practical to validate.
    """
    if (
        sparse_block_idx.dim() != 3
        or sparse_block_count.shape != sparse_block_idx.shape[:2]
    ):
        raise ValueError(
            "sparse_block_idx must be [H,T,K] and sparse_block_count [H,T]"
        )
    if not isinstance(block_shape, (list, tuple)) or tuple(block_shape) != (1, 128):
        raise ValueError("block_shape must be [1,128]")
    block_y = block_shape[1]
    if union_size != 8 or mask_type not in (0, 1):
        raise ValueError("unsupported block/union/mask_type attributes")
    if (
        layout_sparse_pattern != 4
        or residual_block_mode != 0
        or not is_input_idx_sorted
    ):
        raise ValueError("unsupported sparse layout or residual mode")
    if sparse_block_idx.shape[2] <= 0:
        raise ValueError("invalid input capacity")
    heads, total_q, top_k = (int(v) for v in sparse_block_idx.shape)
    q_offsets, q_lens, kv_lens = _reference_lengths(
        total_q, cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv
    )
    groups = sum((q_len + union_size - 1) // union_size for q_len in q_lens)
    max_logical = max(
        1,
        max(((kv_len + block_y - 1) // block_y for kv_len in kv_lens), default=0),
    )
    capacity = min(union_size * (top_k + residual_block_mode), max_logical)
    if heads * groups * capacity * block_y * 4 > (1 << 63) - 1:
        raise ValueError("output byte size overflows int64")

    union_idx = torch.full((heads, groups, capacity), -1, dtype=torch.int32)
    union_count = torch.zeros((heads, groups), dtype=torch.int32)
    exact_mask = torch.zeros((heads, groups, capacity * block_y), dtype=torch.int32)
    lane_offsets = torch.arange(block_y, dtype=torch.int64)
    group = 0
    for request, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        request_logical_blocks = (kv_len + block_y - 1) // block_y
        for local_start in range(0, q_len, union_size):
            rows = min(union_size, q_len - local_start)
            q_base = q_offsets[request] + local_start
            for head in range(heads):
                selected = sparse_block_idx[head, q_base : q_base + rows].to(
                    torch.int64
                )
                counts = (
                    sparse_block_count[head, q_base : q_base + rows]
                    .to(torch.int64)
                    .clamp(0, top_k)
                )
                valid = (
                    (torch.arange(top_k)[None, :] < counts[:, None])
                    & (selected >= 0)
                    & (selected < request_logical_blocks)
                )
                if residual_block_mode:
                    visible = kv_len - q_len + local_start + torch.arange(rows) + 1
                    valid &= (
                        selected < visible.clamp_min(0).floor_divide(block_y)[:, None]
                    )
                    selected = torch.cat(
                        (selected, visible.floor_divide(block_y)[:, None]), dim=1
                    )
                    tail_valid = ((visible > 0) & (visible.remainder(block_y) != 0))[
                        :, None
                    ]
                    valid = torch.cat((valid, tail_valid), dim=1)
                blocks = torch.unique(selected[valid], sorted=True)
                size = int(blocks.numel())
                union_idx[head, group, :size] = blocks.to(torch.int32)
                union_count[head, group] = size
                if size == 0:
                    continue

                kv_position = blocks[:, None] * block_y + lane_offsets[None, :]
                for slot in range(rows):
                    row_values = torch.unique(selected[slot][valid[slot]], sorted=True)
                    if row_values.numel() == 0:
                        continue

                    positions = torch.searchsorted(row_values, blocks)
                    clipped = positions.clamp(max=row_values.numel() - 1)
                    present = (positions < row_values.numel()) & (
                        row_values[clipped] == blocks
                    )
                    causal_limit = kv_len - q_len + local_start + slot
                    allowed = kv_position < kv_len
                    if mask_type == 1:
                        allowed &= kv_position <= causal_limit
                    slot_mask = present[:, None] & allowed
                    bit = torch.tensor(1 << slot, dtype=torch.int64)
                    exact_mask[head, group, : size * block_y] |= (
                        (slot_mask.to(torch.int64) * bit).reshape(-1).to(torch.int32)
                    )
            group += 1
    return UnionSparseGenReference(union_idx, union_count, exact_mask)
