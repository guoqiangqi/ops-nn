"""Clean-room CPU reference for UnionSparseMeta Sheet2 semantics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class UnionSparseMetaReference:
    union_sparse_idx: torch.Tensor
    union_sparse_count: torch.Tensor
    exact_mask: torch.Tensor


def _lengths(name: str, value: torch.Tensor) -> list[int]:
    if value.device.type != "cpu" or value.dtype not in (torch.int32, torch.int64) or value.dim() != 1:
        raise ValueError(f"{name} must be a rank-1 int32/int64 CPU tensor")
    return [int(v) for v in value.tolist()]


def build_union_sparse_meta(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor,
    cu_sqlen_kv: torch.Tensor,
    *,
    seq_used_q: torch.Tensor | None = None,
    seq_used_kv: torch.Tensor | None = None,
    block_y: int = 8,
    union_size: int = 8,
    is_causal: bool = True,
    max_union_sparse_count: int | None = None,
) -> UnionSparseMetaReference:
    if sparse_idx.dim() != 3 or sparse_count.shape != sparse_idx.shape[:2]:
        raise ValueError("sparse_idx must be [H,T,K] and sparse_count [H,T]")
    heads, total_q, top_k = (int(v) for v in sparse_idx.shape)
    q_offsets = _lengths("cu_sqlen_q", cu_sqlen_q)
    kv_offsets = _lengths("cu_sqlen_kv", cu_sqlen_kv)
    if len(q_offsets) != len(kv_offsets) or not q_offsets or q_offsets[0] != 0 or kv_offsets[0] != 0:
        raise ValueError("cu length vectors must be 0-based and have equal length")
    if q_offsets[-1] != total_q:
        raise ValueError("cu_sqlen_q must cover T")
    q_capacity = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
    kv_capacity = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
    if any(v < 0 for v in q_capacity + kv_capacity):
        raise ValueError("lengths must be nonnegative")
    q_lens = q_capacity if seq_used_q is None else _lengths("seq_used_q", seq_used_q)
    kv_lens = kv_capacity if seq_used_kv is None else _lengths("seq_used_kv", seq_used_kv)
    if len(q_lens) != len(q_capacity) or len(kv_lens) != len(kv_capacity):
        raise ValueError("seqUsed tensors must contain one length per batch")
    if any(length < 0 or length > capacity for length, capacity in zip(q_lens, q_capacity)):
        raise ValueError("seq_used_q must be within cu_sqlen_q capacity")
    if any(length < 0 or length > capacity for length, capacity in zip(kv_lens, kv_capacity)):
        raise ValueError("seq_used_kv must be within cu_sqlen_kv capacity")
    groups = sum((q_len + union_size - 1) // union_size for q_len in q_lens)
    max_logical = max(
        1,
        max(((kv_len + block_y - 1) // block_y for kv_len in kv_lens), default=0),
    )
    safe_capacity = min(union_size * top_k, max_logical)
    capacity = safe_capacity if max_union_sparse_count is None else max_union_sparse_count
    if capacity < safe_capacity:
        raise ValueError("max_union_sparse_count is smaller than the safe lower bound")

    union_idx = torch.full((heads, groups, capacity), -1, dtype=torch.int32)
    union_count = torch.zeros((heads, groups), dtype=torch.int32)
    exact_mask = torch.zeros((heads, groups, capacity * block_y), dtype=torch.int32)
    group = 0
    for request, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        for local_start in range(0, q_len, union_size):
            rows = min(union_size, q_len - local_start)
            q_base = q_offsets[request] + local_start
            for head in range(heads):
                selected = sparse_idx[head, q_base : q_base + rows].to(torch.int64)
                counts = sparse_count[head, q_base : q_base + rows].to(torch.int64)
                request_logical_blocks = (kv_len + block_y - 1) // block_y
                valid = (
                    (torch.arange(top_k)[None, :] < counts[:, None])
                    & (selected >= 0)
                    & (selected < request_logical_blocks)
                )
                blocks = torch.unique(selected[valid], sorted=True)
                size = int(blocks.numel())
                union_idx[head, group, :size] = blocks.to(torch.int32)
                union_count[head, group] = size
                for slot in range(rows):
                    for key_rank, block in enumerate(blocks.tolist()):
                        if block >= request_logical_blocks or block not in selected[slot, : counts[slot]].tolist():
                            continue
                        causal_limit = kv_len - q_len + local_start + slot
                        for lane in range(block_y):
                            kv_pos = int(block) * block_y + lane
                            if kv_pos < kv_len and (not is_causal or kv_pos <= causal_limit):
                                exact_mask[head, group, key_rank * block_y + lane] |= 1 << slot
            group += 1
    return UnionSparseMetaReference(union_idx, union_count, exact_mask)


def build_union_sparse_meta_fast(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor,
    cu_sqlen_kv: torch.Tensor,
    *,
    seq_used_q: torch.Tensor | None = None,
    seq_used_kv: torch.Tensor | None = None,
    block_y: int = 8,
    union_size: int = 8,
    is_causal: bool = True,
    max_union_sparse_count: int | None = None,
) -> UnionSparseMetaReference:
    """Vectorized Sheet2 reference for sorted sparse indices.

    This is mathematically equivalent to ``build_union_sparse_meta`` under the
    operator's sorted-input contract. It avoids per-query/per-block Python set
    membership, which makes full-size model dumps practical to validate.
    """
    if sparse_idx.dim() != 3 or sparse_count.shape != sparse_idx.shape[:2]:
        raise ValueError("sparse_idx must be [H,T,K] and sparse_count [H,T]")
    heads, total_q, top_k = (int(v) for v in sparse_idx.shape)
    q_offsets = _lengths("cu_sqlen_q", cu_sqlen_q)
    kv_offsets = _lengths("cu_sqlen_kv", cu_sqlen_kv)
    if len(q_offsets) != len(kv_offsets) or not q_offsets or q_offsets[0] != 0 or kv_offsets[0] != 0:
        raise ValueError("cu length vectors must be 0-based and have equal length")
    if q_offsets[-1] != total_q:
        raise ValueError("cu_sqlen_q must cover T")
    q_capacity = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
    kv_capacity = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
    if any(v < 0 for v in q_capacity + kv_capacity):
        raise ValueError("lengths must be nonnegative")
    q_lens = q_capacity if seq_used_q is None else _lengths("seq_used_q", seq_used_q)
    kv_lens = kv_capacity if seq_used_kv is None else _lengths("seq_used_kv", seq_used_kv)
    if len(q_lens) != len(q_capacity) or len(kv_lens) != len(kv_capacity):
        raise ValueError("seqUsed tensors must contain one length per batch")
    if any(length < 0 or length > capacity for length, capacity in zip(q_lens, q_capacity)):
        raise ValueError("seq_used_q must be within cu_sqlen_q capacity")
    if any(length < 0 or length > capacity for length, capacity in zip(kv_lens, kv_capacity)):
        raise ValueError("seq_used_kv must be within cu_sqlen_kv capacity")
    groups = sum((q_len + union_size - 1) // union_size for q_len in q_lens)
    max_logical = max(
        1,
        max(((kv_len + block_y - 1) // block_y for kv_len in kv_lens), default=0),
    )
    safe_capacity = min(union_size * top_k, max_logical)
    capacity = safe_capacity if max_union_sparse_count is None else max_union_sparse_count
    if capacity < safe_capacity:
        raise ValueError("max_union_sparse_count is smaller than the safe lower bound")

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
                selected = sparse_idx[head, q_base : q_base + rows].to(torch.int64)
                counts = sparse_count[head, q_base : q_base + rows].to(torch.int64)
                valid = (
                    (torch.arange(top_k)[None, :] < counts[:, None])
                    & (selected >= 0)
                    & (selected < request_logical_blocks)
                )
                blocks = torch.unique(selected[valid], sorted=True)
                size = int(blocks.numel())
                union_idx[head, group, :size] = blocks.to(torch.int32)
                union_count[head, group] = size
                if size == 0:
                    continue

                kv_position = blocks[:, None] * block_y + lane_offsets[None, :]
                for slot in range(rows):
                    row_values = selected[slot, : counts[slot]]
                    row_values = row_values[
                        (row_values >= 0) & (row_values < request_logical_blocks)
                    ]
                    if row_values.numel() == 0:
                        continue

                    positions = torch.searchsorted(row_values, blocks)
                    clipped = positions.clamp(max=row_values.numel() - 1)
                    present = (positions < row_values.numel()) & (
                        row_values[clipped] == blocks
                    )
                    causal_limit = kv_len - q_len + local_start + slot
                    allowed = kv_position < kv_len
                    if is_causal:
                        allowed &= kv_position <= causal_limit
                    slot_mask = present[:, None] & allowed
                    bit = torch.tensor(1 << slot, dtype=torch.int64)
                    exact_mask[head, group, : size * block_y] |= (
                        slot_mask.to(torch.int64) * bit
                    ).reshape(-1).to(torch.int32)
            group += 1
    return UnionSparseMetaReference(union_idx, union_count, exact_mask)
