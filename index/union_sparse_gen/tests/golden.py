# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single source of CPU truth for UnionSparseGen.

aclnn_union_sparse_gen has the ACLNN input signature and returns three tensors.
The vectorized implementation is the only CPU reference. Every accuracy
executor imports this module.
Length tensors take priority over max attributes; only a family with both
length tensors absent uses its max as a fixed length. Device code is not imported. Residual=1 restores per-query visible-tail
selection before union: incomplete tails participate in IDs, counts and masks.
Visible length is causal for maskType=1, full effective KV length for maskType=0.
"""
from __future__ import annotations

from typing import NamedTuple
import torch


class UnionSparseGenReference(NamedTuple):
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


def _reference_lengths(total_q, cu_q, cu_kv, used_q, used_kv, max_q=-1, max_kv=-1):
    fixed_q = cu_q is None and used_q is None
    fixed_kv = cu_kv is None and used_kv is None
    if (fixed_q and max_q < 0) or (fixed_kv and max_kv < 0):
        raise ValueError("a fixed sequence requires a nonnegative max sequence length")
    batch = None
    for name, value, prefix in (("cu_sqlen_q", cu_q, True), ("seq_used_q", used_q, False),
                                ("cu_sqlen_kv", cu_kv, True), ("seq_used_kv", used_kv, False)):
        if value is None:
            continue
        size = len(_lengths(name, value)) - int(prefix)
        if size < 0 or (batch is not None and size != batch):
            raise ValueError("length tensors must describe the same batch")
        batch = size
    if fixed_q:
        if max_q == 0:
            if total_q != 0:
                raise ValueError("zero fixed Q length requires T=0")
            batch = 0 if batch is None else batch
        else:
            fixed_batch = total_q // max_q + int(total_q % max_q != 0)
            if batch is not None and batch != fixed_batch:
                raise ValueError("fixed Q requires B=ceil(T/max_q_seqlen)")
            batch = fixed_batch
    if cu_q is None:
        slot = max_q if fixed_q else (total_q // batch if batch else 0)
        q_offsets = [min(b * slot, total_q) for b in range(batch + 1)]
        q_lens = ([b - a for a, b in zip(q_offsets, q_offsets[1:])] if fixed_q else
                  _lengths("seq_used_q", used_q))
        if (not fixed_q and total_q != batch * slot) or any(n < 0 or n > slot for n in q_lens):
            raise ValueError("seqUsedQ-only storage must equal B*slot and effective lengths must fit each slot")
    else:
        q_offsets = _lengths("cu_sqlen_q", cu_q)
        if not q_offsets or q_offsets[0] != 0 or q_offsets[-1] != total_q:
            raise ValueError("cu_sqlen_q must start at zero and cover T")
        capacities = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
        batch = len(capacities)
        q_lens = capacities if used_q is None else _lengths("seq_used_q", used_q)
        if len(q_lens) != batch or any(n < 0 or n > c for n, c in zip(q_lens, capacities)):
            raise ValueError("effective Q must fit its prefix storage capacity")
    if cu_kv is None:
        kv_lens = [max_kv] * batch if fixed_kv else _lengths("seq_used_kv", used_kv)
        if len(kv_lens) != batch or any(n < 0 for n in kv_lens):
            raise ValueError("seq_used_kv must match batch and be nonnegative")
    else:
        offsets = _lengths("cu_sqlen_kv", cu_kv)
        if len(offsets) != batch + 1 or offsets[0] != 0:
            raise ValueError("KV prefix must start at zero and match Q batch")
        capacities = [b - a for a, b in zip(offsets, offsets[1:])]
        kv_lens = capacities if used_kv is None else _lengths("seq_used_kv", used_kv)
        if len(kv_lens) != batch or any(n < 0 or n > c for n, c in zip(kv_lens, capacities)):
            raise ValueError("effective KV must fit its prefix storage capacity")
    return q_offsets, q_lens, kv_lens


def _prepare(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor | None = None,
    cu_sqlen_kv: torch.Tensor | None = None,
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
    totalq_union_num: int | None = None,
    max_logical_blocks: int | None = None,
):
    for name, value, rank in (("sparse_idx", sparse_idx, 3), ("sparse_count", sparse_count, 2)):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != torch.int32 or value.dim() != rank:
            raise ValueError(f"{name} must be a rank-{rank} int32 CPU tensor")
    if sparse_count.shape != sparse_idx.shape[:2]:
        raise ValueError("sparse_idx must be [H,T,K] and sparse_count [H,T]")
    if len(block_shape) != 2:
        raise ValueError("block_shape must have two elements")
    block_x, block_y = block_shape
    for name, value in (("block_x", block_x), ("block_y", block_y), ("union_size", union_size),
                        ("mask_type", mask_type), ("max_q_seqlen", max_q_seqlen),
                        ("max_kv_seqlen", max_kv_seqlen), ("layout_sparse_pattern", layout_sparse_pattern),
                        ("residual_block_mode", residual_block_mode)):
        if not isinstance(value, int) or not -(1 << 63) <= value < (1 << 63):
            raise ValueError(f"{name} must be an int64 attribute")
    if block_x != 1 or block_y not in (4, 8, 16, 128) or union_size != 8 or mask_type not in (0, 1):
        raise ValueError("unsupported block/union/mask_type attributes")
    if layout_sparse_pattern != 4 or residual_block_mode not in (0, 1):
        raise ValueError("unsupported sparse layout or residual mode")
    if not isinstance(is_input_idx_sorted, bool):
        raise ValueError("is_input_idx_sorted must be bool")
    heads, total_q, top_k = (int(v) for v in sparse_idx.shape)
    if heads <= 0 or top_k <= 0:
        raise ValueError("invalid input capacity: H and K must be positive")
    if heads * total_q * top_k * 4 > (1 << 63) - 1:
        raise ValueError("input byte size overflows int64")
    q_offsets, q_lens, kv_lens = _reference_lengths(
        total_q, cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv, max_q_seqlen, max_kv_seqlen
    )
    if cu_sqlen_kv is None and seq_used_kv is None and max_kv_seqlen > ((1 << 31) - 1) * block_y:
        raise ValueError("fixed KV logical block count exceeds INT32_MAX")
    groups = sum((n + union_size - 1) // union_size for n in q_lens)
    logical = max(1, max(((n + block_y - 1) // block_y for n in kv_lens), default=0))
    for name, value, expected in (("totalq_union_num", totalq_union_num, groups),
                                  ("max_logical_blocks", max_logical_blocks, logical)):
        if value is not None and (not isinstance(value, int) or value != expected):
            raise ValueError(f"{name} must match effective length geometry: expected {expected}, got {value}")
    if logical > (1 << 31) - 1 or top_k > ((1 << 63) - 1) // union_size - residual_block_mode:
        raise ValueError("capacity bounds overflow")
    # Each query contributes at most K explicit blocks and one incomplete tail.
    capacity = min(union_size * (top_k + residual_block_mode), logical)
    if heads * groups * capacity * block_y * 4 > (1 << 63) - 1:
        raise ValueError("output byte size overflows int64")
    return heads, top_k, q_offsets, q_lens, kv_lens, groups, capacity


def build_union_sparse_gen_fast(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: torch.Tensor | None = None,
    cu_sqlen_kv: torch.Tensor | None = None,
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
    totalq_union_num: int | None = None,
    max_logical_blocks: int | None = None,
) -> UnionSparseGenReference:
    """Vectorized set implementation, suitable for large model dumps and ATK."""
    heads, top_k, q_offsets, q_lens, kv_lens, groups, capacity = _prepare(
        sparse_idx, sparse_count, cu_sqlen_q, cu_sqlen_kv, seq_used_q, seq_used_kv,
        block_shape, union_size, mask_type, max_q_seqlen, max_kv_seqlen,
        layout_sparse_pattern, is_input_idx_sorted, residual_block_mode,
        totalq_union_num, max_logical_blocks,
    )
    block_y = block_shape[1]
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
                counts = (
                    sparse_count[head, q_base : q_base + rows]
                    .to(torch.int64)
                    .clamp(0, top_k)
                )
                valid = (
                    (torch.arange(top_k)[None, :] < counts[:, None])
                    & (selected >= 0)
                    & (selected < request_logical_blocks)
                )
                if residual_block_mode:
                    visible = (kv_len - q_len + local_start + torch.arange(rows) + 1
                               if mask_type == 1 else torch.full((rows,), kv_len, dtype=torch.int64))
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


# Backward-compatible name; the active implementation is always vectorized.
build_union_sparse_gen = build_union_sparse_gen_fast


def aclnn_union_sparse_gen(
    sparseBlockIdx, sparseBlockCount, cuSqlenQOptional, cuSqlenKvOptional,
    seqUsedQOptional, seqUsedKvOptional, blockShape, unionSize, maskType,
    maxQSeqlen, maxKvSeqlen, layoutSparsePattern, isInputIdxSorted,
    residualBlockMode, totalqUnionNum, maxLogicalBlocks,
) -> UnionSparseGenReference:
    """Match the 16 ACLNN inputs; return its three INT32 output tensors.

    cuSqlen inputs are INT64; sparse/used-length inputs are INT32. Geometry
    is explicit, as in ACLNN. The CPU entry also validates metadata values
    that the asynchronous ACLNN descriptor checks cannot read back.
    """
    tensors = (sparseBlockIdx, sparseBlockCount, cuSqlenQOptional,
               cuSqlenKvOptional, seqUsedQOptional, seqUsedKvOptional)
    for i, tensor in enumerate(tensors):
        dtype = torch.int64 if i in (2, 3) else torch.int32
        if tensor is not None and (not isinstance(tensor, torch.Tensor) or
                                  tensor.device.type != 'cpu' or tensor.dtype != dtype):
            raise ValueError(f"input {i} must be a CPU {dtype} tensor or optional None")
    if totalqUnionNum is None or maxLogicalBlocks is None:
        raise ValueError("ACLNN requires totalqUnionNum and maxLogicalBlocks")
    return build_union_sparse_gen_fast(
        *tensors, blockShape, unionSize, maskType, maxQSeqlen, maxKvSeqlen,
        layoutSparsePattern, isInputIdxSorted, residualBlockMode,
        totalqUnionNum, maxLogicalBlocks,
    )
