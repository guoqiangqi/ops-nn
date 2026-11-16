# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BACKUP ONLY: scalar UnionSparseGen implementation; not used by ATK accuracy.

Public function names and input signatures match golden.py. The active fast
reference owns shared validation and result types. Import golden, not this file,
for every normal accuracy check.
"""
from __future__ import annotations
import torch
from golden import UnionSparseGenReference, _prepare


def build_union_sparse_gen(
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
    """Scalar set/bit implementation, useful for small cases and semantic audits."""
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
                    count = max(0, min(top_k, int(sparse_count[head, q_base + slot])))
                    visible = kv_len - q_len + local_start + slot + 1 if mask_type == 1 else kv_len
                    complete = max(0, visible) // block_y
                    bit = 1 << slot
                    for value in sparse_idx[head, q_base + slot, :count].tolist():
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
                                and (mask_type == 0 or token < kv_len - q_len + local_start + slot + 1)
                            ):
                                bits |= 1 << slot
                        exact_mask[head, group, rank * block_y + lane] = (
                            bits if bits < (1 << 31) else bits - (1 << 32)
                        )
            group += 1
    return UnionSparseGenReference(union_idx, union_count, exact_mask)


# Matching interface for optional manual diagnostics only.
build_union_sparse_gen_fast = build_union_sparse_gen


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
