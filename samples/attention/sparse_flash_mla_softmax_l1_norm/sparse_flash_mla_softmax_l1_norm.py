# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sparse Flash MLA head-averaged attention probabilities.

Reference implementation: cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f.
"""

import math
from functools import lru_cache

import torch
from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    RingBuffer,
    TensorSpec,
    compile,
    const_expr,
    dtypes,
    get_platform_info,
    host,
    make_layout,
    mem_copy,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.tensor import from_tensor

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _DTYPES,
    _QueryKeyTile,
    _can_pair_full_query_rows,
    _consume_metadata,
    _key_partition,
    _metadata,
    _row_descriptors,
    _sequence_rows,
    _shapes,
    _zero_fp32_tile,
)


@jit
def _mean_probabilities(output, scores, head_lse, heads, scale, valid_slots):
    # Each head has its own LSE. Normalize first, then average probabilities.
    with vf(mode="simd"):
        mask, _ = rr.update_mask(valid_slots, elem_bits=32)
        probability_sum = rr.vdups(0.0, dtypes.float32, mask=mask)
        for head in tuple(range(heads)):
            logit = rr.vmuls(rr.vload(scores, head * _LANES), scale, mask=mask)
            head_probability = rr.vexp_sub(
                logit, rr.vload_broadcast(head_lse, head), mask=mask
            )
            probability_sum = rr.vadd(probability_sum, head_probability, mask=mask)
        rr.vstore(output, 0, rr.vmuls(probability_sum, 1.0 / heads, mask=mask), mask)


@jit
def _gather_key_tile(
    cube, k, indices, key_start, slot_offset, row, valid_slots, key_length
):
    key_l1 = cube.key_l1.next_write()
    copied_keys = 0
    # A regular prefix can be copied directly into the Cube staging buffer.
    if valid_slots >= 4:
        first_index = dtypes.int32(indices[row, slot_offset])
        index_stride = dtypes.int32(indices[row, slot_offset + 1]) - first_index
        if (
            first_index >= 0
            and index_stride > 0
            and index_stride <= 16
            and first_index < key_length - 3 * index_stride
        ):
            if (
                dtypes.int32(indices[row, slot_offset + 2])
                == first_index + 2 * index_stride
                and dtypes.int32(indices[row, slot_offset + 3])
                == first_index + 3 * index_stride
            ):
                copied_keys = 4
                run_limit = valid_slots
                while copied_keys < run_limit:
                    if (
                        first_index >= key_length - copied_keys * index_stride
                        or dtypes.int32(indices[row, slot_offset + copied_keys])
                        != first_index + copied_keys * index_stride
                    ):
                        run_limit = copied_keys
                    else:
                        copied_keys += 1
                strided_keys = from_tensor(
                    k[key_start + first_index :, None],
                    layout=make_layout(
                        (copied_keys, cube.head_dim),
                        stride=(index_stride * cube.head_dim, 1),
                    ),
                )
                mem_copy(key_l1[:copied_keys, None], strided_keys)
    # An invalid index ends the effective prefix even when later slots are valid.
    while copied_keys < valid_slots:
        index = dtypes.int32(indices[row, slot_offset + copied_keys])
        if index < 0 or index >= key_length:
            valid_slots = copied_keys
        else:
            key_row = index + key_start
            mem_copy(
                key_l1[copied_keys : copied_keys + 1, None],
                k[key_row : key_row + 1, None],
            )
            copied_keys += 1
    return copied_keys


@kernel
def _mla_l1_mix(
    q,
    k,
    lse,
    descriptors,
    indices,
    output,
    scale: dtypes.float32,
    sparse: Constexpr[bool],
    tiles_per_task: Constexpr[int],
    segments: Constexpr[int],
    key_step: Constexpr[int],
    pair_query_rows: Constexpr[bool],
):
    heads, dim = q.shape[1:]
    rows_per_tile = 2 if const_expr(pair_query_rows) else 1
    cube = _QueryKeyTile(heads * rows_per_tile, dim, q.dtype, pair_query_rows)
    scores = RingBuffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((cube.padded_query_heads // rows_per_tile, _LANES)),
        depth=2,
    )
    probability_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    head_lse = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7) // 8 * 8,)))
    slots_per_task = tiles_per_task * key_step
    for task in range(
        get_block_idx(), (q.shape[0] // rows_per_tile) * segments, get_block_num()
    ):
        query_tile_start = (task // segments) * rows_per_tile
        row = (
            query_tile_start + get_subblock_id()
            if const_expr(pair_query_rows)
            else query_tile_start
        )
        segment_start = (task % segments) * slots_per_task
        segment_end = min(segment_start + slots_per_task, output.shape[1])
        key_start = dtypes.int32(descriptors[query_tile_start, 0])
        slot_stop = min(dtypes.int32(descriptors[query_tile_start, 1]), segment_end)
        if const_expr(sparse):
            key_length = dtypes.int32(descriptors[row, 2])
            # Earlier partitions own these slots, but a sentinel stops the whole row.
            prefix_slot = 0
            prefix_limit = min(segment_start, slot_stop)
            while prefix_slot < prefix_limit:
                index = dtypes.int32(indices[row, prefix_slot])
                if index < 0 or index >= key_length:
                    slot_stop = prefix_slot
                    prefix_limit = prefix_slot
                else:
                    prefix_slot += 1
        if slot_stop > segment_start:
            if const_expr(pair_query_rows):
                cube.load_query_tile(
                    q[
                        query_tile_start : query_tile_start + rows_per_tile, None, None
                    ].reshape((heads * rows_per_tile, dim))
                )
            else:
                cube.load_query_tile(q[row, None, None].reshape((heads, dim)))
            query = cube.query_l1.next_read()
            if const_expr(pair_query_rows) or get_subblock_id() == 0:
                mem_copy(head_lse[:heads], lse[row, None].flatten())
            offset = segment_start
            while offset < slot_stop:
                if const_expr(sparse):
                    first = dtypes.int32(indices[row, offset])
                    if first < 0 or first >= key_length:
                        slot_stop = offset
                if offset < slot_stop:
                    valid = min(slot_stop - offset, key_step)
                    if const_expr(sparse):
                        gathered_keys = _gather_key_tile(
                            cube, k, indices, key_start, offset, row, valid, key_length
                        )
                        if gathered_keys < valid:
                            slot_stop = offset + gathered_keys
                        valid = gathered_keys
                        cube.multiply_query_key_tiles(scores, query)
                    else:
                        cube.compute_score_tile(
                            k[key_start + offset : key_start + offset + valid, None],
                            valid,
                            scores,
                            query,
                        )
                    if const_expr(pair_query_rows) or get_subblock_id() == 0:
                        score_tile = scores.next_read()
                        _mean_probabilities(
                            probability_ub,
                            score_tile.flatten(),
                            head_lse,
                            heads,
                            scale,
                            valid,
                        )
                        mem_copy(
                            output[row, offset : offset + valid].flatten(),
                            probability_ub[:valid],
                        )
                offset += key_step
        if const_expr(pair_query_rows) or get_subblock_id() == 0:
            if slot_stop < segment_end:
                # Fill only the invalid slots owned by this segment.
                _zero_fp32_tile(probability_ub)
                for offset in range(max(segment_start, slot_stop), segment_end, _LANES):
                    valid = min(segment_end - offset, _LANES)
                    mem_copy(
                        output[row, offset : offset + valid].flatten(),
                        probability_ub[:valid],
                    )


@lru_cache(maxsize=128)
def _l1_mix_program(
    shapes,
    dtype,
    scale,
    blocks,
    sparse,
    tiles_per_task,
    segments,
    key_step=_LANES,
    pair_query_rows=False,
):
    @host
    def launch(q, k, lse, descriptors, indices, output):
        _mla_l1_mix[blocks](
            q,
            k,
            lse,
            descriptors,
            indices,
            output,
            scale,
            sparse,
            tiles_per_task,
            segments,
            key_step,
            pair_query_rows,
        )

    types = (
        _DTYPES[dtype],
        _DTYPES[dtype],
        dtypes.float32,
        dtypes.int32,
        dtypes.int32,
        dtypes.float32,
    )
    return compile(
        launch,
        *(TensorSpec(shape, value_type) for shape, value_type in zip(shapes, types)),
    )


def _l1_metadata_words(total, core_count):
    cores = min(total, core_count, 36)
    if cores == 0:
        return [0] * 5
    per_core, remainder = divmod(total, cores)
    return [
        total,
        per_core + int(remainder != 0),
        per_core,
        cores - remainder if remainder else 0,
        cores,
    ]


def sparse_flash_mla_softmax_l1_norm_metadata(
    q,
    k,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    cmp_ratio=1,
    mask_mode=0,
    layout_q="BSND",
    layout_k="BSND",
):
    """Build the Ascend 950 strided-task metadata header."""
    rows = _sequence_rows(
        q,
        k,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
    )
    if q.shape[-1] != 512:
        raise ValueError("MLA head dim must be 512 on Ascend 950")
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(_l1_metadata_words(sum(row[2] for row in rows), cores), q.device)


def sparse_flash_mla_softmax_l1_norm(
    q,
    k,
    softmax_lse,
    *,
    sparse_indices=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    topk_length=None,
    metadata=None,
    softmax_scale=1.0,
    max_seqlen_k=0,
    cmp_ratio=1,
    mask_mode=0,
    layout_q="BSND",
    layout_k="BSND",
):
    """Average main-attention probabilities across each query head group."""
    rows = list(
        _sequence_rows(
            q,
            k,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            cmp_residual_k,
            layout_q,
            layout_k,
            mask_mode,
            cmp_ratio,
        )
    )
    if q.shape[-1] != 512:
        raise ValueError("MLA head dim must be 512 on Ascend 950")
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    row_shape = (*q.shape[:-2], 1)
    lse_shape = (
        (q.shape[0], 1, q.shape[1], q.shape[-2])
        if layout_q == "BSND"
        else (1, q.shape[0], q.shape[-2])
    )
    if (
        softmax_lse.shape != lse_shape
        or softmax_lse.dtype != torch.float32
        or softmax_lse.device != q.device
    ):
        raise ValueError(
            f"softmax_lse must be FP32 with shape {lse_shape} on the query device"
        )
    if sparse_indices is not None:
        if (
            sparse_indices.shape[:-1] != row_shape
            or sparse_indices.dtype != torch.int32
            or sparse_indices.device != q.device
            or sparse_indices.shape[-1] == 0
        ):
            raise ValueError(
                "sparse_indices must be nonempty int32 with one row per query"
            )
        width = sparse_indices.shape[-1]
        indices = sparse_indices.reshape(-1, width)
        if mask_mode == 0 and topk_length is None:
            raise ValueError(
                "topk_length is required for sparse_indices with mask_mode=0"
            )
    else:
        width = k.shape[-3] if layout_k == "BSND" else max_seqlen_k
        if layout_k == "TND" and (width <= 0 or any(row[3] > width for row in rows)):
            raise ValueError("max_seqlen_k must cover the largest dense TND key length")
        indices = None
    if topk_length is not None:
        if (
            indices is None
            or topk_length.shape != row_shape
            or topk_length.dtype != torch.int32
            or topk_length.device != q.device
        ):
            raise ValueError(
                "topk_length must be int32 with one value per sparse query"
            )
        limits = topk_length.reshape(-1).tolist()
        if any(not 0 <= limit <= width for limit in limits):
            raise ValueError("topk_length must be in [0, sparse_indices width]")
    else:
        limits = None
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    lse = softmax_lse.reshape(q_flat.shape[0], q.shape[-2])
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected_header = _l1_metadata_words(
        sum(row[2] for row in rows), platform.cube_core_num
    )
    _, _, _, _, active_cube_cores = _consume_metadata(
        metadata, expected_header, q.device
    )
    if active_cube_cores and width and k_flat.shape[0]:
        sparse = indices is not None
        row_slot_limits = (
            (limits if limits is not None else [width] * q_flat.shape[0])
            if sparse
            else None
        )
        descriptors = _row_descriptors(
            rows,
            q_flat.shape[0],
            mask_mode,
            cmp_ratio,
            q.device,
            limits=row_slot_limits,
        )
        output = torch.empty(
            (q_flat.shape[0], width), device=q.device, dtype=torch.float32
        )
        index_argument = indices.contiguous() if sparse else descriptors
        kernel_args = (
            q_flat.contiguous(),
            k_flat.contiguous(),
            lse.contiguous(),
            descriptors,
            index_argument,
            output,
        )
        tiles_per_task, segments = _key_partition(
            q_flat.shape[0], width, platform.cube_core_num, 4
        )
        key_step = _LANES
        cores_per_row = platform.cube_core_num // q_flat.shape[0]
        if sparse and width >= 128 and width % _LANES and cores_per_row > segments:
            # Share the tail across idle groups while keeping writeback 16-slot aligned.
            span = max(
                32, (width + 16 * cores_per_row - 1) // (16 * cores_per_row) * 16
            )
            if span < _LANES:
                key_step, tiles_per_task, segments = span, 1, (width + span - 1) // span
        blocks = (
            active_cube_cores
            if segments == 1
            else min(platform.cube_core_num, q_flat.shape[0] * segments)
        )
        pair_query_rows = not sparse and _can_pair_full_query_rows(
            rows,
            q_flat.shape[0],
            width,
            q_flat.shape[1],
            platform.cube_core_num,
            mask_mode,
        )
        _l1_mix_program(
            _shapes(*kernel_args),
            q.dtype,
            softmax_scale,
            blocks,
            sparse,
            tiles_per_task,
            segments,
            key_step,
            pair_query_rows,
        )(*kernel_args)
        return output.reshape(*row_shape, width)
    return torch.zeros((*row_shape, width), device=q.device, dtype=torch.float32)
