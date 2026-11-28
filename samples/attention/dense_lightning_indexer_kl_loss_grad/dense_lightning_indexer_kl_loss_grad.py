# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Dense Lightning Indexer KL loss gradients.

Reference implementation: cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f.
"""

from functools import lru_cache

import torch
from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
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
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.reg import PackMode
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.tensor import tile_slice

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _DTYPES,
    _QueryKeyTile,
    _add_weighted_head_logits,
    _consume_metadata,
    _key_partition,
    _matmul,
    _metadata,
    _sequence_rows,
    _shapes,
    _valid_keys,
    _weighted_logits,
    _zero_fp32_tile,
)


@jit
def _probability_delta(
    logits,
    target,
    row_stats,
    probability,
    logits_gradient,
    valid,
    target_mass_offset=1,
    full_tile=False,
):
    # The KL derivative scales the indexer probability by the target row's mass.
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        if const_expr(full_tile):
            probabilities = rr.vexp_sub(
                rr.vload(logits, 0), rr.vload_broadcast(row_stats, 0), mask=full
            )
            target_values = rr.vload(target, 0)
        else:
            tail, _ = rr.update_mask(valid, elem_bits=32)
            zero = rr.vdups(0.0, dtypes.float32, mask=full)
            probabilities = rr.vexp_sub(
                rr.vload(logits, 0), rr.vload_broadcast(row_stats, 0), mask=tail
            )
            probabilities = rr.vselect(probabilities, zero, cond_mask=tail)
            target_values = rr.vselect(rr.vload(target, 0), zero, cond_mask=tail)
        rr.vstore(probability, 0, probabilities, full)
        scaled_probability = rr.vmul(
            probabilities, rr.vload_broadcast(row_stats, target_mass_offset), mask=full
        )
        rr.vstore(
            logits_gradient,
            0,
            rr.vsub(scaled_probability, target_values, mask=full),
            full,
        )


@jit
def _accumulate_target_mass(target, row_stats, valid):
    with vf(mode="simd"):
        mask, _ = rr.update_mask(valid, elem_bits=32)
        total = rr.vreduce_sum(rr.vload(target, 0), mask=mask)
        full = rr.full_mask(elem_bits=32)
        total = rr.vadd(total, rr.vload_broadcast(row_stats, 8), mask=full)
        rr.vstore_first(row_stats, 8, total)


@jit
def _accumulate_target_mass_tile(target, row_stats, valid):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        total = rr.vload_broadcast(row_stats, 8)
        for offset in range(0, valid, _LANES):
            mask, _ = rr.update_mask(min(valid - offset, _LANES), elem_bits=32)
            piece = rr.vreduce_sum(rr.vload(target, offset), mask=mask)
            total = rr.vadd(total, piece, mask=full)
        rr.vstore_first(row_stats, 8, total)


@jit
def _accumulate_weighted_head(scores, weights, head_index, accumulator, mask):
    positive_score = rr.vmaxs(rr.vload(scores, head_index * _LANES), 0.0, mask=mask)
    head_weight = rr.vload_broadcast(weights, head_index)
    return rr.vmadd(positive_score, head_weight, accumulator, mask=mask)


@jit
def _weighted_logits_parallel(logits, scores, weights, heads):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        # Independent chains allow FMA latency to overlap across heads.
        head_sum_0 = rr.vdups(0.0, dtypes.float32, mask=mask)
        head_sum_1 = rr.vdups(0.0, dtypes.float32, mask=mask)
        head_sum_2 = rr.vdups(0.0, dtypes.float32, mask=mask)
        head_sum_3 = rr.vdups(0.0, dtypes.float32, mask=mask)
        for group in tuple(range(heads // 4)):
            first_head = group * 4
            head_sum_0 = _accumulate_weighted_head(
                scores, weights, first_head, head_sum_0, mask
            )
            head_sum_1 = _accumulate_weighted_head(
                scores, weights, first_head + 1, head_sum_1, mask
            )
            head_sum_2 = _accumulate_weighted_head(
                scores, weights, first_head + 2, head_sum_2, mask
            )
            head_sum_3 = _accumulate_weighted_head(
                scores, weights, first_head + 3, head_sum_3, mask
            )
        first_pair = rr.vadd(head_sum_0, head_sum_1, mask=mask)
        second_pair = rr.vadd(head_sum_2, head_sum_3, mask=mask)
        total = rr.vadd(first_pair, second_pair, mask=mask)
        for head_index in tuple(range(heads // 4 * 4, heads)):
            total = _accumulate_weighted_head(scores, weights, head_index, total, mask)
        rr.vstore(logits, 0, total, mask)


@jit
def _write_score_and_weight_gradients(
    scores,
    logits_gradient,
    weights,
    score_gradient,
    weight_gradient,
    valid,
    heads,
    full_tile=False,
):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        if const_expr(not full_tile):
            tail, _ = rr.update_mask(valid, elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        gradient = rr.vload(logits_gradient, 0)
        for head in tuple(range(heads)):
            offset = head * _LANES
            values = rr.vload(scores, offset)
            if const_expr(not full_tile):
                values = rr.vselect(values, zero, cond_mask=tail)
            positive = rr.vgts(values, 0.0, mask=full)
            derivative = rr.vmul(gradient, rr.vload_broadcast(weights, head), mask=full)
            derivative = rr.vselect(derivative, zero, cond_mask=positive)
            narrow = rr.vcast(derivative, score_gradient.dtype, mask=full)
            rr.vstore_pack(
                score_gradient, offset, narrow, full, pack_mode=PackMode.B32_TO_B16
            )
            product = rr.vmul(gradient, rr.vmaxs(values, 0.0, mask=full), mask=full)
            partial = rr.vreduce_sum(product, mask=full)
            total = rr.vadd(
                partial, rr.vload_broadcast(weight_gradient, head), mask=full
            )
            rr.vstore_first(weight_gradient, head, total)


@jit
def _clear_row(row_stats, weight_gradient):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        rr.vstore_first(row_stats, 8, zero)
        for offset in range(0, weight_gradient.shape[0], _LANES):
            rr.vstore(weight_gradient, offset, zero, full)


class _GradientProjectionTile:
    """Use the same Cube buffers for the dQ and dK projections."""

    def __init__(self, dtype, depth, use_key_major_workspace, padded_query_heads):
        self.use_key_major_workspace = use_key_major_workspace
        self.padded_query_heads = padded_query_heads
        self.score_gradient_l1 = RingBuffer(
            MemLoc.L1, dtype, make_layout((_LANES, _LANES)), depth=depth
        )
        self.operand_l1 = RingBuffer(
            MemLoc.L1, dtype, make_layout((_LANES, 128)), depth=depth
        )
        self.score_gradient_l0a = RingBuffer(
            MemLoc.L0A, dtype, make_layout((_LANES, _LANES)), depth=depth
        )
        self.operand_l0b = RingBuffer(
            MemLoc.L0B, dtype, make_layout((128, _LANES)), depth=depth
        )
        self.accumulator = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((_LANES, 128)), depth=1
        )

    @jit
    def project(
        self,
        score_gradient,
        projection_operand,
        output,
        tile,
        offset,
        length,
        transpose_score_gradient,
        first_reduction_tile,
        end_reduction_tile,
    ):
        accumulated_gradient = self.accumulator.next_write()
        for inner in range(first_reduction_tile, end_reduction_tile):
            if const_expr(transpose_score_gradient):
                if const_expr(self.use_key_major_workspace):
                    begin = tile * self.padded_query_heads + inner * _LANES
                    mem_copy(
                        self.score_gradient_l1.next_write(),
                        score_gradient[begin : begin + _LANES, None],
                    )
                else:
                    mem_copy(
                        self.score_gradient_l1.next_write(),
                        tile_slice(score_gradient, (_LANES, _LANES), (inner, tile)),
                    )
                mem_copy(
                    self.score_gradient_l0a.next_write(),
                    self.score_gradient_l1.next_read().permute(1, 0),
                )
            else:
                if const_expr(self.use_key_major_workspace):
                    begin = inner * self.padded_query_heads + tile * _LANES
                    mem_copy(
                        self.score_gradient_l1.next_write(),
                        score_gradient[begin : begin + _LANES, None],
                    )
                else:
                    mem_copy(
                        self.score_gradient_l1.next_write(),
                        tile_slice(score_gradient, (_LANES, _LANES), (tile, inner)),
                    )
                mem_copy(
                    self.score_gradient_l0a.next_write(),
                    self.score_gradient_l1.next_read(),
                )
            mem_copy(
                self.operand_l1.next_write(),
                tile_slice(projection_operand, (_LANES, 128), (inner, 0)),
            )
            mem_copy(
                self.operand_l0b.next_write(), self.operand_l1.next_read().permute(1, 0)
            )
            accumulated_gradient = matmul(
                accumulated_gradient,
                self.score_gradient_l0a.next_read(),
                self.operand_l0b.next_read(),
                init=inner == first_reduction_tile,
            )
        begin = tile * _LANES
        extent = min(length - begin, _LANES)
        mem_copy(
            output[offset + begin : offset + begin + extent, None],
            self.accumulator.next_read()[:extent, None],
        )

    @jit
    def project_key(
        self, score_gradient, q_pad, dk, batch_descriptors, task, q_tiles, k_tiles
    ):
        b, tile = task // k_tiles, task % k_tiles
        padded_query_heads = q_pad.shape[1]
        start = dtypes.int32(batch_descriptors[b, 2])
        length = dtypes.int32(batch_descriptors[b, 3])
        if tile * _LANES < length:
            if const_expr(self.use_key_major_workspace):
                score = score_gradient[b, None, None].reshape(
                    (padded_query_heads * k_tiles, _LANES)
                )
            else:
                score = score_gradient[b, None, None].reshape(
                    (padded_query_heads, k_tiles * _LANES)
                )
            self.project(
                score,
                q_pad[b, None, None].reshape((padded_query_heads, 128)),
                dk,
                tile,
                start,
                length,
                True,
                0,
                q_tiles,
            )


@jit
def _zero_half(buffer):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=16)
        zero = rr.vdups(0.0, buffer.dtype, mask=mask)
        rr.vstore(buffer, 0, zero, mask)


@jit
def _add_partial(total, partial, valid):
    with vf(mode="simd"):
        mask, _ = rr.update_mask(valid, elem_bits=32)
        added = rr.vadd(rr.vload(total, 0), rr.vload(partial, 0), mask=mask)
        rr.vstore(total, 0, added, mask)


@jit
def _narrow_projection(packed, total):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        narrow = rr.vcast(rr.vload(total, 0), packed.dtype, mask=mask)
        rr.vstore_pack(packed, 0, narrow, mask, pack_mode=PackMode.B32_TO_B16)


@kernel
def _dense_kl_mix(
    q,
    k,
    head_weights,
    target,
    lse,
    query_descriptors,
    batch_descriptors,
    derivative,
    q_pad,
    k_pad,
    dq,
    dk,
    dw,
    softmax,
    partial_target_mass,
    partial_weight_gradient,
    partial_query_gradient,
    use_contiguous_query: Constexpr[bool],
    use_contiguous_key: Constexpr[bool],
    tiles_per_task: Constexpr[int],
    segments: Constexpr[int],
    key_projection_cores: Constexpr[int],
    use_key_major_workspace: Constexpr[bool],
    pair_query_rows: Constexpr[bool],
    split_key_columns: Constexpr[bool],
):
    q_capacity, heads, dim = q.shape
    batch = batch_descriptors.shape[0]
    output_width = target.shape[1]
    padded_query_heads, padded_key_rows = q_pad.shape[1], k_pad.shape[1]
    target_probabilities_flat = target.flatten()
    flat_probability_output = softmax.flatten()
    flat_score_gradient = derivative.flatten()
    row_major_score_gradient = derivative.reshape(
        (batch * padded_query_heads, padded_key_rows)
    )
    key_major_score_gradient = derivative.reshape(
        (batch * padded_query_heads * (padded_key_rows // _LANES), _LANES)
    )
    queries_per_tile = 2 if const_expr(pair_query_rows) else 1
    cube = _QueryKeyTile(
        heads * queries_per_tile, dim, q.dtype, pair_query_rows, split_key_columns
    )
    scores = RingBuffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((cube.padded_query_heads // queries_per_tile, _LANES)),
        depth=2,
    )
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    # This tile holds target values during scoring and partial sums during writeback.
    reduction_scratch = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    logits_gradient_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    probability_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    packed_operand = Buffer(MemLoc.UB, q.dtype, make_layout((128,)))
    score_gradient_ub = Buffer(MemLoc.UB, q.dtype, make_layout((heads, _LANES)))
    weights_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7) // 8 * 8,)))
    # Slot 0 holds the indexer LSE and slot 8 holds the full target mass.
    row_stats = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
    weight_gradient_ub = Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout(((heads + 7 + _LANES - 1) // _LANES * _LANES,)),
    )
    use_batched_target_reduction = const_expr(
        segments == 1 and (padded_key_rows >= 1024 or split_key_columns)
    )
    target_mass_ub = Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((512 if use_batched_target_reduction else _LANES,)),
    )
    block, blocks = get_block_idx(), get_block_num()
    span = tiles_per_task * _LANES
    if const_expr(segments > 1):
        # A split row uses the same full-row target mass in every segment.
        if get_subblock_id() == 0:
            for task in range(block, q_capacity * segments, blocks):
                row = task // segments
                begin = (task % segments) * span
                end = min(begin + span, dtypes.int32(query_descriptors[row, 2]))
                _clear_row(row_stats, weight_gradient_ub)
                for key_offset in range(begin, end, _LANES):
                    valid = min(end - key_offset, _LANES)
                    start = row * output_width + key_offset
                    mem_copy(
                        reduction_scratch[:valid],
                        target_probabilities_flat[start : start + valid],
                    )
                    _accumulate_target_mass(reduction_scratch, row_stats, valid)
                mem_copy(partial_target_mass[task : task + 1], row_stats[8:9])
        vec_sync_block_arrive(PIPE.MTE3, 12, mode=0)
        vec_sync_block_wait(PIPE.MTE2, 12, mode=0)

    # Score each query and write the low-precision gradient for dQ and dK.
    for task in range(block, (q_capacity // queries_per_tile) * segments, blocks):
        query_tile_start = (task // segments) * queries_per_tile
        query_row = (
            query_tile_start + get_subblock_id()
            if const_expr(pair_query_rows)
            else query_tile_start
        )
        begin = (task % segments) * span
        end = min(begin + span, padded_key_rows)
        batch_index = dtypes.int32(query_descriptors[query_tile_start, 0])
        row = dtypes.int32(query_descriptors[query_tile_start, 1])
        active = min(end, dtypes.int32(query_descriptors[query_tile_start, 2]))
        key_start = dtypes.int32(batch_descriptors[batch_index, 2])
        first_score_head = batch_index * padded_query_heads + row * heads
        score_gradient_offset = first_score_head * padded_key_rows
        if const_expr(pair_query_rows or split_key_columns) or get_subblock_id() == 0:
            mem_copy(weights_ub[:heads], head_weights[query_row, None].flatten())
            mem_copy(row_stats[:1], lse[query_row : query_row + 1])
            _clear_row(row_stats, weight_gradient_ub)
            if const_expr(segments == 1):
                if use_batched_target_reduction:
                    for key_offset in range(0, active, 512):
                        valid = min(active - key_offset, 512)
                        start = query_row * output_width + key_offset
                        mem_copy(
                            target_mass_ub[:valid],
                            target_probabilities_flat[start : start + valid],
                        )
                        _accumulate_target_mass_tile(target_mass_ub, row_stats, valid)
                else:
                    for key_offset in range(0, active, _LANES):
                        valid = min(active - key_offset, _LANES)
                        start = query_row * output_width + key_offset
                        mem_copy(
                            reduction_scratch[:valid],
                            target_probabilities_flat[start : start + valid],
                        )
                        _accumulate_target_mass(reduction_scratch, row_stats, valid)
            else:
                start = query_row * segments
                mem_copy(
                    reduction_scratch[:segments],
                    partial_target_mass[start : start + segments],
                )
                _accumulate_target_mass(reduction_scratch, row_stats, segments)
        if active > begin:
            if const_expr(pair_query_rows):
                cube.load_query_tile(
                    q[
                        query_tile_start : query_tile_start + queries_per_tile,
                        None,
                        None,
                    ].reshape((heads * queries_per_tile, dim))
                )
            else:
                cube.load_query_tile(q[query_row, None, None].reshape((heads, dim)))
            query = cube.query_l1.next_read()
            for key_offset in range(begin, active, cube.key_width):
                valid_cube_keys = min(active - key_offset, cube.key_width)
                cube.compute_score_tile(
                    k[
                        key_start + key_offset : key_start
                        + key_offset
                        + valid_cube_keys,
                        None,
                    ],
                    valid_cube_keys,
                    scores,
                    query,
                )
                if (
                    const_expr(pair_query_rows or split_key_columns)
                    or get_subblock_id() == 0
                ):
                    key_pos = (
                        key_offset + get_subblock_id() * _LANES
                        if const_expr(split_key_columns)
                        else key_offset
                    )
                    valid = _LANES if const_expr(split_key_columns) else valid_cube_keys
                    tile = scores.next_read()
                    start = query_row * output_width + key_pos
                    mem_copy(
                        reduction_scratch[:valid],
                        target_probabilities_flat[start : start + valid],
                    )
                    if const_expr(use_key_major_workspace and heads >= 32):
                        _weighted_logits_parallel(
                            logits, tile.flatten(), weights_ub, heads
                        )
                    else:
                        _weighted_logits(logits, tile.flatten(), weights_ub, heads)
                    _probability_delta(
                        logits,
                        reduction_scratch,
                        row_stats,
                        probability_ub,
                        logits_gradient_ub,
                        valid,
                        8,
                        use_key_major_workspace,
                    )
                    mem_copy(
                        flat_probability_output[start : start + valid],
                        probability_ub[:valid],
                    )
                    _write_score_and_weight_gradients(
                        tile.flatten(),
                        logits_gradient_ub,
                        weights_ub,
                        score_gradient_ub.flatten(),
                        weight_gradient_ub,
                        valid,
                        heads,
                        use_key_major_workspace,
                    )
                    if const_expr(use_key_major_workspace):
                        output_row = (
                            row + get_subblock_id()
                            if const_expr(pair_query_rows)
                            else row
                        )
                        first = (
                            batch_index * (padded_key_rows // _LANES)
                            + key_pos // _LANES
                        ) * padded_query_heads + output_row * heads
                        mem_copy(
                            key_major_score_gradient[first : first + heads, None],
                            score_gradient_ub,
                        )
                    else:
                        mem_copy(
                            row_major_score_gradient[
                                first_score_head : first_score_head + heads,
                                key_offset : key_offset + _LANES,
                            ],
                            score_gradient_ub,
                        )
        if const_expr(pair_query_rows or split_key_columns) or get_subblock_id() == 0:
            if const_expr(not use_key_major_workspace):
                padded_active = (active + _LANES - 1) // _LANES * _LANES
                if padded_active < end:
                    _zero_half(packed_operand)
                    for head in range(heads):
                        for key_offset in range(max(begin, padded_active), end, _LANES):
                            grad_start = (
                                score_gradient_offset
                                + head * padded_key_rows
                                + key_offset
                            )
                            mem_copy(
                                flat_score_gradient[grad_start : grad_start + _LANES],
                                packed_operand[:_LANES],
                            )
            if const_expr(split_key_columns):
                start = (query_row * 2 + get_subblock_id()) * heads
                mem_copy(
                    partial_weight_gradient[start : start + heads],
                    weight_gradient_ub[:heads],
                )
            elif const_expr(segments == 1):
                if active < output_width:
                    _zero_fp32_tile(probability_ub)
                    for key_offset in range(active, output_width, _LANES):
                        valid = min(output_width - key_offset, _LANES)
                        start = query_row * output_width + key_offset
                        mem_copy(
                            flat_probability_output[start : start + valid],
                            probability_ub[:valid],
                        )
                mem_copy(dw[query_row, None].flatten(), weight_gradient_ub[:heads])
            else:
                start = task * heads
                mem_copy(
                    partial_weight_gradient[start : start + heads],
                    weight_gradient_ub[:heads],
                )

    if get_subblock_id() == 0:
        # Materialize padded operands only when a batch cannot use a direct view.
        if const_expr(not use_contiguous_query):
            for task in range(block, batch * padded_query_heads, blocks):
                batch_index, row = task // padded_query_heads, task % padded_query_heads
                start = dtypes.int32(batch_descriptors[batch_index, 0])
                capacity = dtypes.int32(batch_descriptors[batch_index, 1]) * heads
                if row < capacity:
                    query_row = start + row // heads
                    if dtypes.int32(query_descriptors[query_row, 2]) > 0:
                        mem_copy(
                            packed_operand, q[query_row, row % heads, None].flatten()
                        )
                    else:
                        _zero_half(packed_operand)
                else:
                    _zero_half(packed_operand)
                    for key_offset in range(0, padded_key_rows, _LANES):
                        grad_start = task * padded_key_rows + key_offset
                        mem_copy(
                            flat_score_gradient[grad_start : grad_start + _LANES],
                            packed_operand[:_LANES],
                        )
                mem_copy(q_pad[batch_index, row, None].flatten(), packed_operand)
        if const_expr(not use_contiguous_key):
            key_tile = Buffer(MemLoc.UB, k.dtype, make_layout((_LANES, dim)))
            packed_keys = k_pad.reshape((batch * padded_key_rows, dim))
            tiles = padded_key_rows // _LANES
            for task in range(block, batch * tiles, blocks):
                batch_index, row = task // tiles, (task % tiles) * _LANES
                start = dtypes.int32(batch_descriptors[batch_index, 2]) + row
                valid = max(
                    0,
                    min(_LANES, dtypes.int32(batch_descriptors[batch_index, 4]) - row),
                )
                if valid > 0:
                    mem_copy(key_tile[:valid, None], k[start : start + valid, None])
                for tail in range(valid, _LANES):
                    _zero_half(key_tile[tail, None].flatten())
                destination = task * _LANES
                mem_copy(
                    packed_keys[destination : destination + _LANES, None], key_tile
                )

    # Every AIV finishes the GM stores before a Cube can read any derivative tile.
    vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
    if const_expr(split_key_columns):
        vec_sync_block_wait(PIPE.MTE2, 14, mode=0)
        vec_sync_block_arrive(PIPE.MTE2, 15, mode=2)
    else:
        vec_sync_block_wait(PIPE.MTE3, 14, mode=0)
        vec_sync_block_arrive(PIPE.MTE3, 15, mode=2)
    cube_sync_block_wait(PIPE.MTE2, 15, mode=2)

    depth = (
        2
        if const_expr(
            use_contiguous_query
            and use_contiguous_key
            and segments == 1
            and max(padded_query_heads, padded_key_rows) >= 512
        )
        else 1
    )
    projection = _GradientProjectionTile(
        q.dtype, depth, use_key_major_workspace, padded_query_heads
    )
    q_tiles, k_tiles = padded_query_heads // _LANES, padded_key_rows // _LANES
    q_tasks = batch * q_tiles * segments
    k_tasks = batch * k_tiles
    # Keep short dQ tiles off the owners of long dK projections.
    if block >= key_projection_cores:
        for task in range(
            block - key_projection_cores, q_tasks, blocks - key_projection_cores
        ):
            group, tile = task // q_tiles, task % q_tiles
            batch_index, segment = group // segments, group % segments
            start = dtypes.int32(batch_descriptors[batch_index, 0]) * heads
            length = dtypes.int32(batch_descriptors[batch_index, 1]) * heads
            if tile * _LANES < length:
                if const_expr(use_key_major_workspace):
                    score = derivative[batch_index, None, None].reshape(
                        (padded_query_heads * k_tiles, _LANES)
                    )
                else:
                    score = derivative[batch_index, None, None].reshape(
                        (padded_query_heads, padded_key_rows)
                    )
                value = k_pad[batch_index, None, None].reshape((padded_key_rows, dim))
                if const_expr(segments == 1):
                    projection.project(
                        score, value, dq, tile, start, length, False, 0, k_tiles
                    )
                else:
                    first = segment * tiles_per_task
                    last = min(first + tiles_per_task, k_tiles)
                    projection.project(
                        score,
                        value,
                        partial_query_gradient,
                        tile,
                        group * padded_query_heads,
                        length,
                        False,
                        first,
                        last,
                    )

    if const_expr(segments > 1):
        cube_sync_block_arrive(PIPE.FIXPIPE, 10, mode=0)
        cube_sync_block_wait(PIPE.FIXPIPE, 10, mode=0)
        cube_sync_block_arrive(PIPE.FIXPIPE, 11, mode=2)
        vec_sync_block_wait(PIPE.MTE2, 11, mode=2)
        if get_subblock_id() == 0:
            dq_flat = dq.flatten()
            partial_flat = partial_query_gradient.flatten()
            for task in range(block, q_capacity * heads, blocks):
                query_row = task // heads
                batch_index = dtypes.int32(query_descriptors[query_row, 0])
                row = (
                    dtypes.int32(query_descriptors[query_row, 1]) * heads + task % heads
                )
                for col in range(0, dim, _LANES):
                    _zero_fp32_tile(probability_ub)
                    for segment in range(segments):
                        start = (
                            (batch_index * segments + segment) * padded_query_heads
                            + row
                        ) * dim + col
                        mem_copy(
                            reduction_scratch, partial_flat[start : start + _LANES]
                        )
                        _add_partial(probability_ub, reduction_scratch, _LANES)
                    _narrow_projection(packed_operand, probability_ub)
                    start = task * dim + col
                    mem_copy(dq_flat[start : start + _LANES], packed_operand[:_LANES])
    if const_expr(segments > 1 or split_key_columns):
        if get_subblock_id() == 0:
            weight_segments = 2 if const_expr(split_key_columns) else segments
            dw_flat = dw.flatten()
            for row in range(block, q_capacity, blocks):
                for col in range(0, heads, _LANES):
                    valid = min(heads - col, _LANES)
                    _zero_fp32_tile(probability_ub)
                    for segment in range(weight_segments):
                        start = (row * weight_segments + segment) * heads + col
                        mem_copy(
                            reduction_scratch[:valid],
                            partial_weight_gradient[start : start + valid],
                        )
                        _add_partial(probability_ub, reduction_scratch, valid)
                    start = row * heads + col
                    mem_copy(dw_flat[start : start + valid], probability_ub[:valid])

    if const_expr(key_projection_cores == 0):
        for task in range(block, k_tasks, blocks):
            projection.project_key(
                derivative, q_pad, dk, batch_descriptors, task, q_tiles, k_tiles
            )
    else:
        if block < key_projection_cores:
            for task in range(block, k_tasks, key_projection_cores):
                projection.project_key(
                    derivative, q_pad, dk, batch_descriptors, task, q_tiles, k_tiles
                )


@lru_cache(maxsize=128)
def _kl_mix_program(
    shapes,
    dtype,
    blocks,
    use_contiguous_query,
    use_contiguous_key,
    tiles_per_task,
    segments,
    key_projection_cores=0,
    use_key_major_workspace=False,
    pair_query_rows=False,
    split_key_columns=False,
):
    @host
    def launch(
        q,
        k,
        w,
        target,
        lse,
        query_descriptors,
        batch_descriptors,
        derivative,
        q_pad,
        k_pad,
        dq,
        dk,
        dw,
        softmax,
        partial_target_mass,
        partial_weight_gradient,
        partial_query_gradient,
    ):
        _dense_kl_mix[blocks](
            q,
            k,
            w,
            target,
            lse,
            query_descriptors,
            batch_descriptors,
            derivative,
            q_pad,
            k_pad,
            dq,
            dk,
            dw,
            softmax,
            partial_target_mass,
            partial_weight_gradient,
            partial_query_gradient,
            use_contiguous_query,
            use_contiguous_key,
            tiles_per_task,
            segments,
            key_projection_cores,
            use_key_major_workspace,
            pair_query_rows,
            split_key_columns,
        )

    low = _DTYPES[dtype]
    types = (
        (low, low)
        + (dtypes.float32,) * 3
        + (dtypes.int32,) * 2
        + (low,) * 5
        + (dtypes.float32,) * 5
    )
    return compile(
        launch,
        *(TensorSpec(shape, value_type) for shape, value_type in zip(shapes, types)),
    )


def _run_fused_kl_gradient(
    q,
    k,
    w,
    target,
    lse,
    blocks,
    batch_descriptors,
    query_descriptors,
    padded_query_heads,
    padded_key_rows,
):
    heads, dim = q.shape[-2:]
    batch = len(batch_descriptors)
    q_capacity = len(query_descriptors)
    key_capacity = k.numel() // dim
    width = target.shape[-1]
    query = q.reshape(q_capacity, heads, dim).contiguous()
    key = k.reshape(key_capacity, dim).contiguous()
    use_contiguous_query = all(
        item[1] * heads == padded_query_heads for item in batch_descriptors
    ) and all(item[2] > 0 for item in query_descriptors)
    use_contiguous_key = all(
        item[3] == item[4] == padded_key_rows for item in batch_descriptors
    )
    tiles_per_task, segments = padded_key_rows // _LANES, 1
    full_keys = (
        use_contiguous_key
        and width == padded_key_rows
        and all(item[2] == width for item in query_descriptors)
    )
    if full_keys:
        tiles_per_task, segments = _key_partition(
            q_capacity, width, min(blocks, 16), 16
        )
    key_projection_cores = 0
    if segments == 1 and use_contiguous_query and use_contiguous_key and blocks >= 2:
        q_tiles, k_tiles = padded_query_heads // _LANES, padded_key_rows // _LANES
        q_tasks, k_tasks = batch * q_tiles, batch * k_tiles
        proposed_key_cores = min(k_tasks, max(blocks // 2, blocks - q_tasks))
        # Use contraction tiles as a work estimate before changing the projection schedule.
        serial_work = (q_tasks + blocks - 1) // blocks * k_tiles + (
            k_tasks + blocks - 1
        ) // blocks * q_tiles
        query_cores = blocks - proposed_key_cores
        concurrent_work = max(
            (q_tasks + query_cores - 1) // query_cores * k_tiles,
            (k_tasks + proposed_key_cores - 1) // proposed_key_cores * q_tiles,
        )
        if concurrent_work < serial_work:
            key_projection_cores = proposed_key_cores
    use_key_major_workspace = (
        full_keys
        and use_contiguous_query
        and padded_query_heads >= 512
        and padded_key_rows >= 256
    )
    pair_query_rows = (
        use_key_major_workspace
        and segments == 1
        and 16 <= heads <= 32
        and heads % 16 == 0
        and q_capacity >= 2 * blocks
        and all(item[1] % 2 == 0 for item in batch_descriptors)
    )
    split_key_columns = (
        use_key_major_workspace
        and segments == 1
        and heads >= 112
        and padded_key_rows % 128 == 0
        and 2 * q_capacity <= blocks
    )
    # Group the derivative rows by Key tile so both projections read contiguous panels.
    derivative_shape = (
        (batch, (padded_key_rows // _LANES) * padded_query_heads, _LANES)
        if use_key_major_workspace
        else (batch, padded_query_heads, padded_key_rows)
    )
    derivative = q.new_empty(derivative_shape)
    q_pad = (
        query.view(batch, padded_query_heads, dim)
        if use_contiguous_query
        else q.new_empty((batch, padded_query_heads, dim))
    )
    k_pad = (
        key.view(batch, padded_key_rows, dim)
        if use_contiguous_key
        else k.new_empty((batch, padded_key_rows, dim))
    )
    dq = q.new_empty((q_capacity * heads, dim))
    dk = k.new_empty((key_capacity, dim))
    dw = w.new_empty((q_capacity, heads))
    probability = target.new_empty((q_capacity, width))
    partial_target_mass = (
        probability if segments == 1 else target.new_empty(q_capacity * segments)
    )
    weight_segments = 2 if split_key_columns else segments
    partial_weight_gradient = (
        probability
        if weight_segments == 1
        else target.new_empty(q_capacity * weight_segments * heads)
    )
    partial_query_gradient = (
        probability
        if segments == 1
        else target.new_empty((batch * segments * padded_query_heads, dim))
    )
    kernel_args = (
        query,
        key,
        w.reshape(q_capacity, heads).contiguous(),
        target.reshape(q_capacity, width).contiguous(),
        lse.flatten().contiguous(),
        torch.tensor(query_descriptors, dtype=torch.int32, device=q.device),
        torch.tensor(batch_descriptors, dtype=torch.int32, device=q.device),
        derivative,
        q_pad,
        k_pad,
        dq,
        dk,
        dw,
        probability,
        partial_target_mass,
        partial_weight_gradient,
        partial_query_gradient,
    )
    _kl_mix_program(
        _shapes(*kernel_args),
        q.dtype,
        blocks,
        use_contiguous_query,
        use_contiguous_key,
        tiles_per_task,
        segments,
        key_projection_cores,
        use_key_major_workspace,
        pair_query_rows,
        split_key_columns,
    )(*kernel_args)
    return (
        dq.reshape(q.shape),
        dk.reshape(k.shape),
        dw.reshape(w.shape),
        probability.reshape(target.shape),
    )


@jit
def _head_gradient(scores, delta, weights, head, score_gradient, weight_gradient):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        head_scores = rr.vload(scores, 0)
        positive = rr.vgts(head_scores, 0.0, mask=full)
        logits_gradient = rr.vload(delta, 0)
        derivative = rr.vmul(
            logits_gradient, rr.vload_broadcast(weights, head), mask=full
        )
        rr.vstore(
            score_gradient, 0, rr.vselect(derivative, zero, cond_mask=positive), full
        )
        product = rr.vmul(
            logits_gradient, rr.vmaxs(head_scores, 0.0, mask=full), mask=full
        )
        rr.vstore_first(weight_gradient, 0, rr.vreduce_sum(product, mask=full))


@kernel
def _backprop(scores, weights, target, params, lengths, softmax, dqk, dw):
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_scores = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_target = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    logits_gradient_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_probability = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    score_gradient_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_weights = Buffer(MemLoc.UB, dtypes.float32, make_layout((weights.shape[1],)))
    row_stats_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    weight_gradient_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    tiles = scores.shape[2] // _LANES
    for task in range(get_block_idx(), scores.shape[0] * tiles, get_block_num()):
        row, tile = task // tiles, task % tiles
        valid = max(0, min(dtypes.int32(lengths[row]) - tile * _LANES, _LANES))
        mem_copy(local_weights, weights[row, None].flatten())
        mem_copy(row_stats_ub, params[row, None].flatten())
        mem_copy(
            local_target, tile_slice(target[row, None].flatten(), (_LANES,), (tile,))
        )
        _zero_fp32_tile(logits)
        for head in range(scores.shape[1]):
            mem_copy(
                local_scores,
                tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)),
            )
            _add_weighted_head_logits(logits, local_scores, local_weights, head)
        _probability_delta(
            logits,
            local_target,
            row_stats_ub,
            local_probability,
            logits_gradient_ub,
            valid,
        )
        mem_copy(
            tile_slice(softmax[row, None].flatten(), (_LANES,), (tile,)),
            local_probability,
        )
        for head in range(scores.shape[1]):
            mem_copy(
                local_scores,
                tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)),
            )
            _head_gradient(
                local_scores,
                logits_gradient_ub,
                local_weights,
                head,
                score_gradient_ub,
                weight_gradient_ub,
            )
            mem_copy(
                tile_slice(dqk[row, head, None].flatten(), (_LANES,), (tile,)),
                score_gradient_ub,
            )
            mem_copy(
                tile_slice(dw[row, head, None].flatten(), (1,), (tile,)),
                tile_slice(weight_gradient_ub, (1,), (0,)),
            )


@lru_cache(maxsize=128)
def _backprop_program(shapes, blocks):
    @host
    def launch(scores, weights, target, params, lengths, softmax, dqk, dw):
        _backprop[blocks](scores, weights, target, params, lengths, softmax, dqk, dw)

    types = (dtypes.float32,) * 4 + (dtypes.int32,) + (dtypes.float32,) * 3
    return compile(
        launch, *(TensorSpec(shape, dtype) for shape, dtype in zip(shapes, types))
    )


def _grad_metadata_words(total, cores):
    per_core = (total + cores - 1) // cores
    return [total, per_core, per_core - 1, per_core * cores - total, min(total, cores)]


def dense_lightning_indexer_kl_loss_grad_metadata(
    q,
    k,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    layout_q="TND",
    layout_k="TND",
    mask_mode=0,
    cmp_ratio=1,
):
    """Build the Ascend 950 gradient task-distribution header."""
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
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(_grad_metadata_words(sum(row[2] for row in rows), cores), q.device)


def dense_lightning_indexer_kl_loss_grad(
    q,
    k,
    w,
    attn_softmax_l1_norm,
    softmax_lse,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    metadata=None,
    layout_q="TND",
    layout_k="TND",
    mask_mode=0,
    cmp_ratio=1,
):
    """Return dq, dk, FP32 dw and FP32 indexer softmax in dense key order."""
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
    if q.shape[-1] != 128:
        raise ValueError("indexer head dim must be 128")
    if w.shape != q.shape[:-1] or w.dtype != torch.float32 or w.device != q.device:
        raise ValueError("w must be FP32 with the query shape excluding D")
    lse_shape = (q.shape[0], 1, q.shape[1]) if layout_q == "BSND" else (1, q.shape[0])
    if (
        softmax_lse.shape != lse_shape
        or softmax_lse.dtype != torch.float32
        or softmax_lse.device != q.device
    ):
        raise ValueError(
            f"softmax_lse must be FP32 with shape {lse_shape} on the query device"
        )
    width = k.shape[-3] if layout_q == "BSND" else attn_softmax_l1_norm.shape[-1]
    expected_shape = (*q.shape[:-2], 1, width)
    if (
        attn_softmax_l1_norm.shape != expected_shape
        or attn_softmax_l1_norm.dtype != torch.float32
        or attn_softmax_l1_norm.device != q.device
        or any(width < row[3] for row in rows)
    ):
        raise ValueError("attn_softmax_l1_norm must be FP32 in dense query/key layout")
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected_header = _grad_metadata_words(
        sum(row[2] for row in rows), platform.cube_core_num
    )
    _, _, _, _, active_cube_cores = _consume_metadata(
        metadata, expected_header, q.device
    )
    vector_cores = min(platform.vector_core_num, 2 * active_cube_cores)
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    w_flat = w.reshape(-1, w.shape[-1])
    lse = softmax_lse.reshape(-1)
    target_rows = attn_softmax_l1_norm.reshape(q_flat.shape[0], width)
    if active_cube_cores and k_flat.shape[0]:
        # Batch descriptors store the physical Q and K regions followed by used Key length.
        end_offsets = [(row[0], row[1]) for row in rows[1:]] + [
            (q_flat.shape[0], k_flat.shape[0])
        ]
        batch_descriptors = [
            (q_start, q_end - q_start, k_start, k_end - k_start, k_len)
            for (q_start, k_start, _, k_len, _), (q_end, k_end) in zip(
                rows, end_offsets
            )
        ]
        q_rows = max(batch[1] for batch in batch_descriptors) * q.shape[-2]
        k_rows = max(batch[3] for batch in batch_descriptors)
        padded_query_heads = (q_rows + _LANES - 1) // _LANES * _LANES
        padded_key_rows = (k_rows + _LANES - 1) // _LANES * _LANES
        # The fused path retains packed score gradients until dK is complete.
        # Bound that workspace, then stream larger calls through the tiled path.
        if (
            len(batch_descriptors)
            * padded_query_heads
            * padded_key_rows
            * q.element_size()
            <= 64 * 1024 * 1024
        ):
            # A query descriptor uses a batch index, local row and valid Key count.
            query_descriptors = []
            for batch, (
                (_, _, q_len, k_len, residual),
                (_, q_capacity, _, _, _),
            ) in enumerate(zip(rows, batch_descriptors)):
                lengths = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
                lengths.extend([0] * (q_capacity - q_len))
                query_descriptors.extend(
                    (batch, row, active) for row, active in enumerate(lengths)
                )
            projection_tiles = sum(
                (batch[1] * q.shape[-2] + _LANES - 1) // _LANES
                + (batch[3] + _LANES - 1) // _LANES
                for batch in batch_descriptors
            )
            blocks = min(
                platform.cube_core_num, max(active_cube_cores, projection_tiles)
            )
            return _run_fused_kl_gradient(
                q,
                k,
                w,
                attn_softmax_l1_norm,
                softmax_lse,
                blocks,
                batch_descriptors,
                query_descriptors,
                padded_query_heads,
                padded_key_rows,
            )
    # Reuse the same derivative and projection math on bounded Query chunks.
    dq = torch.zeros_like(q_flat)
    dk = torch.zeros_like(k_flat, dtype=torch.float32)
    dw = torch.zeros_like(w_flat)
    softmax = torch.zeros_like(target_rows)
    for q_start, k_start, q_len, k_len, residual in rows:
        if q_len == 0 or k_len == 0:
            continue
        lengths = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
        padded_key_width = (k_len + _LANES - 1) // _LANES * _LANES
        key = torch.nn.functional.pad(
            k_flat[k_start : k_start + k_len].float(),
            (0, 0, 0, padded_key_width - k_len),
        )
        key_columns = torch.arange(padded_key_width, dtype=torch.int32, device=q.device)
        for offset in range(0, q_len, 32):
            end = min(offset + 32, q_len)
            start, stop = q_start + offset, q_start + end
            query = q_flat[start:stop].float()
            weights = torch.nn.functional.pad(
                w_flat[start:stop], (0, (-w.shape[-1]) % 8)
            )
            active = torch.tensor(
                lengths[offset:end], dtype=torch.int32, device=q.device
            )
            target = torch.nn.functional.pad(
                target_rows[start:stop, :k_len], (0, padded_key_width - k_len)
            )
            mass = target.masked_fill(key_columns[None, :] >= active[:, None], 0).sum(
                dim=1
            )
            safe_lse = lse[start:stop].masked_fill(active == 0, 0)
            row_stats = torch.nn.functional.pad(
                torch.stack((safe_lse, mass), dim=1), (0, 6)
            )
            scores = _matmul(query, key, platform.cube_core_num).contiguous()
            score_gradient = torch.empty(
                scores.shape, dtype=torch.float32, device=q.device
            )
            partial_weight_gradient = torch.empty(
                (*query.shape[:-1], padded_key_width // _LANES),
                dtype=torch.float32,
                device=q.device,
            )
            probabilities = torch.empty_like(target)
            kernel_args = (
                scores,
                weights,
                target,
                row_stats,
                active,
                probabilities,
                score_gradient,
                partial_weight_gradient,
            )
            _backprop_program(
                _shapes(*kernel_args),
                min(vector_cores, (stop - start) * padded_key_width // _LANES),
            )(*kernel_args)
            rounded_score_gradient = score_gradient.to(q.dtype).float()
            dq[start:stop].copy_(
                _matmul(rounded_score_gradient, key.T, platform.cube_core_num).to(
                    q.dtype
                )
            )
            reduction = query.shape[0] * query.shape[1]
            reduction_pad = (-reduction) % _LANES
            grad_by_key = torch.nn.functional.pad(
                rounded_score_gradient.reshape(reduction, padded_key_width).T,
                (0, reduction_pad),
            )
            query_by_dim = torch.nn.functional.pad(
                query.reshape(reduction, query.shape[-1]).T,
                (0, reduction_pad),
            )
            key_grad = _matmul(
                grad_by_key,
                query_by_dim,
                platform.cube_core_num,
            )
            dk[k_start : k_start + k_len].add_(key_grad[:k_len])
            dw[start:stop] = partial_weight_gradient.sum(dim=-1)
            softmax[start:stop, :k_len] = probabilities[:, :k_len]
    return (
        dq.reshape(q.shape),
        dk.to(k.dtype).reshape(k.shape),
        dw.reshape(w.shape),
        softmax.reshape(expected_shape),
    )
