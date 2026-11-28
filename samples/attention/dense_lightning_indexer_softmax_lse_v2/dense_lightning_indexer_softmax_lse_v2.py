# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Dense Lightning Indexer log-sum-exp.

Reference implementation: cann/ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f.
"""

from functools import lru_cache
from types import SimpleNamespace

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
    copy_options,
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
from cannbotdsl.ops.sync import vec_sync_block_arrive, vec_sync_block_wait
from cannbotdsl.tensor import tile_slice

from samples.matmul.batch_matmul.batch_matmul import (
    BatchMatmulKernel,
    BatchMatmulTiling,
)


_LANES = 64
_NEGATIVE_MAX = -3.4028234663852886e38
_DTYPES = {
    torch.float16: dtypes.float16,
    torch.bfloat16: dtypes.bfloat16,
    torch.float32: dtypes.float32,
}


@jit
def _init_online_lse(online_lse_state, lse_ub):
    # The running maximum and shifted sum occupy separate 32-byte slots.
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        empty_row_lse = rr.vdups(_NEGATIVE_MAX, dtypes.float32, mask=mask)
        rr.vstore_first(online_lse_state, 0, empty_row_lse)
        rr.vstore_first(online_lse_state, 8, rr.vdups(0.0, dtypes.float32, mask=mask))
        rr.vstore_first(lse_ub, 0, empty_row_lse)


@jit
def _zero_fp32_tile(logits):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        rr.vstore(logits, 0, rr.vdups(0.0, dtypes.float32, mask=mask), mask)


@jit
def _add_weighted_head_logits(logits, scores, weights, head):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        positive = rr.vmaxs(rr.vload(scores, 0), 0.0, mask=mask)
        weighted = rr.vmul(positive, rr.vload_broadcast(weights, head), mask=mask)
        rr.vstore(logits, 0, rr.vadd(rr.vload(logits, 0), weighted, mask=mask), mask)


@jit
def _accumulate_weighted_scores(scores, weights, heads, mask):
    logits = rr.vdups(0.0, dtypes.float32, mask=mask)
    for head in tuple(range(heads)):
        positive_score = rr.vmaxs(rr.vload(scores, head * _LANES), 0.0, mask=mask)
        logits = rr.vmadd(
            positive_score, rr.vload_broadcast(weights, head), logits, mask=mask
        )
    return logits


@jit
def _weighted_logits(logits, scores, weights, heads):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        rr.vstore(
            logits, 0, _accumulate_weighted_scores(scores, weights, heads, mask), mask
        )


@jit
def _merge_lse_values(values, online_lse_state, valid, mask):
    # Express both sums relative to the merged maximum before adding them.
    valid_mask, _ = rr.update_mask(valid, elem_bits=32)
    tile_max = rr.vdup(rr.vreduce_max(values, mask=valid_mask), mask=mask)
    running_max = rr.vload_broadcast(online_lse_state, 0)
    merged_max = rr.vmax(running_max, tile_max, mask=mask)
    running_sum = rr.vload_broadcast(online_lse_state, 8)
    rescaled_sum = rr.vmul(
        running_sum, rr.vexp_sub(running_max, merged_max, mask=mask), mask=mask
    )
    tile_sum = rr.vreduce_sum(
        rr.vexp_sub(values, merged_max, mask=valid_mask), mask=valid_mask
    )
    rr.vstore_first(online_lse_state, 8, rr.vadd(rescaled_sum, tile_sum, mask=mask))
    rr.vstore_first(online_lse_state, 0, merged_max)


@jit
def _merge_partial_lse(partial_lse_ub, online_lse_state, valid):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        _merge_lse_values(rr.vload(partial_lse_ub, 0), online_lse_state, valid, mask)


@jit
def _update_lse_from_score_tile(scores, weights, online_lse_state, heads, valid):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        logits = _accumulate_weighted_scores(scores, weights, heads, mask)
        _merge_lse_values(logits, online_lse_state, valid, mask)


@jit
def _store_online_lse(online_lse_state, lse_ub):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        log_sum = rr.vlog(rr.vload_broadcast(online_lse_state, 8), mask=mask)
        lse = rr.vadd(rr.vload_broadcast(online_lse_state, 0), log_sum, mask=mask)
        rr.vstore_first(lse_ub, 0, lse)


class _QueryKeyTile:
    """Stage Q and K on Cube and publish FP32 scores to Vector."""

    def __init__(
        self, heads, dim, dtype, pair_query_rows=False, split_key_columns=False
    ):
        self.query_heads = heads
        self.padded_query_heads = (heads + 15) // 16 * 16
        self.head_dim = dim
        self.pair_query_rows = pair_query_rows
        self.split_key_columns = split_key_columns
        self.key_width = 128 if split_key_columns else _LANES
        self.query_l1 = RingBuffer(
            MemLoc.L1, dtype, make_layout((self.padded_query_heads, dim)), depth=1
        )
        self.key_l1 = RingBuffer(
            MemLoc.L1,
            dtype,
            make_layout((self.key_width, dim)),
            depth=1 if split_key_columns else 2,
        )
        # A tile with more than 64 padded heads uses one L0A slot.
        depth = 2 if self.padded_query_heads <= 64 else 1
        self.query_l0a = RingBuffer(
            MemLoc.L0A, dtype, make_layout((self.padded_query_heads, 128)), depth=depth
        )
        self.key_l0b = RingBuffer(
            MemLoc.L0B,
            dtype,
            make_layout((self.key_width, 128)),
            depth=1 if split_key_columns else 2,
        )
        self.scores_l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.padded_query_heads, self.key_width)),
            depth=1 if split_key_columns else 2,
        )

    @jit
    def load_query_tile(self, source):
        mem_copy(self.query_l1.next_write()[: self.query_heads, None], source)

    @jit
    def compute_score_tile(self, source, valid, scores, query):
        mem_copy(self.key_l1.next_write()[:valid, None], source)
        self.multiply_query_key_tiles(scores, query)

    @jit
    def multiply_query_key_tiles(self, scores, query):
        key = self.key_l1.next_read()
        accumulator = self.scores_l0c.next_write()
        for dim_tile in tuple(range(self.head_dim // 128)):
            mem_copy(
                self.query_l0a.next_write(),
                tile_slice(query, (self.padded_query_heads, 128), (0, dim_tile)),
            )
            mem_copy(
                self.key_l0b.next_write(),
                tile_slice(key, (self.key_width, 128), (0, dim_tile)),
            )
            accumulator = matmul(
                accumulator,
                self.query_l0a.next_read(),
                self.key_l0b.next_read(),
                init=dim_tile == 0,
            )
        score_tile = self.scores_l0c.next_read()
        if const_expr(self.pair_query_rows):
            mem_copy(scores.next_write(), score_tile.partition(dim=0))
        elif const_expr(self.split_key_columns):
            mem_copy(scores.next_write(), score_tile.partition(dim=1))
        else:
            mem_copy(
                scores.next_write(), score_tile, options=copy_options(dst_subblock=0)
            )


@kernel
def _indexer_lse_mix(
    q,
    k,
    weights,
    descriptors,
    output,
    partial_lse,
    tiles_per_task: Constexpr[int],
    segments: Constexpr[int],
    pair_query_rows: Constexpr[bool],
):
    heads = q.shape[1]
    rows_per_tile = 2 if const_expr(pair_query_rows) else 1
    cube = _QueryKeyTile(heads * rows_per_tile, q.shape[2], q.dtype, pair_query_rows)
    scores = RingBuffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((cube.padded_query_heads // rows_per_tile, _LANES)),
        depth=2,
    )
    partial_lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    weights_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7) // 8 * 8,)))
    online_lse_state = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
    lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    keys_per_task = tiles_per_task * _LANES
    for task in range(
        get_block_idx(), (q.shape[0] // rows_per_tile) * segments, get_block_num()
    ):
        query_tile_start = (task // segments) * rows_per_tile
        row = (
            query_tile_start + get_subblock_id()
            if const_expr(pair_query_rows)
            else query_tile_start
        )
        begin = (task % segments) * keys_per_task
        key_start = dtypes.int32(descriptors[query_tile_start, 0])
        key_stop = min(
            dtypes.int32(descriptors[query_tile_start, 1]), begin + keys_per_task
        )
        if const_expr(pair_query_rows) or get_subblock_id() == 0:
            _init_online_lse(online_lse_state, lse_ub)
            if key_stop > begin:
                mem_copy(weights_ub[:heads], weights[row, None].flatten())
        if key_stop > begin:
            if const_expr(pair_query_rows):
                cube.load_query_tile(
                    q[
                        query_tile_start : query_tile_start + rows_per_tile, None, None
                    ].reshape((heads * rows_per_tile, q.shape[2]))
                )
            else:
                cube.load_query_tile(q[row, None, None].reshape((heads, q.shape[2])))
            query = cube.query_l1.next_read()
            for offset in range(begin, key_stop, _LANES):
                valid = min(key_stop - offset, _LANES)
                cube.compute_score_tile(
                    k[key_start + offset : key_start + offset + valid, None],
                    valid,
                    scores,
                    query,
                )
                if const_expr(pair_query_rows) or get_subblock_id() == 0:
                    score_tile = scores.next_read()
                    _update_lse_from_score_tile(
                        score_tile.flatten(), weights_ub, online_lse_state, heads, valid
                    )
        if const_expr(pair_query_rows) or get_subblock_id() == 0:
            if key_stop > begin:
                _store_online_lse(online_lse_state, lse_ub)
            if const_expr(segments == 1):
                mem_copy(output[row : row + 1], lse_ub[:1])
            else:
                mem_copy(partial_lse[task : task + 1], lse_ub[:1])

    if const_expr(segments > 1):
        # All segment LSE values must be visible before merging a query row.
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.MTE2, 14, mode=0)
        if get_subblock_id() == 0:
            for row in range(get_block_idx(), q.shape[0], get_block_num()):
                partial_offset = row * segments
                mem_copy(
                    partial_lse_ub[:segments],
                    partial_lse[partial_offset : partial_offset + segments],
                )
                _init_online_lse(online_lse_state, lse_ub)
                _merge_partial_lse(partial_lse_ub, online_lse_state, segments)
                _store_online_lse(online_lse_state, lse_ub)
                mem_copy(output[row : row + 1], lse_ub[:1])


@lru_cache(maxsize=128)
def _lse_mix_program(
    shapes, dtype, blocks, tiles_per_task, segments, pair_query_rows=False
):
    @host
    def launch(q, k, w, descriptors, output, partials):
        _indexer_lse_mix[blocks](
            q,
            k,
            w,
            descriptors,
            output,
            partials,
            tiles_per_task,
            segments,
            pair_query_rows,
        )

    types = (
        _DTYPES[dtype],
        _DTYPES[dtype],
        dtypes.float32,
        dtypes.int32,
        dtypes.float32,
        dtypes.float32,
    )
    return compile(
        launch,
        *(TensorSpec(shape, value_type) for shape, value_type in zip(shapes, types)),
    )


@lru_cache(maxsize=128)
def _matmul_program(a_shape, b_shape, device, cube_cores):
    batch, m, inner = a_shape
    b_batch, n, _ = b_shape
    with torch.npu.device(device):
        tiling = BatchMatmulTiling(m, n, inner, torch.float32)
        tiling.AIC_NUM = cube_cores
    ctx = SimpleNamespace(
        c_batch=(batch,),
        a_full=True,
        b_full=batch == b_batch,
        hf32=False,
        kern_trans_a=False,
        bias=None,
        bias_full=False,
        a_terms=(),
        b_terms=(),
    )
    runner = BatchMatmulKernel(tiling, ctx)
    output_shape = (
        batch,
        tiling.m_tiles * tiling.base_m,
        tiling.n_tiles * tiling.base_n,
    )
    bias_shape = (1, tiling.base_n)
    specs = [
        TensorSpec(shape, dtypes.float32)
        for shape in (a_shape, b_shape, output_shape, bias_shape)
    ]
    return compile(runner.run, *specs), output_shape, bias_shape


def _matmul(a, b, cube_cores):
    """Reuse the repo's Cube kernel with compiled FP32 shapes and shared K."""
    squeeze = a.ndim == 2
    a = a.reshape(-1, *a.shape[-2:]).contiguous()
    b = b.reshape(-1, *b.shape[-2:]).contiguous()
    program, output_shape, bias_shape = _matmul_program(
        tuple(a.shape), tuple(b.shape), a.device, cube_cores
    )
    result = torch.empty(output_shape, device=a.device, dtype=torch.float32)
    unused_bias = torch.empty(bias_shape, device=a.device, dtype=torch.float32)
    program(a, b, result, unused_bias)
    result = result[:, : a.shape[1], : b.shape[1]]
    return result[0] if squeeze else result


def _row_descriptors(rows, capacity, mask_mode, cmp_ratio, device, *, limits=None):
    """Pack the Key start and valid count, plus Key length for sparse lookups."""
    values = [(0, 0) if limits is None else (0, 0, 0)] * capacity
    for q_start, k_start, q_len, k_len, residual in rows:
        for offset, length in enumerate(
            _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
        ):
            row = q_start + offset
            values[row] = (
                (k_start, length)
                if limits is None
                else (k_start, min(length, limits[row]), k_len)
            )
    return torch.tensor(values, dtype=torch.int32, device=device)


def _shapes(*tensors):
    return tuple(tuple(tensor.shape) for tensor in tensors)


def _key_partition(query_rows, key_width, cube_cores, minimum_tiles):
    tiles = (key_width + _LANES - 1) // _LANES
    if tiles < minimum_tiles or query_rows >= cube_cores:
        return tiles, 1
    target = cube_cores // query_rows
    tiles_per_task = (tiles + target - 1) // target
    return tiles_per_task, (tiles + tiles_per_task - 1) // tiles_per_task


def _can_pair_full_query_rows(
    rows,
    capacity,
    key_width,
    heads,
    cube_cores,
    mask_mode,
    *,
    require_full_cube_grid=True,
):
    min_query_rows = 2 * cube_cores if require_full_cube_grid else cube_cores + 1
    return (
        mask_mode == 0
        and capacity >= min_query_rows
        and key_width >= 512
        and 16 <= heads <= 32
        and heads % 16 == 0
        and sum(row[2] for row in rows) == capacity
        and all(
            start % 2 == 0 and length % 2 == 0 and key_length == key_width
            for start, _, length, key_length, _ in rows
        )
    )


def _read_lengths(tensor, device, name):
    if tensor is None:
        return None
    if tensor.dim() != 1 or tensor.dtype != torch.int32 or tensor.device != device:
        raise ValueError(f"{name} must be a 1-D int32 tensor on {device}")
    return tensor.tolist()


def _axis(layout, batch, extent, cumulative, used, name):
    if layout == "BSND":
        if cumulative is not None:
            raise ValueError(f"cu_seq_lens_{name} is only supported for TND")
        cumulative = [i * extent for i in range(batch + 1)]
    if (
        cumulative is None
        or len(cumulative) != batch + 1
        or cumulative[0] != 0
        or cumulative[-1] != extent * (batch if layout == "BSND" else 1)
        or any(left > right for left, right in zip(cumulative, cumulative[1:]))
    ):
        raise ValueError(f"invalid cu_seq_lens_{name}")
    capacities = [end - start for start, end in zip(cumulative, cumulative[1:])]
    if used is None:
        used = capacities
    if len(used) != batch or any(
        not 0 <= size <= cap for size, cap in zip(used, capacities)
    ):
        raise ValueError(f"invalid seq_used_{name}")
    return cumulative, used


def _sequence_rows(
    q,
    k,
    cu_seq_lens_q,
    cu_seq_lens_k,
    seq_used_q,
    seq_used_k,
    cmp_residual_k,
    layout_q,
    layout_k,
    mask_mode,
    cmp_ratio,
):
    """Pair physical offsets with valid Query and Key lengths per batch."""
    if layout_q != layout_k or layout_q not in ("BSND", "TND"):
        raise ValueError("q and k must share BSND or TND layout")
    rank = 4 if layout_q == "BSND" else 3
    if q.dim() != rank or k.dim() != rank:
        raise ValueError(f"q and k must have rank {rank} for {layout_q}")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.device != k.device
    ):
        raise ValueError("q and k must share a device and float16 or bfloat16 dtype")
    if q.shape[-1] != k.shape[-1] or not 1 <= q.shape[-2] <= 128 or k.shape[-2] != 1:
        raise ValueError(
            "q and k must share D and have 1–128 query heads and 1 key head"
        )
    if mask_mode not in (0, 3) or not 1 <= cmp_ratio <= 128:
        raise ValueError("mask_mode must be 0 or 3 and cmp_ratio must be in [1, 128]")
    cu_q = _read_lengths(cu_seq_lens_q, q.device, "cu_seq_lens_q")
    cu_k = _read_lengths(cu_seq_lens_k, q.device, "cu_seq_lens_k")
    used_q = _read_lengths(seq_used_q, q.device, "seq_used_q")
    used_k = _read_lengths(seq_used_k, q.device, "seq_used_k")
    residual = _read_lengths(cmp_residual_k, q.device, "cmp_residual_k")
    batch = q.shape[0] if rank == 4 else len(cu_q or ()) - 1
    if batch < 1 or (rank == 4 and k.shape[0] != batch):
        raise ValueError("q and k must share a nonempty batch")
    if residual is None:
        if mask_mode == 3 and cmp_ratio > 1:
            raise ValueError("cmp_residual_k is required for compressed causal mask")
        residual = [0] * batch
    if len(residual) != batch or any(not 0 <= size < cmp_ratio for size in residual):
        raise ValueError("cmp_residual_k entries must be in [0, cmp_ratio)")
    q_offsets, q_lengths = _axis(layout_q, batch, q.shape[-3], cu_q, used_q, "q")
    k_offsets, k_lengths = _axis(layout_k, batch, k.shape[-3], cu_k, used_k, "k")
    return zip(q_offsets, k_offsets, q_lengths, k_lengths, residual)


def _valid_keys(q_length, k_length, residual, mask_mode, cmp_ratio):
    if mask_mode == 0:
        return [k_length] * q_length
    # Align the last Query with the final Key before applying compression.
    offset = k_length * cmp_ratio + residual - q_length + 1
    return [
        max(0, min(k_length, (row + offset) // cmp_ratio)) for row in range(q_length)
    ]


def _lse_metadata_words(total, cores):
    if total < cores:
        return [total, 0, 1, 0]
    per_core, remainder = divmod(total, cores)
    if remainder == 0:
        return [cores, 0, per_core, 0]
    return [remainder, cores - remainder, per_core + 1, per_core]


def _metadata(words, device, size=64):
    return torch.tensor(
        words + [0] * (size - len(words)), dtype=torch.int32, device=device
    )


def _consume_metadata(metadata, expected, device, size=64):
    if metadata is None:
        return expected
    if (
        not metadata.is_contiguous()
        or metadata.shape != (size,)
        or metadata.dtype != torch.int32
        or metadata.device != device
    ):
        raise ValueError(
            f"metadata must be contiguous int32[{size}] on the query device"
        )
    fields = metadata[: len(expected)].tolist()
    if fields != expected:
        raise ValueError(
            "metadata does not match the query lengths and NPU core allocation"
        )
    return fields


def _lse_metadata_size(q):
    capacity = q.numel() // (q.shape[-2] * q.shape[-1])
    return 136 + 8 * min(capacity, 65536) if capacity else 64


def dense_lightning_indexer_softmax_lse_v2_metadata(
    query_index,
    key_index,
    *,
    cu_seq_lens_q=None,
    cu_seq_lens_k=None,
    seq_used_q=None,
    seq_used_k=None,
    cmp_residual_k=None,
    layout_q="BSND",
    layout_k="BSND",
    mask_mode=0,
    cmp_ratio=1,
):
    """Build the Ascend 950 metadata header and zero its reserved words."""
    q = query_index
    rows = _sequence_rows(
        q,
        key_index,
        cu_seq_lens_q,
        cu_seq_lens_k,
        seq_used_q,
        seq_used_k,
        cmp_residual_k,
        layout_q,
        layout_k,
        mask_mode,
        cmp_ratio,
    )
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(
        _lse_metadata_words(sum(row[2] for row in rows), cores),
        q.device,
        _lse_metadata_size(q),
    )


def dense_lightning_indexer_softmax_lse_v2(
    query_index,
    key_index,
    weight,
    *,
    cu_seq_lens_q=None,
    cu_seq_lens_k=None,
    seq_used_q=None,
    seq_used_k=None,
    cmp_residual_k=None,
    metadata=None,
    layout_q="BSND",
    layout_k="BSND",
    mask_mode=0,
    cmp_ratio=1,
):
    """Return FP32 indexer log-sum-exp in [B, 1, S1] or [1, T1]."""
    q, k = query_index, key_index
    rows = list(
        _sequence_rows(
            q,
            k,
            cu_seq_lens_q,
            cu_seq_lens_k,
            seq_used_q,
            seq_used_k,
            cmp_residual_k,
            layout_q,
            layout_k,
            mask_mode,
            cmp_ratio,
        )
    )
    if q.shape[-1] != 128:
        raise ValueError("indexer head dim must be 128")
    if (
        weight.shape != q.shape[:-1]
        or weight.dtype != torch.float32
        or weight.device != q.device
    ):
        raise ValueError("weight must be FP32 with the query shape excluding D")
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    weights_flat = weight.reshape(-1, weight.shape[-1])
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected_header = _lse_metadata_words(
        sum(row[2] for row in rows), platform.cube_core_num
    )
    front, tail, _, _ = _consume_metadata(
        metadata, expected_header, q.device, _lse_metadata_size(q)
    )
    if q_flat.shape[0] and k_flat.shape[0] and front + tail:
        descriptors = _row_descriptors(
            rows, q_flat.shape[0], mask_mode, cmp_ratio, q.device
        )
        output = torch.empty(q_flat.shape[0], device=q.device, dtype=torch.float32)
        width = max(row[3] for row in rows)
        tiles_per_task, segments = _key_partition(
            q_flat.shape[0], width, platform.cube_core_num, 8
        )
        blocks = (
            front + tail
            if segments == 1
            else min(platform.cube_core_num, q_flat.shape[0] * segments)
        )
        pair_query_rows = _can_pair_full_query_rows(
            rows,
            q_flat.shape[0],
            width,
            q_flat.shape[1],
            platform.cube_core_num,
            mask_mode,
            require_full_cube_grid=False,
        )
        if pair_query_rows:
            blocks = min(blocks, q_flat.shape[0] // 2)
        partial_lse = (
            output if segments == 1 else output.new_empty(output.numel() * segments)
        )
        kernel_args = (
            q_flat.contiguous(),
            k_flat.contiguous(),
            weights_flat.contiguous(),
            descriptors,
            output,
            partial_lse,
        )
        _lse_mix_program(
            _shapes(*kernel_args),
            q.dtype,
            blocks,
            tiles_per_task,
            segments,
            pair_query_rows,
        )(*kernel_args)
    else:
        output = torch.full(
            (q_flat.shape[0],), _NEGATIVE_MAX, device=q.device, dtype=torch.float32
        )
    return (
        output.reshape(q.shape[0], 1, q.shape[1])
        if layout_q == "BSND"
        else output.unsqueeze(0)
    )
