# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the repository root for the full license text.
"""CANNBot-DSL port of ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f."""

from functools import lru_cache

import torch
from cannbotdsl import Buffer, MemLoc, PIPE, RingBuffer, TensorSpec, compile, const_expr, dtypes, get_platform_info, host, make_layout, mem_copy
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.reg import PackMode
from cannbotdsl.ops.sync import cube_sync_block_wait, vec_sync_block_arrive, vec_sync_block_wait
from cannbotdsl.tensor import tile_slice

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _DTYPES,
    _QueryKeyTile,
    _add_head,
    _consume_metadata,
    _matmul,
    _metadata,
    _sequence_rows,
    _shapes,
    _valid_keys,
    _zero_logits,
)


@jit
def _probability_delta(logits, target, params, probability, delta, valid, mass_offset=1):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        tail, _ = rr.update_mask(valid, elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        y = rr.vexp_sub(rr.vload(logits, 0), rr.vload_broadcast(params, 0), mask=tail)
        y = rr.vselect(y, zero, cond_mask=tail)
        rr.vstore(probability, 0, y, full)
        p = rr.vselect(rr.vload(target, 0), zero, cond_mask=tail)
        scaled = rr.vmul(y, rr.vload_broadcast(params, mass_offset), mask=full)
        rr.vstore(delta, 0, rr.vsub(scaled, p, mask=full), full)


@jit
def _head_gradient(scores, delta, weights, head, dqk, dw):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        values = rr.vload(scores, 0)
        positive = rr.vgts(values, 0.0, mask=full)
        ds = rr.vload(delta, 0)
        derivative = rr.vmul(ds, rr.vload_broadcast(weights, head), mask=full)
        rr.vstore(dqk, 0, rr.vselect(derivative, zero, cond_mask=positive), full)
        product = rr.vmul(ds, rr.vmaxs(values, 0.0, mask=full), mask=full)
        rr.vstore_first(dw, 0, rr.vreduce_sum(product, mask=full))


@kernel
def _backprop(scores, weights, target, params, lengths, softmax, dqk, dw):
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_scores = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_target = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_delta = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_probability = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_dqk = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_weights = Buffer(MemLoc.UB, dtypes.float32, make_layout((weights.shape[1],)))
    local_params = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    local_dw = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    tiles = scores.shape[2] // _LANES
    for task in range(get_block_idx(), scores.shape[0] * tiles, get_block_num()):
        row, tile = task // tiles, task % tiles
        valid = max(0, min(dtypes.int32(lengths[row]) - tile * _LANES, _LANES))
        mem_copy(local_weights, weights[row, None].flatten())
        mem_copy(local_params, params[row, None].flatten())
        mem_copy(local_target, tile_slice(target[row, None].flatten(), (_LANES,), (tile,)))
        _zero_logits(logits)
        for head in range(scores.shape[1]):
            mem_copy(local_scores, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
            _add_head(logits, local_scores, local_weights, head)
        _probability_delta(logits, local_target, local_params, local_probability, local_delta, valid)
        mem_copy(tile_slice(softmax[row, None].flatten(), (_LANES,), (tile,)), local_probability)
        for head in range(scores.shape[1]):
            mem_copy(local_scores, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
            _head_gradient(local_scores, local_delta, local_weights, head, local_dqk, local_dw)
            mem_copy(tile_slice(dqk[row, head, None].flatten(), (_LANES,), (tile,)), local_dqk)
            mem_copy(tile_slice(dw[row, head, None].flatten(), (1,), (tile,)), tile_slice(local_dw, (1,), (0,)))


@lru_cache(maxsize=128)
def _backprop_program(shapes, blocks):
    @host
    def launch(scores, weights, target, params, lengths, softmax, dqk, dw):
        _backprop[blocks](scores, weights, target, params, lengths, softmax, dqk, dw)

    types = (dtypes.float32,) * 4 + (dtypes.int32,) + (dtypes.float32,) * 3
    return compile(launch, *(TensorSpec(shape, dtype) for shape, dtype in zip(shapes, types)))


@jit
def _sum_target(target, parameters, valid):
    with vf(mode="simd"):
        mask, _ = rr.update_mask(valid, elem_bits=32)
        total = rr.vreduce_sum(rr.vload(target, 0), mask=mask)
        full = rr.full_mask(elem_bits=32)
        total = rr.vadd(total, rr.vload_broadcast(parameters, 8), mask=full)
        rr.vstore_first(parameters, 8, total)


@jit
def _write_head_gradient(scores, delta, weights, head, grad, dw, valid):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        tail, _ = rr.update_mask(valid, elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        values = rr.vselect(rr.vload(scores, 0), zero, cond_mask=tail)
        positive = rr.vgts(values, 0.0, mask=full)
        ds = rr.vload(delta, 0)
        derivative = rr.vmul(ds, rr.vload_broadcast(weights, head), mask=full)
        derivative = rr.vselect(derivative, zero, cond_mask=positive)
        narrow = rr.vcast(derivative, grad.dtype, mask=full)
        rr.vstore_pack(grad, 0, narrow, full, pack_mode=PackMode.B32_TO_B16)
        product = rr.vmul(ds, rr.vmaxs(values, 0.0, mask=full), mask=full)
        partial = rr.vreduce_sum(product, mask=full)
        total = rr.vadd(partial, rr.vload_broadcast(dw, head), mask=full)
        rr.vstore_first(dw, head, total)


@jit
def _clear_row(parameters, weight_gradient):
    with vf(mode="simd"):
        full = rr.full_mask(elem_bits=32)
        zero = rr.vdups(0.0, dtypes.float32, mask=full)
        rr.vstore_first(parameters, 8, zero)
        for offset in range(0, weight_gradient.shape[0], _LANES):
            rr.vstore(weight_gradient, offset, zero, full)


class _ProjectionTile:
    """Use the same Cube buffers for the dQ and dK projections."""

    def __init__(self, dtype):
        self.a = RingBuffer(MemLoc.L1, dtype, make_layout((_LANES, _LANES)), depth=1)
        self.b = RingBuffer(MemLoc.L1, dtype, make_layout((_LANES, 128)), depth=1)
        self.left = RingBuffer(MemLoc.L0A, dtype, make_layout((_LANES, _LANES)), depth=1)
        self.right = RingBuffer(MemLoc.L0B, dtype, make_layout((128, _LANES)), depth=1)
        self.accumulator = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((_LANES, 128)), depth=1)

    @jit
    def project(self, derivative, operand, output, tile, offset, length, transposed):
        result = self.accumulator.next_write()
        for inner in range(operand.shape[0] // _LANES):
            if const_expr(transposed):
                mem_copy(self.a.next_write(), tile_slice(derivative, (_LANES, _LANES), (inner, tile)))
                mem_copy(self.left.next_write(), self.a.next_read().permute(1, 0))
            else:
                mem_copy(self.a.next_write(), tile_slice(derivative, (_LANES, _LANES), (tile, inner)))
                mem_copy(self.left.next_write(), self.a.next_read())
            mem_copy(self.b.next_write(), tile_slice(operand, (_LANES, 128), (inner, 0)))
            mem_copy(self.right.next_write(), self.b.next_read().permute(1, 0))
            result = matmul(result, self.left.next_read(), self.right.next_read(), init=inner == 0)
        begin = tile * _LANES
        extent = min(length - begin, _LANES)
        mem_copy(output[offset + begin:offset + begin + extent, None], self.accumulator.next_read()[:extent, None])


@jit
def _zero_half(buffer):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=16)
        zero = rr.vdups(0.0, buffer.dtype, mask=mask)
        rr.vstore(buffer, 0, zero, mask)


@kernel
def _dense_kl_mix(q, k, w, target, lse, queries, batches, derivative, q_pad, k_pad, dq, dk, dw, softmax):
    q_capacity, heads, dim = q.shape
    batch = batches.shape[0]
    output_width = target.shape[1]
    q_extent, k_extent = q_pad.shape[1], k_pad.shape[1]
    target_flat = target.flatten()
    softmax_flat = softmax.flatten()
    derivative_flat = derivative.flatten()
    cube = _QueryKeyTile(heads, dim, q.dtype)
    scores = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((cube.cube_heads, _LANES)), depth=2)
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    p = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    delta = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    probability = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    packed = Buffer(MemLoc.UB, q.dtype, make_layout((128,)))
    weights = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7) // 8 * 8,)))
    params = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
    weight_grad = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7 + _LANES - 1) // _LANES * _LANES,)))
    block, blocks = get_block_idx(), get_block_num()
    for task in range(block, q_capacity, blocks):
        b = dtypes.int32(queries[task, 0])
        row = dtypes.int32(queries[task, 1])
        active = dtypes.int32(queries[task, 2])
        key_start = dtypes.int32(batches[b, 2])
        grad_row = (b * q_extent + row * heads) * k_extent
        if get_subblock_id() == 0:
            mem_copy(weights[:heads], w[task, None].flatten())
            mem_copy(params[:1], lse[task:task + 1])
            _clear_row(params, weight_grad)
            for pos in range(0, active, _LANES):
                valid = min(active - pos, _LANES)
                start = task * output_width + pos
                mem_copy(p[:valid], target_flat[start:start + valid])
                _sum_target(p, params, valid)
        if active > 0:
            cube.load_query(q[task, None, None].reshape((heads, dim)))
            query = cube.query.next_read()
            for pos in range(0, active, _LANES):
                valid = min(active - pos, _LANES)
                cube.compute(k[key_start + pos:key_start + pos + valid, None], valid, scores, query)
                if get_subblock_id() == 0:
                    tile = scores.next_read()
                    start = task * output_width + pos
                    mem_copy(p[:valid], target_flat[start:start + valid])
                    _zero_logits(logits)
                    for head in range(heads):
                        _add_head(logits, tile[head, None].flatten(), weights, head)
                    _probability_delta(logits, p, params, probability, delta, valid, 8)
                    mem_copy(softmax_flat[start:start + valid], probability[:valid])
                    for head in range(heads):
                        _write_head_gradient(tile[head, None].flatten(), delta, weights, head, packed, weight_grad, valid)
                        grad_start = grad_row + head * k_extent + pos
                        mem_copy(derivative_flat[grad_start:grad_start + _LANES], packed[:_LANES])
        if get_subblock_id() == 0:
            padded_active = (active + _LANES - 1) // _LANES * _LANES
            if padded_active < k_extent:
                _zero_half(packed)
                for head in range(heads):
                    for pos in range(padded_active, k_extent, _LANES):
                        grad_start = grad_row + head * k_extent + pos
                        mem_copy(derivative_flat[grad_start:grad_start + _LANES], packed[:_LANES])
            if active < output_width:
                _zero_logits(probability)
                for pos in range(active, output_width, _LANES):
                    valid = min(output_width - pos, _LANES)
                    start = task * output_width + pos
                    mem_copy(softmax_flat[start:start + valid], probability[:valid])
            mem_copy(dw[task, None].flatten(), weight_grad[:heads])

    if get_subblock_id() == 0:
        for task in range(block, batch * q_extent, blocks):
            b, row = task // q_extent, task % q_extent
            start = dtypes.int32(batches[b, 0])
            capacity = dtypes.int32(batches[b, 1]) * heads
            if row < capacity:
                query_row = start + row // heads
                if dtypes.int32(queries[query_row, 2]) > 0:
                    mem_copy(packed, q[query_row, row % heads, None].flatten())
                else:
                    _zero_half(packed)
            else:
                _zero_half(packed)
                for pos in range(0, k_extent, _LANES):
                    grad_start = task * k_extent + pos
                    mem_copy(derivative_flat[grad_start:grad_start + _LANES], packed[:_LANES])
            mem_copy(q_pad[b, row, None].flatten(), packed)
        for task in range(block, batch * k_extent, blocks):
            b, row = task // k_extent, task % k_extent
            start = dtypes.int32(batches[b, 2])
            used = dtypes.int32(batches[b, 4])
            if row < used:
                mem_copy(packed, k[start + row, None].flatten())
            else:
                _zero_half(packed)
            mem_copy(k_pad[b, row, None].flatten(), packed)

    # Every AIV finishes the GM stores before a Cube can read any derivative tile.
    vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
    vec_sync_block_wait(PIPE.MTE3, 14, mode=0)
    vec_sync_block_arrive(PIPE.MTE3, 15, mode=2)
    cube_sync_block_wait(PIPE.MTE2, 15, mode=2)

    projection = _ProjectionTile(q.dtype)
    q_tiles, k_tiles = q_extent // _LANES, k_extent // _LANES
    for task in range(block, batch * q_tiles, blocks):
        b, tile = task // q_tiles, task % q_tiles
        start = dtypes.int32(batches[b, 0]) * heads
        length = dtypes.int32(batches[b, 1]) * heads
        if tile * _LANES < length:
            projection.project(derivative[b, None, None].reshape((q_extent, k_extent)),
                               k_pad[b, None, None].reshape((k_extent, dim)), dq, tile, start, length, False)
    for task in range(block, batch * k_tiles, blocks):
        b, tile = task // k_tiles, task % k_tiles
        start = dtypes.int32(batches[b, 2])
        length = dtypes.int32(batches[b, 3])
        if tile * _LANES < length:
            projection.project(derivative[b, None, None].reshape((q_extent, k_extent)),
                               q_pad[b, None, None].reshape((q_extent, dim)), dk, tile, start, length, True)


@lru_cache(maxsize=128)
def _kl_mix_program(shapes, dtype, blocks):
    @host
    def launch(q, k, w, target, lse, queries, batches, derivative, q_pad, k_pad, dq, dk, dw, softmax):
        _dense_kl_mix[blocks](q, k, w, target, lse, queries, batches, derivative, q_pad, k_pad, dq, dk, dw, softmax)

    low = _DTYPES[dtype]
    types = (low, low) + (dtypes.float32,) * 3 + (dtypes.int32,) * 2 + (low,) * 5 + (dtypes.float32,) * 2
    return compile(launch, *(TensorSpec(shape, value_type) for shape, value_type in zip(shapes, types)))


def _mix_backward(q, k, w, target, lse, blocks, batches, queries, q_extent, k_extent):
    heads, dim = q.shape[-2:]
    batch = len(batches)
    q_capacity = len(queries)
    key_capacity = k.numel() // dim
    width = target.shape[-1]
    derivative = q.new_empty((batch, q_extent, k_extent))
    q_pad = q.new_empty((batch, q_extent, dim))
    k_pad = k.new_empty((batch, k_extent, dim))
    dq = q.new_empty((q_capacity * heads, dim))
    dk = k.new_empty((key_capacity, dim))
    dw = w.new_empty((q_capacity, heads))
    probability = target.new_empty((q_capacity, width))
    args = (q.reshape(q_capacity, heads, dim).contiguous(), k.reshape(key_capacity, dim).contiguous(),
            w.reshape(q_capacity, heads).contiguous(), target.reshape(q_capacity, width).contiguous(),
            lse.flatten().contiguous(), torch.tensor(queries, dtype=torch.int32, device=q.device),
            torch.tensor(batches, dtype=torch.int32, device=q.device), derivative, q_pad, k_pad, dq, dk, dw, probability)
    _kl_mix_program(_shapes(*args), q.dtype, blocks)(*args)
    return dq.reshape(q.shape), dk.reshape(k.shape), dw.reshape(w.shape), probability.reshape(target.shape)


def _grad_metadata_words(total, cores):
    per_core = (total + cores - 1) // cores
    return [total, per_core, per_core - 1, per_core * cores - total, min(total, cores)]


def dense_lightning_indexer_kl_loss_grad_metadata(
    q, k, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
    cmp_residual_k=None, layout_q="TND", layout_k="TND", mask_mode=0, cmp_ratio=1,
):
    rows = _sequence_rows(q, k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                          cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio)
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(_grad_metadata_words(sum(row[2] for row in rows), cores), q.device)


def dense_lightning_indexer_kl_loss_grad(
    q, k, w, attn_softmax_l1_norm, softmax_lse, *,
    cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None,
    metadata=None, layout_q="TND", layout_k="TND", mask_mode=0, cmp_ratio=1,
):
    """Return dq, dk, FP32 dw and FP32 indexer softmax in dense key order."""
    rows = list(_sequence_rows(q, k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                               cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio))
    if q.shape[-1] != 128:
        raise ValueError("indexer head dim must be 128")
    if w.shape != q.shape[:-1] or w.dtype != torch.float32 or w.device != q.device:
        raise ValueError("w must be FP32 with the query shape excluding D")
    lse_shape = (q.shape[0], 1, q.shape[1]) if layout_q == "BSND" else (1, q.shape[0])
    if softmax_lse.shape != lse_shape or softmax_lse.dtype != torch.float32 or softmax_lse.device != q.device:
        raise ValueError(f"softmax_lse must be FP32 with shape {lse_shape} on the query device")
    width = k.shape[-3] if layout_q == "BSND" else attn_softmax_l1_norm.shape[-1]
    expected_shape = (*q.shape[:-2], 1, width)
    if (attn_softmax_l1_norm.shape != expected_shape or attn_softmax_l1_norm.dtype != torch.float32
            or attn_softmax_l1_norm.device != q.device or any(width < row[3] for row in rows)):
        raise ValueError("attn_softmax_l1_norm must be FP32 in dense query/key layout")
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected = _grad_metadata_words(sum(row[2] for row in rows), platform.cube_core_num)
    _, _, _, _, active_cube = _consume_metadata(metadata, expected, q.device)
    cores = min(platform.vector_core_num, 2 * active_cube)
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    w_flat = w.reshape(-1, w.shape[-1])
    lse = softmax_lse.reshape(-1)
    p = attn_softmax_l1_norm.reshape(q_flat.shape[0], width)
    if active_cube and k_flat.shape[0]:
        end_offsets = [(row[0], row[1]) for row in rows[1:]] + [(q_flat.shape[0], k_flat.shape[0])]
        batches = [(q_start, q_end - q_start, k_start, k_end - k_start, k_len)
                   for (q_start, k_start, _, k_len, _), (q_end, k_end) in zip(rows, end_offsets)]
        q_rows = max(batch[1] for batch in batches) * q.shape[-2]
        k_rows = max(batch[3] for batch in batches)
        q_extent = (q_rows + _LANES - 1) // _LANES * _LANES
        k_extent = (k_rows + _LANES - 1) // _LANES * _LANES
        # The fused path retains packed score gradients until dK is complete.
        # Bound that workspace, then stream larger calls through the tiled path.
        if len(batches) * q_extent * k_extent * q.element_size() <= 64 * 1024 * 1024:
            queries = []
            for batch, ((_, _, q_len, k_len, residual), (_, q_capacity, _, _, _)) in enumerate(zip(rows, batches)):
                lengths = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
                lengths.extend([0] * (q_capacity - q_len))
                queries.extend((batch, row, active) for row, active in enumerate(lengths))
            return _mix_backward(q, k, w, attn_softmax_l1_norm, softmax_lse, active_cube,
                                 batches, queries, q_extent, k_extent)
    dq = torch.zeros_like(q_flat)
    dk = torch.zeros_like(k_flat, dtype=torch.float32)
    dw = torch.zeros_like(w_flat)
    softmax = torch.zeros_like(p)
    for q_start, k_start, q_len, k_len, residual in rows:
        if q_len == 0 or k_len == 0:
            continue
        lengths = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
        padded = (k_len + _LANES - 1) // _LANES * _LANES
        key = torch.nn.functional.pad(k_flat[k_start:k_start + k_len].float(), (0, 0, 0, padded - k_len))
        key_columns = torch.arange(padded, dtype=torch.int32, device=q.device)
        for offset in range(0, q_len, 32):
            end = min(offset + 32, q_len)
            start, stop = q_start + offset, q_start + end
            query = q_flat[start:stop].float()
            weights = torch.nn.functional.pad(w_flat[start:stop], (0, (-w.shape[-1]) % 8))
            active = torch.tensor(lengths[offset:end], dtype=torch.int32, device=q.device)
            target = torch.nn.functional.pad(p[start:stop, :k_len], (0, padded - k_len))
            mass = target.masked_fill(key_columns[None, :] >= active[:, None], 0).sum(dim=1)
            safe_lse = lse[start:stop].masked_fill(active == 0, 0)
            params = torch.nn.functional.pad(torch.stack((safe_lse, mass), dim=1), (0, 6))
            scores = _matmul(query, key, platform.cube_core_num).contiguous()
            dqk = torch.empty(scores.shape, dtype=torch.float32, device=q.device)
            tile_dw = torch.empty((*query.shape[:-1], padded // _LANES), dtype=torch.float32, device=q.device)
            probabilities = torch.empty_like(target)
            args = (scores, weights, target, params, active, probabilities, dqk, tile_dw)
            _backprop_program(_shapes(*args), min(cores, (stop - start) * padded // _LANES))(*args)
            round_dqk = dqk.to(q.dtype).float()
            dq[start:stop].copy_(_matmul(round_dqk, key.T, platform.cube_core_num).to(q.dtype))
            reduction = query.shape[0] * query.shape[1]
            reduction_pad = (-reduction) % _LANES
            grad_by_key = torch.nn.functional.pad(round_dqk.reshape(reduction, padded).T, (0, reduction_pad))
            query_by_dim = torch.nn.functional.pad(
                query.reshape(reduction, query.shape[-1]).T, (0, reduction_pad),
            )
            key_grad = _matmul(
                grad_by_key, query_by_dim, platform.cube_core_num,
            )
            dk[k_start:k_start + k_len].add_(key_grad[:k_len])
            dw[start:stop] = tile_dw.sum(dim=-1)
            softmax[start:stop, :k_len] = probabilities[:, :k_len]
    return dq.reshape(q.shape), dk.to(k.dtype).reshape(k.shape), dw.reshape(w.shape), softmax.reshape(expected_shape)
