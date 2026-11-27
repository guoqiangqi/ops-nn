# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the repository root for the full license text.
"""Staged cannbotdsl port of ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f."""

from functools import lru_cache

import torch
from cannbotdsl import Buffer, MemLoc, TensorSpec, compile, dtypes, get_platform_info, host, make_layout, mem_copy
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.reg import PackMode
from cannbotdsl.tensor import tile_slice

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _DTYPES,
    _add_head,
    _bsnd_scores,
    _consume_metadata,
    _cube,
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


@kernel
def _dense_row_backprop(scores, weights, target, lse, softmax, dqk, dw, key_length):
    """A vector core owns the entire Q row and writes dW once."""
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_scores = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_target = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_delta = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_probability = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    local_gradient = Buffer(MemLoc.UB, dqk.dtype, make_layout((_LANES,)))
    local_weights = Buffer(MemLoc.UB, dtypes.float32, make_layout((weights.shape[1],)))
    parameters = Buffer(MemLoc.UB, dtypes.float32, make_layout((16,)))
    heads = scores.shape[1]
    padded_heads = (heads + 7 + _LANES - 1) // _LANES * _LANES
    weight_gradient = Buffer(MemLoc.UB, dtypes.float32, make_layout((padded_heads,)))
    tiles = scores.shape[2] // _LANES
    for row in range(get_block_idx(), scores.shape[0], get_block_num()):
        mem_copy(tile_slice(parameters, (1,), (0,)), tile_slice(lse, (1,), (row,)))
        # The scalar load may write a full 32-byte UB block. Keep the mass
        # accumulator in the next block so padding cannot clobber it.
        _clear_row(parameters, weight_gradient)
        mem_copy(local_weights, weights[row, None].flatten())
        for tile in range(tiles):
            valid = min(key_length - tile * _LANES, _LANES)
            mem_copy(local_target, tile_slice(target[row, None].flatten(), (_LANES,), (tile,)))
            _sum_target(local_target, parameters, valid)
        for tile in range(tiles):
            valid = min(key_length - tile * _LANES, _LANES)
            mem_copy(local_target, tile_slice(target[row, None].flatten(), (_LANES,), (tile,)))
            _zero_logits(logits)
            for head in range(heads):
                mem_copy(local_scores, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
                _add_head(logits, local_scores, local_weights, head)
            _probability_delta(logits, local_target, parameters, local_probability, local_delta, valid, 8)
            mem_copy(tile_slice(softmax[row, None].flatten(), (_LANES,), (tile,)), local_probability)
            for head in range(heads):
                mem_copy(local_scores, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
                _write_head_gradient(local_scores, local_delta, local_weights, head, local_gradient, weight_gradient, valid)
                mem_copy(tile_slice(dqk[row, head, None].flatten(), (_LANES,), (tile,)), local_gradient)
        mem_copy(dw[row, None].flatten(), tile_slice(weight_gradient, (heads,), (0,)))


@lru_cache(maxsize=128)
def _row_backward_program(shapes, key_length, blocks, dtype):
    @host
    def launch(scores, weights, target, lse, softmax, dqk, dw):
        _dense_row_backprop[blocks](scores, weights, target, lse, softmax, dqk, dw, key_length)

    types = (dtypes.float32,) * 5 + (_DTYPES[dtype], dtypes.float32)
    return compile(launch, *(TensorSpec(shape, dtype) for shape, dtype in zip(shapes, types)))


def _bsnd_backward(q, k, w, target, lse, cube_cores, vector_cores):
    batch, seq_q, heads, dim = q.shape
    seq_k = k.shape[1]
    rows = batch * seq_q
    scores = _bsnd_scores(q, k, cube_cores)
    column_pad = scores.shape[-1] - seq_k
    weights = w.reshape(rows, heads).contiguous()
    if heads % 8:
        weights = torch.nn.functional.pad(weights, (0, (-heads) % 8))
    target = target.reshape(rows, seq_k).contiguous()
    if column_pad:
        target = torch.nn.functional.pad(target, (0, column_pad))
    dqk = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
    probability = torch.empty_like(target)
    dw = torch.empty(w.shape, device=q.device, dtype=torch.float32)
    args = (scores, weights, target, lse.flatten().contiguous(), probability, dqk, dw.view(rows, heads))
    _row_backward_program(_shapes(*args), seq_k, min(rows, vector_cores), q.dtype)(*args)

    query_rows = seq_q * heads
    q_matrix = q.reshape(batch, query_rows, dim).contiguous()
    k_matrix = k.reshape(batch, seq_k, dim).contiguous()
    gradients = dqk.view(batch, query_rows, scores.shape[-1])
    key_tail = (-seq_k) % 16
    if key_tail:
        k_matrix = torch.nn.functional.pad(k_matrix, (0, 0, 0, key_tail))
    dq = _cube(gradients, k_matrix, (query_rows, dim, seq_k + key_tail), cube_cores,
               output_dtype=q.dtype, trans_b=False)
    query_tail = (-query_rows) % 16
    if query_tail:
        gradients = torch.nn.functional.pad(gradients, (0, 0, 0, query_tail))
        q_matrix = torch.nn.functional.pad(q_matrix, (0, 0, 0, query_tail))
    dk = _cube(gradients, q_matrix, (seq_k, dim, query_rows + query_tail), cube_cores,
               output_dtype=q.dtype, trans_a=True, trans_b=False)
    return (dq[:, :query_rows, :dim].contiguous().reshape(q.shape),
            dk[:, :seq_k, :dim].contiguous().reshape(k.shape), dw,
            probability[:, :seq_k].contiguous().reshape(batch, seq_q, 1, seq_k))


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
    if (layout_q == "BSND" and mask_mode == 0 and cores and k.shape[1]
            and q.shape[0] * q.shape[1] <= 32
            and all(q_len == q.shape[1] and k_len == k.shape[1] for _, _, q_len, k_len, _ in rows)):
        return _bsnd_backward(q, k, w, attn_softmax_l1_norm, softmax_lse, platform.cube_core_num, cores)

    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    w_flat = w.reshape(-1, w.shape[-1])
    lse = softmax_lse.reshape(-1)
    p = attn_softmax_l1_norm.reshape(q_flat.shape[0], width)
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
