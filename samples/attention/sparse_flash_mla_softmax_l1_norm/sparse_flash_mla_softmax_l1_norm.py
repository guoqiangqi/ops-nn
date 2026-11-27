# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the repository root for the full license text.
"""CANNBot-DSL port of ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f."""

from functools import lru_cache
import math

import torch
from cannbotdsl import Buffer, Constexpr, MemLoc, RingBuffer, TensorSpec, compile, const_expr, dtypes, get_platform_info, host, make_layout, mem_copy
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _DTYPES,
    _QueryKeyTile,
    _consume_metadata,
    _metadata,
    _row_descriptors,
    _sequence_rows,
    _shapes,
    _zero_logits,
)


@jit
def _add_probabilities(accum, scores, head_lse, head, scale, lanes):
    with vf(mode="simd"):
        mask, _ = rr.update_mask(lanes, elem_bits=32)
        logit = rr.vmuls(rr.vload(scores, 0), scale, mask=mask)
        prob = rr.vexp_sub(logit, rr.vload_broadcast(head_lse, head), mask=mask)
        rr.vstore(accum, 0, rr.vadd(rr.vload(accum, 0), prob, mask=mask), mask)


@jit
def _average(accum, divisor, lanes):
    with vf(mode="simd"):
        mask, _ = rr.update_mask(lanes, elem_bits=32)
        mean = rr.vmuls(rr.vload(accum, 0), 1.0 / divisor, mask=mask)
        rr.vstore(accum, 0, mean, mask)


@jit
def _gather_key_tile(cube, k, indices, start, offset, row, valid):
    destination = cube.key.next_write()
    for slot in range(valid):
        index = dtypes.int32(indices[row, offset + slot]) + start
        mem_copy(destination[slot:slot + 1, None], k[index:index + 1, None])


@kernel
def _mla_l1_mix(q, k, lse, descriptors, indices, output, scale: dtypes.float32, sparse: Constexpr[bool]):
    heads, dim = q.shape[1:]
    cube = _QueryKeyTile(heads, dim, q.dtype)
    scores = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((cube.cube_heads, _LANES)), depth=2)
    probability = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    head_lse = Buffer(MemLoc.UB, dtypes.float32, make_layout(((heads + 7) // 8 * 8,)))
    for row in range(get_block_idx(), q.shape[0], get_block_num()):
        start = dtypes.int32(descriptors[row, 0])
        active = dtypes.int32(descriptors[row, 1])
        if const_expr(sparse):
            key_length = dtypes.int32(descriptors[row, 2])
            # Stop at the first sentinel and keep all GM gathers in this batch.
            for slot in range(active):
                index = dtypes.int32(indices[row, slot])
                if index < 0 or index >= key_length:
                    active = min(active, slot)
        if active > 0:
            cube.load_query(q[row, None, None].reshape((heads, dim)))
            query = cube.query.next_read()
            if get_subblock_id() == 0:
                mem_copy(head_lse[:heads], lse[row, None].flatten())
            for offset in range(0, active, _LANES):
                valid = min(active - offset, _LANES)
                if const_expr(sparse):
                    _gather_key_tile(cube, k, indices, start, offset, row, valid)
                    cube.multiply(scores, query)
                else:
                    cube.compute(k[start + offset:start + offset + valid, None], valid, scores, query)
                if get_subblock_id() == 0:
                    tile = scores.next_read()
                    _zero_logits(probability)
                    for head in range(heads):
                        _add_probabilities(probability, tile[head, None].flatten(), head_lse, head, scale, valid)
                    _average(probability, heads, valid)
                    mem_copy(output[row, offset:offset + valid].flatten(), probability[:valid])
        if get_subblock_id() == 0:
            if active < output.shape[1]:
                _zero_logits(probability)
                for offset in range(active, output.shape[1], _LANES):
                    valid = min(output.shape[1] - offset, _LANES)
                    mem_copy(output[row, offset:offset + valid].flatten(), probability[:valid])


@lru_cache(maxsize=128)
def _l1_mix_program(shapes, dtype, scale, blocks, sparse):
    @host
    def launch(q, k, lse, descriptors, indices, output):
        _mla_l1_mix[blocks](q, k, lse, descriptors, indices, output, scale, sparse)

    types = (_DTYPES[dtype], _DTYPES[dtype], dtypes.float32, dtypes.int32, dtypes.int32, dtypes.float32)
    return compile(launch, *(TensorSpec(shape, value_type) for shape, value_type in zip(shapes, types)))


def _l1_metadata_words(total, core_count):
    cores = min(total, core_count, 36)
    if cores == 0:
        return [0] * 5
    per_core, remainder = divmod(total, cores)
    return [total, per_core + int(remainder != 0), per_core, cores - remainder if remainder else 0, cores]


def sparse_flash_mla_softmax_l1_norm_metadata(
    q, k, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
    cmp_residual_k=None, cmp_ratio=1, mask_mode=0, layout_q="BSND", layout_k="BSND",
):
    """Build the Ascend 950 strided-task metadata header."""
    rows = _sequence_rows(q, k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                          cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio)
    if q.shape[-1] != 512:
        raise ValueError("MLA head dim must be 512 on Ascend 950")
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(_l1_metadata_words(sum(row[2] for row in rows), cores), q.device)


def sparse_flash_mla_softmax_l1_norm(
    q, k, softmax_lse, *, sparse_indices=None, cu_seqlens_q=None, cu_seqlens_k=None,
    seqused_q=None, seqused_k=None, cmp_residual_k=None, topk_length=None, metadata=None,
    softmax_scale=1.0, max_seqlen_k=0, cmp_ratio=1, mask_mode=0, layout_q="BSND", layout_k="BSND",
):
    """Average main-attention probabilities across each query head group."""
    rows = list(_sequence_rows(q, k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
                               cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio))
    if q.shape[-1] != 512:
        raise ValueError("MLA head dim must be 512 on Ascend 950")
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    row_shape = (*q.shape[:-2], 1)
    lse_shape = (q.shape[0], 1, q.shape[1], q.shape[-2]) if layout_q == "BSND" else (1, q.shape[0], q.shape[-2])
    if softmax_lse.shape != lse_shape or softmax_lse.dtype != torch.float32 or softmax_lse.device != q.device:
        raise ValueError(f"softmax_lse must be FP32 with shape {lse_shape} on the query device")
    if sparse_indices is not None:
        if (sparse_indices.shape[:-1] != row_shape or sparse_indices.dtype != torch.int32
                or sparse_indices.device != q.device or sparse_indices.shape[-1] == 0):
            raise ValueError("sparse_indices must be nonempty int32 with one row per query")
        width = sparse_indices.shape[-1]
        indices = sparse_indices.reshape(-1, width)
        if mask_mode == 0 and topk_length is None:
            raise ValueError("topk_length is required for sparse_indices with mask_mode=0")
    else:
        width = k.shape[-3] if layout_k == "BSND" else max_seqlen_k
        if layout_k == "TND" and (width <= 0 or any(row[3] > width for row in rows)):
            raise ValueError("max_seqlen_k must cover the largest dense TND key length")
        indices = None
    if topk_length is not None:
        if (indices is None or topk_length.shape != row_shape or topk_length.dtype != torch.int32
                or topk_length.device != q.device):
            raise ValueError("topk_length must be int32 with one value per sparse query")
        limits = topk_length.reshape(-1).tolist()
        if any(not 0 <= limit <= width for limit in limits):
            raise ValueError("topk_length must be in [0, sparse_indices width]")
    else:
        limits = None
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    lse = softmax_lse.reshape(q_flat.shape[0], q.shape[-2])
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected = _l1_metadata_words(sum(row[2] for row in rows), platform.cube_core_num)
    _, _, _, _, active_cube = _consume_metadata(metadata, expected, q.device)
    if active_cube and width and k_flat.shape[0]:
        sparse = indices is not None
        slot_limits = (limits if limits is not None else [width] * q_flat.shape[0]) if sparse else None
        descriptors = _row_descriptors(rows, q_flat.shape[0], mask_mode, cmp_ratio, q.device, limits=slot_limits)
        output = torch.empty((q_flat.shape[0], width), device=q.device, dtype=torch.float32)
        selection = indices.contiguous() if sparse else descriptors
        args = (q_flat.contiguous(), k_flat.contiguous(), lse.contiguous(), descriptors, selection, output)
        _l1_mix_program(_shapes(*args), q.dtype, softmax_scale, active_cube, sparse)(*args)
        return output.reshape(*row_shape, width)
    return torch.zeros((*row_shape, width), device=q.device, dtype=torch.float32)
