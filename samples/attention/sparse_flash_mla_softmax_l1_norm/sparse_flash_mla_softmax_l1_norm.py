# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the repository root for the full license text.
"""Staged cannbotdsl port of ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f."""

from functools import lru_cache
import math

import torch
from cannbotdsl import Buffer, MemLoc, TensorSpec, compile, dtypes, get_platform_info, host, make_layout, mem_copy
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.tensor import tile_slice

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    _LANES,
    _batch_prefixes,
    _bsnd_scores,
    _consume_metadata,
    _matmul,
    _metadata,
    _sequence_rows,
    _shapes,
    _valid_keys,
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


@kernel
def _mean_attention(scores, lse, lengths, output, scale: dtypes.float32):
    accum = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    score = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    head_lse = Buffer(MemLoc.UB, dtypes.float32, make_layout((lse.shape[1],)))
    tiles = scores.shape[2] // _LANES
    for task in range(get_block_idx(), scores.shape[0] * tiles, get_block_num()):
        row, tile = task // tiles, task % tiles
        lanes = max(0, min(dtypes.int32(lengths[row]) - tile * _LANES, _LANES))
        _zero_logits(accum)
        if lanes > 0:
            mem_copy(head_lse, lse[row, None].flatten())
            for head in range(scores.shape[1]):
                mem_copy(score, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
                _add_probabilities(accum, score, head_lse, head, scale, lanes)
            _average(accum, scores.shape[1], lanes)
        mem_copy(tile_slice(output[row, None].flatten(), (_LANES,), (tile,)), accum)


@lru_cache(maxsize=128)
def _mean_program(shapes, scale, blocks):
    @host
    def launch(scores, lse, lengths, output):
        _mean_attention[blocks](scores, lse, lengths, output, scale)

    types = (dtypes.float32, dtypes.float32, dtypes.int32, dtypes.float32)
    return compile(launch, *(TensorSpec(shape, dtype) for shape, dtype in zip(shapes, types)))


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
    cores = min(platform.vector_core_num, 2 * active_cube)
    if layout_q == "BSND" and indices is None and cores and width and q_flat.shape[0] <= 32:
        scores = _bsnd_scores(q, k, platform.cube_core_num)
        lse_rows = torch.nn.functional.pad(lse, (0, (-q.shape[-2]) % 8))
        lengths = _batch_prefixes(rows, q.shape[1], mask_mode, cmp_ratio, q.device)
        staging = torch.empty((q_flat.shape[0], scores.shape[2]), device=q.device, dtype=torch.float32)
        args = (scores, lse_rows, lengths, staging)
        blocks = min(cores, q_flat.shape[0] * scores.shape[2] // _LANES)
        _mean_program(_shapes(*args), softmax_scale, blocks)(*args)
        return staging[:, :width].contiguous().reshape(*row_shape, width)

    output = torch.zeros((q_flat.shape[0], width), device=q.device, dtype=torch.float32)
    for q_start, k_start, q_len, k_len, residual in rows:
        if q_len == 0 or k_len == 0:
            continue
        batch_keys = k_flat[k_start:k_start + k_len].float()
        active = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
        for offset in range(0, q_len, 32):
            end = min(offset + 32, q_len)
            start, stop = q_start + offset, q_start + end
            lengths = active[offset:end]
            if indices is not None:
                lengths = [min(value, width if limits is None else limits[start + i])
                           for i, value in enumerate(lengths)]
            count = max(lengths)
            if count == 0:
                continue
            if indices is None:
                key = batch_keys[:count]
            else:
                selection = indices[start:stop, :count].long()
                valid = torch.arange(count, device=q.device)[None, :] < torch.tensor(lengths, device=q.device)[:, None]
                key = batch_keys[selection.masked_fill(~valid, 0)]
            padded = torch.nn.functional.pad(key, (0, 0, 0, (-count) % _LANES))
            scores = _matmul(q_flat[start:stop].float(), padded, platform.cube_core_num).contiguous()
            lse_rows = torch.nn.functional.pad(lse[start:stop], (0, (-q.shape[-2]) % 8))
            active_rows = torch.tensor(lengths, dtype=torch.int32, device=q.device)
            staging = torch.empty((stop - start, padded.shape[-2]), device=q.device, dtype=torch.float32)
            args = (scores, lse_rows, active_rows, staging)
            blocks = min(cores, (stop - start) * padded.shape[-2] // _LANES)
            _mean_program(_shapes(*args), softmax_scale, blocks)(*args)
            output[start:stop, :count] = staging[:, :count]
    return output.reshape(*row_shape, width)
