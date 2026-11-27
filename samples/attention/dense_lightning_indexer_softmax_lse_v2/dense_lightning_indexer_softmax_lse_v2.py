# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the repository root for the full license text.
"""Staged cannbotdsl port of ops-transformer@888e30e8e8816e0a92b388cecdde0d44d286cd9f."""

from functools import lru_cache
from types import SimpleNamespace

import torch
from cannbotdsl import Buffer, MemLoc, TensorSpec, compile, dtypes, get_platform_info, host, make_layout, mem_copy
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.tensor import tile_slice

from samples.matmul.batch_matmul.batch_matmul import BatchMatmulKernel, BatchMatmulTiling


_LANES = 64
_NEGATIVE_MAX = -3.4028234663852886e38
_DTYPES = {
    torch.float16: dtypes.float16,
    torch.bfloat16: dtypes.bfloat16,
    torch.float32: dtypes.float32,
}


@lru_cache(maxsize=128)
def _cube_program(a_shape, b_shape, shape, device, cores, dtype, output_dtype, trans_a, trans_b):
    batch = a_shape[0]
    m, n, inner = shape
    with torch.npu.device(device):
        tiling = BatchMatmulTiling(m, n, inner, dtype, kern_trans_b=trans_b)
        tiling.AIC_NUM = cores
    ctx = SimpleNamespace(
        c_batch=(batch,), a_full=True, b_full=batch == b_shape[0], hf32=False,
        kern_trans_a=trans_a, bias=None, bias_full=False, a_terms=(), b_terms=(),
    )
    runner = BatchMatmulKernel(tiling, ctx)
    output_shape = (batch, tiling.m_tiles * tiling.base_m, tiling.n_tiles * tiling.base_n)
    bias_shape = (1, tiling.base_n)
    specs = (
        TensorSpec(a_shape, _DTYPES[dtype]),
        TensorSpec(b_shape, _DTYPES[dtype]),
        TensorSpec(output_shape, _DTYPES[output_dtype]),
        TensorSpec(bias_shape, dtypes.float32),
    )
    return compile(runner.run, *specs), output_shape, bias_shape


def _cube(a, b, shape, cores, *, output_dtype=torch.float32, trans_a=False, trans_b=True):
    program, output_shape, bias_shape = _cube_program(
        tuple(a.shape), tuple(b.shape), shape, a.device, cores, a.dtype, output_dtype, trans_a, trans_b,
    )
    output = torch.empty(output_shape, device=a.device, dtype=output_dtype)
    bias = torch.empty(bias_shape, device=a.device, dtype=torch.float32)
    program(a, b, output, bias)
    return output


@lru_cache(maxsize=128)
def _matmul_program(a_shape, b_shape, device, cube_cores):
    batch, m, inner = a_shape
    b_batch, n, _ = b_shape
    with torch.npu.device(device):
        tiling = BatchMatmulTiling(m, n, inner, torch.float32)
        tiling.AIC_NUM = cube_cores
    ctx = SimpleNamespace(
        c_batch=(batch,), a_full=True, b_full=batch == b_batch, hf32=False,
        kern_trans_a=False, bias=None, bias_full=False, a_terms=(), b_terms=(),
    )
    runner = BatchMatmulKernel(tiling, ctx)
    output_shape = (batch, tiling.m_tiles * tiling.base_m, tiling.n_tiles * tiling.base_n)
    bias_shape = (1, tiling.base_n)
    specs = [TensorSpec(shape, dtypes.float32) for shape in (a_shape, b_shape, output_shape, bias_shape)]
    return compile(runner.run, *specs), output_shape, bias_shape


def _matmul(a, b, cube_cores):
    """Reuse the repo's Cube kernel with compiled FP32 shapes and shared K."""
    squeeze = a.ndim == 2
    a = a.reshape(-1, *a.shape[-2:]).contiguous()
    b = b.reshape(-1, *b.shape[-2:]).contiguous()
    program, output_shape, bias_shape = _matmul_program(tuple(a.shape), tuple(b.shape), a.device, cube_cores)
    result = torch.empty(output_shape, device=a.device, dtype=torch.float32)
    unused_bias = torch.empty(bias_shape, device=a.device, dtype=torch.float32)
    program(a, b, result, unused_bias)
    result = result[:, :a.shape[1], :b.shape[1]]
    return result[0] if squeeze else result


@jit
def _reset(state, result):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        minimum = rr.vdups(_NEGATIVE_MAX, dtypes.float32, mask=mask)
        rr.vstore_first(state, 0, minimum)
        rr.vstore_first(state, 8, rr.vdups(0.0, dtypes.float32, mask=mask))
        rr.vstore_first(result, 0, minimum)


@jit
def _zero_logits(logits):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        rr.vstore(logits, 0, rr.vdups(0.0, dtypes.float32, mask=mask), mask)


@jit
def _add_head(logits, scores, weights, head):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        positive = rr.vmaxs(rr.vload(scores, 0), 0.0, mask=mask)
        weighted = rr.vmul(positive, rr.vload_broadcast(weights, head), mask=mask)
        rr.vstore(logits, 0, rr.vadd(rr.vload(logits, 0), weighted, mask=mask), mask)


@jit
def _merge_tile(logits, state, valid):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        tail, _ = rr.update_mask(valid, elem_bits=32)
        values = rr.vload(logits, 0)
        rr.vstore_first(state, 16, rr.vreduce_max(values, mask=tail))
        rr.vmem_bar("vst_vld")
        old_max = rr.vload_broadcast(state, 0)
        maximum = rr.vmax(old_max, rr.vload_broadcast(state, 16), mask=mask)
        old_sum = rr.vload_broadcast(state, 8)
        scaled = rr.vmul(old_sum, rr.vexp_sub(old_max, maximum, mask=mask), mask=mask)
        addend = rr.vreduce_sum(rr.vexp_sub(values, maximum, mask=tail), mask=tail)
        rr.vstore_first(state, 8, rr.vadd(scaled, addend, mask=mask))
        rr.vstore_first(state, 0, maximum)


@jit
def _finish(state, result):
    with vf(mode="simd"):
        mask = rr.full_mask(elem_bits=32)
        log_sum = rr.vlog(rr.vload_broadcast(state, 8), mask=mask)
        lse = rr.vadd(rr.vload_broadcast(state, 0), log_sum, mask=mask)
        rr.vstore_first(result, 0, lse)


@kernel
def _reduce_scores(scores, weights, lengths, output):
    logits = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    head_scores = Buffer(MemLoc.UB, dtypes.float32, make_layout((_LANES,)))
    weight_values = Buffer(MemLoc.UB, dtypes.float32, make_layout((weights.shape[1],)))
    state = Buffer(MemLoc.UB, dtypes.float32, make_layout((24,)))
    result = Buffer(MemLoc.UB, dtypes.float32, make_layout((8,)))
    for row in range(get_block_idx(), scores.shape[0], get_block_num()):
        active = dtypes.int32(lengths[row])
        _reset(state, result)
        if active > 0:
            mem_copy(weight_values, weights[row, None].flatten())
            for tile in range((active + _LANES - 1) // _LANES):
                _zero_logits(logits)
                for head in range(scores.shape[1]):
                    mem_copy(head_scores, tile_slice(scores[row, head, None].flatten(), (_LANES,), (tile,)))
                    _add_head(logits, head_scores, weight_values, head)
                valid = min(active - tile * _LANES, _LANES)
                _merge_tile(logits, state, valid)
            _finish(state, result)
        mem_copy(tile_slice(output, (1,), (row,)), tile_slice(result, (1,), (0,)))


@lru_cache(maxsize=128)
def _reduce_program(shapes, blocks):
    @host
    def launch(scores, weights, lengths, output):
        _reduce_scores[blocks](scores, weights, lengths, output)

    types = (dtypes.float32, dtypes.float32, dtypes.int32, dtypes.float32)
    return compile(launch, *(TensorSpec(shape, dtype) for shape, dtype in zip(shapes, types)))


def _shapes(*tensors):
    return tuple(tuple(tensor.shape) for tensor in tensors)


def _bsnd_scores(q, k, cube_cores):
    batch, seq_q, heads, dim = q.shape
    key_columns = (k.shape[1] + _LANES - 1) // _LANES * _LANES
    query = q.reshape(batch, seq_q * heads, dim).contiguous()
    key = k.reshape(batch, k.shape[1], dim).contiguous()
    scores = _cube(query, key, (seq_q * heads, key_columns, dim), cube_cores)
    return scores[:, :seq_q * heads, :key_columns].contiguous().reshape(batch * seq_q, heads, key_columns)


def _batch_prefixes(rows, seq_q, mask_mode, cmp_ratio, device):
    lengths = []
    for _, _, q_len, k_len, residual in rows:
        lengths.extend(_valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio))
        lengths.extend([0] * (seq_q - q_len))
    return torch.tensor(lengths, dtype=torch.int32, device=device)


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
        cumulative is None or len(cumulative) != batch + 1
        or cumulative[0] != 0 or cumulative[-1] != extent * (batch if layout == "BSND" else 1)
        or any(left > right for left, right in zip(cumulative, cumulative[1:]))
    ):
        raise ValueError(f"invalid cu_seq_lens_{name}")
    capacities = [end - start for start, end in zip(cumulative, cumulative[1:])]
    if used is None:
        used = capacities
    if len(used) != batch or any(not 0 <= size <= cap for size, cap in zip(used, capacities)):
        raise ValueError(f"invalid seq_used_{name}")
    return cumulative, used


def _sequence_rows(q, k, cu_seq_lens_q, cu_seq_lens_k, seq_used_q, seq_used_k,
                   cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio):
    if layout_q != layout_k or layout_q not in ("BSND", "TND"):
        raise ValueError("q and k must share BSND or TND layout")
    rank = 4 if layout_q == "BSND" else 3
    if q.dim() != rank or k.dim() != rank:
        raise ValueError(f"q and k must have rank {rank} for {layout_q}")
    if q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.device != k.device:
        raise ValueError("q and k must share a device and float16 or bfloat16 dtype")
    if q.shape[-1] != k.shape[-1] or not 1 <= q.shape[-2] <= 128 or k.shape[-2] != 1:
        raise ValueError("q and k must share D and have 1–128 query heads and 1 key head")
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
    offset = k_length * cmp_ratio + residual - q_length + 1
    return [max(0, min(k_length, (row + offset) // cmp_ratio)) for row in range(q_length)]


def _lse_metadata_words(total, cores):
    if total < cores:
        return [total, 0, 1, 0]
    per_core, remainder = divmod(total, cores)
    if remainder == 0:
        return [cores, 0, per_core, 0]
    return [remainder, cores - remainder, per_core + 1, per_core]


def _metadata(words, device, size=64):
    return torch.tensor(words + [0] * (size - len(words)), dtype=torch.int32, device=device)


def _consume_metadata(metadata, expected, device, size=64):
    if metadata is None:
        return expected
    if not metadata.is_contiguous() or metadata.shape != (size,) or metadata.dtype != torch.int32 or metadata.device != device:
        raise ValueError(f"metadata must be contiguous int32[{size}] on the query device")
    fields = metadata[:len(expected)].tolist()
    if fields != expected:
        raise ValueError("metadata does not match the query lengths and NPU core allocation")
    return fields


def _lse_metadata_size(q):
    capacity = q.numel() // (q.shape[-2] * q.shape[-1])
    return 136 + 8 * min(capacity, 65536) if capacity else 64


def dense_lightning_indexer_softmax_lse_v2_metadata(
    query_index, key_index, *,
    cu_seq_lens_q=None, cu_seq_lens_k=None, seq_used_q=None, seq_used_k=None,
    cmp_residual_k=None, layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1,
):
    """Build the Ascend 950 metadata header and zero its reserved words."""
    q = query_index
    rows = _sequence_rows(q, key_index, cu_seq_lens_q, cu_seq_lens_k, seq_used_q,
                          seq_used_k, cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio)
    cores = get_platform_info(stream=torch.npu.current_stream(q.device)).cube_core_num
    return _metadata(_lse_metadata_words(sum(row[2] for row in rows), cores), q.device, _lse_metadata_size(q))


def dense_lightning_indexer_softmax_lse_v2(
    query_index, key_index, weight, *,
    cu_seq_lens_q=None, cu_seq_lens_k=None, seq_used_q=None, seq_used_k=None,
    cmp_residual_k=None, metadata=None,
    layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1,
):
    """Return FP32 indexer log-sum-exp in [B, 1, S1] or [1, T1]."""
    q, k = query_index, key_index
    rows = list(_sequence_rows(q, k, cu_seq_lens_q, cu_seq_lens_k, seq_used_q,
                               seq_used_k, cmp_residual_k, layout_q, layout_k, mask_mode, cmp_ratio))
    if q.shape[-1] != 128:
        raise ValueError("indexer head dim must be 128")
    if weight.shape != q.shape[:-1] or weight.dtype != torch.float32 or weight.device != q.device:
        raise ValueError("weight must be FP32 with the query shape excluding D")
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    w_flat = weight.reshape(-1, weight.shape[-1])
    platform = get_platform_info(stream=torch.npu.current_stream(q.device))
    expected = _lse_metadata_words(sum(row[2] for row in rows), platform.cube_core_num)
    front, tail, _, _ = _consume_metadata(metadata, expected, q.device, _lse_metadata_size(q))
    cores = min(platform.vector_core_num, 2 * (front + tail))
    if layout_q == "BSND" and cores and k.shape[1] and q_flat.shape[0] <= 32:
        output = torch.empty(q_flat.shape[0], device=q.device, dtype=torch.float32)
        scores = _bsnd_scores(q, k, platform.cube_core_num)
        weights = torch.nn.functional.pad(w_flat, (0, (-weight.shape[-1]) % 8))
        lengths = _batch_prefixes(rows, q.shape[1], mask_mode, cmp_ratio, q.device)
        args = (scores, weights, lengths, output)
        _reduce_program(_shapes(*args), min(cores, q_flat.shape[0]))(*args)
        return output.reshape(q.shape[0], 1, q.shape[1])

    output = torch.full((q_flat.shape[0],), _NEGATIVE_MAX, device=q.device, dtype=torch.float32)
    for q_start, k_start, q_len, k_len, residual in rows:
        if q_len == 0 or k_len == 0:
            continue
        key = k_flat[k_start:k_start + k_len].float()
        padded_key = torch.nn.functional.pad(key, (0, 0, 0, (-k_len) % _LANES))
        lengths = _valid_keys(q_len, k_len, residual, mask_mode, cmp_ratio)
        for offset in range(0, q_len, 32):
            end = min(offset + 32, q_len)
            start = q_start + offset
            stop = q_start + end
            scores = _matmul(q_flat[start:stop].float(), padded_key, platform.cube_core_num).contiguous()
            weights = torch.nn.functional.pad(w_flat[start:stop], (0, (-weight.shape[-1]) % 8))
            active = torch.tensor(lengths[offset:end], dtype=torch.int32, device=q.device)
            args = (scores, weights, active, output[start:stop])
            _reduce_program(_shapes(*args), min(cores, end - offset))(*args)
    if layout_q == "BSND":
        return output.reshape(q.shape[0], 1, q.shape[1])
    return output.unsqueeze(0)
