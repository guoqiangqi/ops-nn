# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unchanged packing, independent golden and public contract used by whitebox100.

Legacy case sets and command-line drivers are intentionally not included.
"""

from __future__ import annotations
from dataclasses import dataclass
import inspect
import math
import torch

D, V, ROPE, ROW_BYTES, TILE = 576, 512, 64, 656, 128
SCALE = 1.0 / 24.0
Q_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
KV_DTYPES = {"float8_e4m3fn": torch.float8_e4m3fn, "int8": torch.int8}


@dataclass(frozen=True)
class GeneralizationSpec:
    name: str
    layout_q: str = "TND"
    q_dtype: str = "bfloat16"
    kv_dtype: str = "float8_e4m3fn"
    q_lengths: tuple[int, ...] = (3, 1)
    kv_lengths: tuple[int, ...] = (37, 19)
    storage_s1: int = 4
    omit_actual_q: bool = False
    n_heads: int = 64
    k: int = 17
    block_size: int = 128
    sparse_mode: int = 3
    sinks_kind: str = "none"
    return_stats: bool = True
    prefix_lengths: tuple[int, ...] | None = None
    page_gaps: bool = False
    seed: int = 20261102


def _prefix(values):
    result = [0]
    for value in values:
        result.append(result[-1] + value)
    return result


def make_generalization_case(spec):
    """Pack 512 quant bytes + 64 Q_T rope values + four FP32 scales.

    INT8 is symmetric: there is no zero point or offset in an ASC QSFA row.
    The returned public KV is a bitwise view, never a numeric cast of bytes.
    """
    if len(spec.q_lengths) != len(spec.kv_lengths):
        raise ValueError("actual Q/KV batch counts differ")
    if spec.layout_q not in ("TND", "BSND"):
        raise ValueError("layout_q must be TND or BSND")
    if spec.omit_actual_q and spec.layout_q != "BSND":
        raise ValueError("TND requires cumulative actual Q ends")
    if spec.layout_q == "BSND" and max(spec.q_lengths) > spec.storage_s1:
        raise ValueError("actual Q exceeds BSND storage")
    if spec.omit_actual_q and any(x != spec.storage_s1 for x in spec.q_lengths):
        raise ValueError("omitted BSND actual Q means every storage row is valid")
    gen = torch.Generator().manual_seed(spec.seed)
    q_dtype, kv_dtype = Q_DTYPES[spec.q_dtype], KV_DTYPES[spec.kv_dtype]
    batches = len(spec.q_lengths)
    pages = math.ceil(max(1, max(spec.kv_lengths)) / spec.block_size)
    kv_storage = pages * spec.block_size
    shape = (batches, kv_storage, V)
    if kv_dtype == torch.int8:
        raw = torch.randint(-8, 9, shape, generator=gen, dtype=torch.int8)
        # Signed extrema on both sides of all four group128 boundaries.
        raw[..., (0, 128, 256, 384)] = -128
        raw[..., (127, 255, 383, 511)] = 127
    else:
        raw = (torch.randn(shape, generator=gen) * 2).to(kv_dtype)
    scales = 0.125 + torch.rand((batches, kv_storage, 4), generator=gen) * 0.375
    rope = (torch.randn((batches, kv_storage, ROPE), generator=gen) * 0.5).to(q_dtype)
    nope = (raw.float() * scales.repeat_interleave(128, dim=-1)).to(q_dtype)
    logical_k = torch.cat((nope, rope), dim=-1)
    packed = torch.cat(
        (raw.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)),
        dim=-1,
    )
    assert packed.shape[-1] == ROW_BYTES
    table = torch.randperm(batches * pages, generator=gen).reshape(batches, pages).int()
    physical = torch.empty(
        (batches * pages, spec.block_size, 1, ROW_BYTES), dtype=torch.uint8
    )
    physical[table.long().flatten()] = packed.reshape_as(physical)
    rows = sum(spec.q_lengths) if spec.layout_q == "TND" else batches * spec.storage_s1
    q_flat = (torch.randn((rows, spec.n_heads, D), generator=gen) * 0.25).to(q_dtype)
    q = (
        q_flat
        if spec.layout_q == "TND"
        else q_flat.reshape(batches, spec.storage_s1, spec.n_heads, D)
    )
    indices = torch.full((rows, spec.k), -1, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    row_batch, row_local, valid_q = [], [], []
    for b, q_len in enumerate(spec.q_lengths):
        storage = q_len if spec.layout_q == "TND" else spec.storage_s1
        for local in range(storage):
            row = len(row_batch)
            row_batch.append(b)
            row_local.append(local)
            valid_q.append(local < q_len)
            if local >= q_len:
                # Poison padded rows: kernel must suppress them using actualQ,
                # independently of their nonzero Q and nonempty sparse indices.
                indices[row] = 0
                continue
            visible = spec.kv_lengths[b]
            if spec.sparse_mode == 3:
                visible = visible - q_len + local + 1
            wanted = (
                spec.k
                if spec.prefix_lengths is None
                else spec.prefix_lengths[row % len(spec.prefix_lengths)]
            )
            count = max(0, min(spec.k, visible, spec.kv_lengths[b], wanted))
            counts[row] = count
            if count:
                indices[row, :count] = torch.randint(
                    visible, (count,), generator=gen, dtype=torch.int32
                )
    indices = (
        indices.reshape(rows, 1, spec.k)
        if spec.layout_q == "TND"
        else indices.reshape(batches, spec.storage_s1, 1, spec.k)
    )
    sinks = None
    if spec.sinks_kind == "zero":
        sinks = torch.zeros(spec.n_heads, dtype=torch.float32)
    elif spec.sinks_kind == "finite":
        sinks = torch.randn(spec.n_heads, generator=gen)
    elif spec.sinks_kind != "none":
        raise ValueError("unknown sinks_kind")
    actual_q = (
        None
        if spec.omit_actual_q
        else torch.tensor(
            _prefix(spec.q_lengths)[1:] if spec.layout_q == "TND" else spec.q_lengths,
            dtype=torch.int32,
        )
    )
    return dict(
        spec=spec,
        q=q,
        indices=indices,
        sinks=sinks,
        actual_q=actual_q,
        actual_kv=torch.tensor(spec.kv_lengths, dtype=torch.int32),
        raw=raw,
        scales=scales,
        rope=rope,
        logical_k=logical_k,
        packed=packed,
        physical=physical,
        table=table,
        counts=counts,
        row_batch=row_batch,
        row_local=row_local,
        valid_q=torch.tensor(valid_q, dtype=torch.bool),
    )


def reference_generalization_online(case):
    """Independent tile128 reference with Q_T dequant/P/output rounding."""
    spec, q = case["spec"], case["q"].reshape(-1, case["spec"].n_heads, D)
    n, q_dtype = spec.n_heads, Q_DTYPES[spec.q_dtype]
    out = torch.zeros((q.shape[0], n, V), dtype=q_dtype)
    maximum = torch.full((q.shape[0], n), -float("inf"), dtype=torch.float32)
    total = torch.zeros((q.shape[0], n), dtype=torch.float32)
    # ASC Torch replaces omitted sinks with zero. A query with no selected KV
    # still uses the early-empty output/max/sum contract, even with sinks.
    sinks = torch.zeros(n) if case["sinks"] is None else case["sinks"].float()
    indices = case["indices"].reshape(-1, spec.k)
    for row, b in enumerate(case["row_batch"]):
        count = int(case["counts"][row])
        if not count or not bool(case["valid_q"][row]):
            continue
        selected = case["logical_k"][b, indices[row, :count].long()].float()
        row_max, row_sum = sinks.clone(), torch.ones(n)
        accumulator = torch.zeros((n, V), dtype=torch.float32)
        for begin in range(0, count, TILE):
            tile = selected[begin : begin + TILE]
            scores = q[row].float() @ tile.T * SCALE
            new_max = torch.maximum(row_max, scores.max(dim=1).values)
            correction = torch.exp(row_max - new_max)
            weights = torch.exp(scores - new_max[:, None])
            row_sum = row_sum * correction + weights.sum(dim=1)
            accumulator = (
                accumulator * correction[:, None]
                + weights.to(q_dtype).float() @ tile[:, :V]
            )
            row_max = new_max
        out[row] = (accumulator / row_sum[:, None]).to(q_dtype)
        maximum[row], total[row] = row_max, row_sum
    return _reshape_results(spec, out, maximum, total)


def _reshape_results(spec, out, maximum, total):
    if spec.layout_q == "BSND":
        b, s, n = len(spec.q_lengths), spec.storage_s1, spec.n_heads
        return (
            out.reshape(b, s, n, V),
            maximum.reshape(b, 1, s, n),
            total.reshape(b, 1, s, n),
        )
    return out, maximum.unsqueeze(0), total.unsqueeze(0)


def _assert_packing(case):
    packed, spec = case["packed"], case["spec"]
    assert torch.equal(
        packed[..., :V].view(KV_DTYPES[spec.kv_dtype]).float(), case["raw"].float()
    )
    assert torch.equal(
        packed[..., V : V + ROPE * 2].contiguous().view(Q_DTYPES[spec.q_dtype]),
        case["rope"],
    )
    assert torch.equal(
        packed[..., V + ROPE * 2 :].contiguous().view(torch.float32), case["scales"]
    )
    recovered = case["physical"][case["table"].long().flatten()].reshape_as(packed)
    assert torch.equal(recovered, packed)


def check_public_contract(function):
    signature = inspect.signature(function)
    required = (
        "query",
        "key",
        "value",
        "sparse_indices",
        "scale_value",
        "key_quant_mode",
        "value_quant_mode",
    )
    defaults = dict(
        key_dequant_scale=None,
        value_dequant_scale=None,
        block_table=None,
        actual_seq_lengths_query=None,
        actual_seq_lengths_kv=None,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="BSND",
        sparse_mode=3,
        pre_tokens=(1 << 63) - 1,
        next_tokens=(1 << 63) - 1,
        attention_mode=0,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        key_dtype=None,
        value_dtype=None,
        sinks=None,
        return_softmax_lse=False,
    )
    assert tuple(signature.parameters) == required + tuple(defaults), str(signature)
    for name in required:
        parameter = signature.parameters[name]
        assert parameter.default is inspect.Parameter.empty, name
        assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, name
    for name, value in defaults.items():
        parameter = signature.parameters[name]
        assert parameter.default == value, (name, parameter.default, value)
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, name
    return dict(pass_=True, signature=str(signature), source="ASC Torch public wrapper")
