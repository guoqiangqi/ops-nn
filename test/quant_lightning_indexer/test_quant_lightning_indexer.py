# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent MXFP8 reference and precision tests for Kimi QLI.

Numerics follow ops-transformer/quant_lightning_indexer_v2/tests/pytest/
quant_lightning_indexer_v2_golden.py (CANN Open Software License 2.0), source SHA256
 d91750aca923bec7f9b535ff70bdcb2858fc73a266cefbd0d657408766e5c720.
FP32 QK/head FMA and final BF16 CAST_ROUND are checked on every output row.
The thirteen typical fixtures and the short LD fixture retain their original inputs. Large prefill
references process Q/K in blocks; they do not sample rows or change the inputs.
"""

import os
import random
from itertools import accumulate

import pytest
import torch

from _samples_path import load_sample

HEADS = 32
DIM = 128
TOPK = 2048
SCORE_RTOL = 1 / 128
SCORE_ATOL = 1e-4
BOUNDARY_RTOL = 0.001
FAILURE_RATIO = 0.005
REFERENCE_QUERY_ROWS = 256
REFERENCE_KEY_ROWS = 8192


def _cpu_has_fused_addcmul():
    # Test both scalar and SIMD tails before using the faster FP32 FMA path.
    a = torch.full((65,), 1 + 2.0**-23)
    c = torch.full((65,), -(1 + 2.0**-22))
    return all(
        torch.equal(
            torch.addcmul(c[:n], a[:n], a[:n]),
            (c[:n].double() + a[:n].double() * a[:n].double()).float(),
        )
        for n in (1, 7, 32, 65)
    )


_CPU_FUSED_ADDCMUL = _cpu_has_fused_addcmul()


def _fp32_fma(lhs, rhs, acc):
    if _CPU_FUSED_ADDCMUL:
        return torch.addcmul(acc, lhs, rhs)
    return (acc.double() + lhs.double() * rhs.double()).float()


def _cast_round_bf16(value):
    value = value.float().contiguous()
    bits = (value.view(torch.int32) + 0x8000) & -0x10000
    return torch.where(
        torch.isfinite(value), bits.view(torch.float32), value
    ).bfloat16()


def _decode_mxfp8(values, scale):
    raw = scale.view(torch.uint8).reshape(*values.shape[:-1], DIM // 32)
    factors = torch.exp2(raw.float() - 127)
    factors = factors.masked_fill(raw == 255, float("nan"))
    return values.float() * factors.repeat_interleave(32, dim=-1)


def _random_fp8(shape, generator):
    raw = torch.randint(0, 254, shape, generator=generator, dtype=torch.uint8)
    return (raw + (raw >= 127).to(torch.uint8)).view(torch.float8_e4m3fn)


def _make_inputs(
    query_lengths,
    key_lengths,
    *,
    seed=202610316088,
    page=128,
    mask=3,
    cp=True,
    world=1,
    rank=0,
    stride=128,
    causal=None,
    used=None,
    signed=False,
    pattern="random",
    offset=False,
):
    generator = torch.Generator().manual_seed(seed)
    pages = [(length + page - 1) // page for length in key_lengths]
    blocks, total = sum(pages), sum(query_lengths)
    permutation = torch.randperm(blocks, generator=generator).int()
    table = torch.full((len(pages), max(pages, default=0)), -1, dtype=torch.int32)
    cursor = 0
    for batch, count in enumerate(pages):
        table[batch, :count] = permutation[cursor : cursor + count]
        cursor += count
    data = dict(
        q=_random_fp8((total, HEADS, DIM), generator),
        k=_random_fp8((blocks, page, 1, DIM), generator),
        w=torch.randn((total, HEADS), generator=generator) / 16,
        descale_q=torch.randint(
            120, 126, (total, HEADS, 2, 2), generator=generator, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
        descale_k=torch.randint(
            120, 126, (blocks, page, 1, 2, 2), generator=generator, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
        cu_seqlens_q=torch.tensor([0, *accumulate(query_lengths)], dtype=torch.int32),
        seqused_k=torch.tensor(key_lengths, dtype=torch.int32),
        block_table=table,
        causal_seqlens_kv_global=torch.tensor(
            causal
            if causal is not None
            else [max(q, k * world) for q, k in zip(query_lengths, key_lengths)],
            dtype=torch.int32,
        ),
        topk=TOPK,
        mask_mode=mask,
        enable_dcp=cp,
        cp_world=world,
        cp_rank=rank,
        cp_kv_cache_interleave_size=stride,
    )
    if not signed:
        data["w"].abs_()
    if used is not None:
        data["seqused_q"] = torch.tensor(used, dtype=torch.int32)
    if pattern == "ones":
        data["q"].fill_(1)
        data["k"].fill_(1)
        data["descale_q"].view(torch.uint8).fill_(127)
        data["descale_k"].view(torch.uint8).fill_(127)
        data["w"].fill_(1 / HEADS)
    elif pattern == "zero_q":
        data["q"].view(torch.uint8).zero_()
    elif pattern == "zero_weights":
        data["w"].zero_()
    elif pattern == "negative_relu":
        data["q"].fill_(1)
        data["k"].fill_(-1)
    if offset:
        data["output_idx_offset"] = torch.randint(
            0, 1000001, (total, 1), generator=generator, dtype=torch.int32
        )
    return data


def _make_fixed_work_inputs(batch, key_length):
    # The original four fixtures share 8192 pages; the short LD fixture uses 256.
    page = 128
    blocks = batch * (key_length // page)
    qgen = torch.Generator().manual_seed(202611097003)
    q = _random_fp8((8, HEADS, DIM), qgen)
    qs = torch.randint(120, 126, (8, HEADS, 2, 2), generator=qgen, dtype=torch.uint8)
    weights = (torch.randn((8, HEADS), generator=qgen) / 16).abs()
    return dict(
        q=q.view(torch.uint8).repeat(batch, 1, 1).view(torch.float8_e4m3fn),
        k=_random_fp8(
            (blocks, page, 1, DIM), torch.Generator().manual_seed(202611097001)
        ),
        w=weights.repeat(batch, 1),
        descale_q=qs.repeat(batch, 1, 1, 1).view(torch.float8_e8m0fnu),
        descale_k=torch.randint(
            120,
            126,
            (blocks, page, 1, 2, 2),
            generator=torch.Generator().manual_seed(202611097004),
            dtype=torch.uint8,
        ).view(torch.float8_e8m0fnu),
        block_table=torch.randperm(
            blocks, generator=torch.Generator().manual_seed(202611097002)
        )
        .int()
        .reshape(batch, key_length // page),
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32) * 8,
        seqused_k=torch.full((batch,), key_length, dtype=torch.int32),
        causal_seqlens_kv_global=torch.full((batch,), key_length, dtype=torch.int32),
        topk=TOPK,
        mask_mode=3,
        enable_dcp=True,
        cp_world=1,
        cp_rank=0,
        cp_kv_cache_interleave_size=128,
    )


def _visible_counts(data, batch):
    cu = data["cu_seqlens_q"]
    span = int(cu[batch + 1] - cu[batch])
    used_q = data.get("seqused_q")
    used = span if used_q is None or not used_q.numel() else int(used_q[batch])
    length = int(data["seqused_k"][batch])
    if data["mask_mode"] == 0:
        counts = torch.full((span,), length, dtype=torch.int64)
    else:
        # Enumerate global K positions independently of the kernel prefix formula.
        positions = torch.arange(length, dtype=torch.int64)
        end = length
        if data["enable_dcp"]:
            stride = data["cp_kv_cache_interleave_size"]
            positions = (
                positions // stride * data["cp_world"] + data["cp_rank"]
            ) * stride + positions % stride
            end = int(data["causal_seqlens_kv_global"][batch])
        cutoff = end - used + torch.arange(span, dtype=torch.int64)
        counts = torch.searchsorted(positions, cutoff, right=True)
    counts[used:] = 0
    return counts


def _reference_blocks(data):
    cu = data["cu_seqlens_q"].tolist()
    page = data["k"].shape[1]
    for batch, (start, end) in enumerate(zip(cu, cu[1:])):
        counts = _visible_counts(data, batch)
        length = int(counts.max()) if counts.numel() else 0
        if length:
            tokens = torch.arange(length)
            physical = data["block_table"][batch, tokens // page].long()
            keys = _decode_mxfp8(
                data["k"][physical, tokens % page, 0],
                data["descale_k"][physical, tokens % page, 0],
            )
        for begin in range(start, end, REFERENCE_QUERY_ROWS):
            stop = min(end, begin + REFERENCE_QUERY_ROWS)
            visible = counts[begin - start : stop - start]
            local_length = int(visible.max())
            scores = torch.full((stop - begin, local_length), -float("inf"))
            active = (visible > 0).nonzero().flatten()
            if local_length:
                query = _decode_mxfp8(
                    data["q"][begin:stop][active], data["descale_q"][begin:stop][active]
                )
                weights = data["w"][begin:stop][active]
                for key_start in range(0, local_length, REFERENCE_KEY_ROWS):
                    key_end = min(local_length, key_start + REFERENCE_KEY_ROWS)
                    qk = (
                        (query.flatten(0, 1) @ keys[key_start:key_end].T)
                        .reshape(-1, HEADS, key_end - key_start)
                        .clamp_min_(0)
                    )
                    acc = torch.zeros((active.numel(), key_end - key_start))
                    for head in range(HEADS):
                        acc = _fp32_fma(qk[:, head], weights[:, head : head + 1], acc)
                    scores[active, key_start:key_end] = _cast_round_bf16(acc).float()
                    del qk, acc
                scores.masked_fill_(
                    torch.arange(local_length)[None, :] >= visible[:, None],
                    -float("inf"),
                )
            yield begin, stop, scores, visible


def _check_topk(indices, values, scores, visible, offsets):
    """Check exact structure, ASC TopK boundaries and gathered BF16 scores."""
    width = indices.shape[-1]
    counts = visible.clamp_max(width)
    valid = torch.arange(width)[None, :] < counts[:, None]
    assert ((indices >= 0) == valid).all(), "valid count or padding mismatch"
    assert (indices[~valid] == -1).all(), "padding index must be -1"
    assert torch.isneginf(values[~valid]).all(), "padding score must be -inf"
    assert torch.isfinite(values[valid]).all(), "valid scores must be finite"
    local = indices.long() - offsets
    assert (local[valid] >= 0).all(), "negative local index"
    assert (local < visible[:, None])[valid].all(), "invisible or out-of-range index"
    ordered = local.masked_fill(~valid, -1).sort(-1).values
    assert not ((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])).any(), (
        "duplicate index"
    )
    if not valid.any():
        return 0, 0
    chosen = scores.gather(1, local.clamp(0, scores.shape[1] - 1))
    compared = values.float()
    outliers = (
        (~torch.isclose(compared, chosen, rtol=SCORE_RTOL, atol=SCORE_ATOL) & valid)
        .sum()
        .item()
    )
    golden_values, golden_indices = scores.topk(min(width, scores.shape[1]), dim=-1)
    if golden_values.shape[1] < width:
        pad = width - golden_values.shape[1]
        golden_values = torch.nn.functional.pad(
            golden_values, (0, pad), value=-float("inf")
        )
        golden_indices = torch.nn.functional.pad(golden_indices, (0, pad))
    boundary = golden_values.gather(1, (counts - 1).clamp_min(0)[:, None])
    sentinel = scores.shape[1]
    actual_sorted = local.masked_fill(~valid, sentinel).sort(-1).values.contiguous()
    golden_sorted = (
        golden_indices.masked_fill(~valid, sentinel).sort(-1).values.contiguous()
    )
    in_golden = (
        golden_sorted.gather(
            1,
            torch.searchsorted(golden_sorted, local.contiguous()).clamp_max(width - 1),
        )
        == local
    )
    in_actual = (
        actual_sorted.gather(
            1,
            torch.searchsorted(actual_sorted, golden_indices.contiguous()).clamp_max(
                width - 1
            ),
        )
        == golden_indices
    )
    near_chosen = (chosen - boundary).abs() <= BOUNDARY_RTOL * boundary.abs()
    near_golden = (golden_values - boundary).abs() <= BOUNDARY_RTOL * boundary.abs()
    bad_boundary = (
        (valid & ~in_golden & ~near_chosen) | (valid & ~in_actual & ~near_golden)
    ).any(-1)
    if bad_boundary.any():
        ranked_actual = (
            compared.masked_fill(~valid, -float("inf")).sort(-1, descending=True).values
        )
        ranked_golden = golden_values.sort(-1, descending=True).values
        ranked_close = torch.isclose(
            ranked_actual, ranked_golden, rtol=SCORE_RTOL, atol=SCORE_ATOL
        )
        reviewed = (~ranked_close & valid).sum(-1) <= FAILURE_RATIO * counts
        assert reviewed[bad_boundary].all(), "TopK boundary mismatch"
    return int(outliers), int(valid.sum())


def _npu_device():
    pytest.importorskip("torch_npu")
    device = torch.device("npu", int(os.environ.get("NPU_DEVICE_ID", "0")))
    torch.npu.set_device(device)
    return device


def _load_operators():
    operator = load_sample("quant_lightning_indexer/quant_lightning_indexer.py")
    metadata = load_sample(
        "quant_lightning_indexer_metadata/quant_lightning_indexer_metadata.py"
    )
    return operator, metadata.quant_lightning_indexer_metadata


@pytest.fixture(scope="module", autouse=True)
def _reference_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 16))
    yield
    torch.set_num_threads(previous)


def _check_kernel(data, *, strided=False):
    device = _npu_device()
    operator, make_metadata = _load_operators()
    gpu = {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in data.items()
    }
    if strided:
        for name in ("k", "descale_k"):
            value = gpu[name]
            storage = torch.empty(
                (2 * value.shape[0] + 1, *value.shape[1:]),
                dtype=torch.uint8,
                device=device,
            )
            view = storage[1::2]
            view.copy_(value.view(torch.uint8))
            gpu[name] = view.view(value.dtype)
    attributes = {
        name: gpu[name]
        for name in (
            "topk",
            "mask_mode",
            "enable_dcp",
            "cp_world",
            "cp_rank",
            "cp_kv_cache_interleave_size",
        )
    }
    gpu["metadata"] = make_metadata(
        gpu["cu_seqlens_q"],
        seqused_q=gpu.get("seqused_q"),
        seqused_k=gpu["seqused_k"],
        causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
        **attributes,
    )
    actual = operator.quant_lightning_indexer(**gpu, return_value=True)
    indices_only = operator.quant_lightning_indexer(**gpu, return_value=False)
    torch.npu.synchronize(device)
    total = data["q"].shape[0]
    assert actual[0].dtype == indices_only[0].dtype == torch.int32
    assert actual[0].shape == indices_only[0].shape == (total, 1, TOPK)
    assert actual[1].dtype == indices_only[1].dtype == torch.bfloat16
    assert actual[1].shape == (total, 1, TOPK) and indices_only[1].shape == (0,)
    indices, values = actual[0].cpu()[:, 0], actual[1].cpu()[:, 0]
    plain_indices = indices_only[0].cpu()[:, 0]
    offsets = data.get("output_idx_offset", torch.zeros((total, 1), dtype=torch.int32))
    outliers = compared = checked_rows = 0
    for begin, end, scores, visible in _reference_blocks(data):
        assert begin == checked_rows and begin < end <= total, (
            "CPU Golden must cover every query row in order",
            checked_rows,
            begin,
            end,
            total,
        )
        assert torch.equal(
            indices[begin:end].sort(-1).values, plain_indices[begin:end].sort(-1).values
        ), "return_value modes disagree"
        bad, count = _check_topk(
            indices[begin:end], values[begin:end], scores, visible, offsets[begin:end]
        )
        outliers += bad
        compared += count
        checked_rows = end
    assert checked_rows == total, (
        "CPU Golden did not check all query rows",
        checked_rows,
        total,
    )
    assert outliers <= FAILURE_RATIO * compared, (
        "returned score failure ratio",
        outliers,
        compared,
    )


@pytest.mark.npu
@pytest.mark.slow
@pytest.mark.parametrize(
    "batch,query_length,key_length,fixed_work",
    [
        pytest.param(1, 8, 131072, False, id="decode_b1_s8_k128k"),
        pytest.param(4, 8, 131072, False, id="decode_b4_s8_k128k"),
        pytest.param(8, 8, 131072, False, id="decode_b8_s8_k128k"),
        pytest.param(16, 8, 131072, False, id="decode_b16_s8_k128k"),
        pytest.param(1, 4096, 131072, False, id="prefill_b1_s4k_k128k"),
        pytest.param(1, 8192, 131072, False, id="prefill_b1_s8k_k128k"),
        pytest.param(1, 16384, 131072, False, id="prefill_b1_s16k_k128k"),
        pytest.param(1, 32768, 131072, False, id="prefill_b1_s32k_k128k"),
        pytest.param(1, 65536, 131072, False, id="prefill_b1_s64k_k128k"),
        pytest.param(8, 8, 131072, True, id="fixed_work_b8_s8_k128k"),
        pytest.param(64, 8, 16384, True, id="fixed_work_b64_s8_k16k"),
        pytest.param(128, 8, 8192, True, id="fixed_work_b128_s8_k8k"),
        pytest.param(256, 8, 4096, True, id="fixed_work_b256_s8_k4k"),
        pytest.param(8, 8, 4096, True, id="short_ld_b8_s8_k4k"),
    ],
)
def test_typical_case(batch, query_length, key_length, fixed_work):
    data = (
        _make_fixed_work_inputs(batch, key_length)
        if fixed_work
        else _make_inputs((query_length,) * batch, (key_length,) * batch)
    )
    assert data["q"].shape[0] == batch * query_length
    _check_kernel(data)


@pytest.mark.npu
@pytest.mark.parametrize("seed", range(202611100201, 202611100221))
def test_generalized_case(seed):
    rng = random.Random(seed)
    batch = rng.randint(1, 6)
    queries = tuple(rng.randint(0, 19) for _ in range(batch))
    keys = tuple(rng.randint(0, 8193) for _ in range(batch))
    world = rng.randint(1, 8)
    rank = rng.randrange(world)
    stride = rng.choice((1, 3, 7, 64, 127, 128, 255))
    cp = rng.random() < 0.75
    used = (
        tuple(rng.randint(0, length) for length in queries)
        if seed % 3 == 0
        else (() if seed % 3 == 1 else None)
    )
    causal = tuple(
        max(q, rng.randint(0, max(q, k * world + stride)))
        for q, k in zip(queries, keys)
    )
    data = _make_inputs(
        queries,
        keys,
        seed=seed,
        page=rng.choice((64, 128)),
        mask=0 if seed % 5 == 0 else 3,
        cp=cp,
        world=world,
        rank=rank,
        stride=stride,
        causal=causal,
        used=used,
        signed=seed % 2 == 0,
        offset=not cp and seed % 2 == 1,
        pattern=rng.choice(
            ("random", "random", "ones", "zero_q", "zero_weights", "negative_relu")
        ),
    )
    _check_kernel(data)


@pytest.mark.npu
@pytest.mark.parametrize(
    "queries,keys,options",
    [
        pytest.param((0, 7, 0), (0, 513, 0), {}, id="mixed_empty_batches"),
        pytest.param((7,), (0,), {}, id="empty_key"),
        pytest.param((0,), (1,), {}, id="empty_query"),
        pytest.param(
            (9, 25),
            (8193, 4097),
            dict(used=(8, 1), world=3, rank=1, stride=7),
            id="ragged_tnd_padding",
        ),
        pytest.param((33,), (513,), dict(used=(0,), mask=0), id="all_q_padding_mask0"),
        pytest.param(
            (5, 7, 9),
            (2047, 2048, 2049),
            dict(page=64, world=8, rank=7, stride=127),
            id="topk_page_query_tails",
        ),
        pytest.param((1, 3), (65535, 65537), {}, id="uint16_trunk_boundary"),
        pytest.param(
            (1,),
            (1048576,),
            dict(world=3, rank=2, stride=127, causal=(3145711,)),
            id="one_million_keys",
        ),
        pytest.param(
            (774,),
            (32768,),
            dict(world=2, rank=1, stride=768, causal=(774,), pattern="ones"),
            id="empty_to_cv_ub_transition",
        ),
    ],
)
def test_boundary_case(queries, keys, options):
    _check_kernel(_make_inputs(queries, keys, **options))


@pytest.mark.npu
@pytest.mark.parametrize(
    "queries,keys,options",
    [
        pytest.param((8,) * 8, (4096,) * 8, {}, id="many_short_ld_shards"),
        pytest.param((1,), (513,), {}, id="all_candidates_fit_topk"),
        pytest.param((8,), (32768,), {}, id="ld_pool_carry"),
        pytest.param(
            (137, 89, 51),
            (413, 3079, 527),
            dict(used=(135, 89, 49), world=3, rank=1, stride=7),
            id="mixed_head_tail_and_padding",
        ),
        pytest.param(
            (8,) * 8,
            (1024,) * 8,
            dict(world=4, rank=3, stride=512, causal=(8,) * 8),
            id="cp_no_visible_candidates",
        ),
        pytest.param(
            (7, 9, 13),
            (2047, 2048, 4097),
            dict(page=64, world=3, rank=2, stride=7),
            id="odd_candidate_lengths",
        ),
    ],
)
def test_ld_short_candidate_shards(queries, keys, options):
    _check_kernel(_make_inputs(queries, keys, **options))


@pytest.mark.npu
@pytest.mark.parametrize("padding", [False, True])
def test_pa_storage_stride_and_offset(padding):
    data = _make_inputs(
        (17, 15),
        (513, 4097),
        world=3,
        rank=1,
        stride=7,
        causal=(1539, 12291),
        used=(9, 4) if padding else None,
    )
    _check_kernel(data, strided=True)


@pytest.mark.npu
def test_native_dynamic_query_lengths(tmp_path):
    import cannbotdsl

    _npu_device()
    operator, _ = _load_operators()
    # Keep physical T above the metadata ABI limit of 36 Cube workers.
    data = _make_inputs(
        (25, 15), (69, 135), world=3, rank=1, stride=7, causal=(207, 405)
    )
    _check_kernel(data)
    key = (TOPK, 3, 128, 13, HEADS, 8, False, True)
    original = operator._COMPILED_KERNEL[key]
    binary = tmp_path / "qli_dcp.so"
    original.save(str(binary))
    loaded = cannbotdsl.load(str(binary))
    operator._COMPILED_KERNEL[key] = loaded
    try:
        for used in (None, (), (5, 0)):
            _check_kernel(
                dict(
                    data,
                    seqused_q=None
                    if used is None
                    else torch.tensor(used, dtype=torch.int32),
                )
            )
        other_batch = _make_inputs(
            (25, 9, 7),
            (69, 135, 513),
            world=3,
            rank=1,
            stride=7,
            causal=(207, 405, 1539),
            used=(5, 1, 0),
        )
        _check_kernel(other_batch)
        assert operator._COMPILED_KERNEL[key] is loaded
    finally:
        operator._COMPILED_KERNEL[key] = original
        loaded.close()


@pytest.mark.npu
@pytest.mark.ascendc_toolchain
def test_codegen_cache(tmp_path):
    import cannbotdsl

    _npu_device()
    operator, _ = _load_operators()
    config = (TOPK, 3, 128, 13, HEADS, 8, False, True)
    compiled = operator._get_compiled_fused_runner(*config)
    assert compiled is operator._get_compiled_fused_runner(*config)
    binary = tmp_path / "qli_dcp.so"
    compiled.save(str(binary))
    loaded = cannbotdsl.load(str(binary))
    loaded.close()


@pytest.mark.npu
@pytest.mark.parametrize(
    "kind",
    ["topk", "cp_rank", "seqused_q", "cu_seqlens_k", "cmp_residual_k", "cmp_ratio"],
)
def test_invalid_contract(kind):
    device = _npu_device()
    operator, make_metadata = _load_operators()
    data = _make_inputs((2,), (17,))
    gpu = {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in data.items()
    }
    attrs = {
        name: gpu[name]
        for name in (
            "topk",
            "mask_mode",
            "enable_dcp",
            "cp_world",
            "cp_rank",
            "cp_kv_cache_interleave_size",
        )
    }
    gpu["metadata"] = make_metadata(
        gpu["cu_seqlens_q"],
        seqused_k=gpu["seqused_k"],
        causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
        **attrs,
    )
    if kind == "topk":
        gpu["topk"] = 0
    elif kind == "cp_rank":
        gpu["cp_rank"] = 1
    elif kind == "seqused_q":
        gpu["seqused_q"] = torch.tensor([1, 1], dtype=torch.int32, device=device)
    elif kind == "cmp_ratio":
        gpu[kind] = 2
    else:
        gpu[kind] = torch.tensor([0], dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        operator.quant_lightning_indexer(**gpu)
    if kind in ("cu_seqlens_k", "cmp_residual_k", "cmp_ratio"):
        with pytest.raises(ValueError):
            make_metadata(
                gpu["cu_seqlens_q"],
                seqused_k=gpu["seqused_k"],
                causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
                **attrs,
                **{kind: gpu[kind]},
            )


@pytest.mark.npu
@pytest.mark.parametrize("empty", [False, True], ids=["none", "empty"])
def test_asc_optional_input_compatibility(empty):
    device = _npu_device()
    operator, make_metadata = _load_operators()
    data = _make_inputs((8,) * 8, (4096,) * 8)
    gpu = {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in data.items()
    }
    optional = torch.empty((0,), dtype=torch.int32, device=device) if empty else None
    attrs = {
        name: gpu[name]
        for name in (
            "topk",
            "mask_mode",
            "enable_dcp",
            "cp_world",
            "cp_rank",
            "cp_kv_cache_interleave_size",
        )
    }
    normal_metadata = make_metadata(
        gpu["cu_seqlens_q"],
        seqused_k=gpu["seqused_k"],
        causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
        **attrs,
    )
    # The first five metadata inputs and thirteen main inputs follow ASC order.
    compatible_metadata = make_metadata(
        gpu["cu_seqlens_q"],
        optional,
        None,
        gpu["seqused_k"],
        optional,
        causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
        cmp_ratio=1,
        **attrs,
    )
    normal = operator.quant_lightning_indexer(
        **gpu, metadata=normal_metadata, return_value=True
    )
    compatible = operator.quant_lightning_indexer(
        gpu["q"],
        gpu["k"],
        gpu["w"],
        gpu["descale_q"],
        gpu["descale_k"],
        gpu["cu_seqlens_q"],
        optional,
        None,
        gpu["seqused_k"],
        optional,
        gpu["block_table"],
        None,
        compatible_metadata,
        causal_seqlens_kv_global=gpu["causal_seqlens_kv_global"],
        cmp_ratio=1,
        return_value=True,
        **attrs,
    )
    torch.npu.synchronize(device)
    assert torch.equal(normal_metadata.cpu(), compatible_metadata.cpu())
    assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(normal, compatible))
    _check_kernel(data)


# CPU reference checks keep the single-file golden independent of DSL/NPU code.
def test_decode_e4m3fn():
    raw = torch.arange(256, dtype=torch.int32)
    exponent, fraction = (raw & 127) >> 3, raw & 7
    magnitude = torch.where(
        exponent == 0,
        fraction.float() / 8 * 2.0**-6,
        (1 + fraction.float() / 8) * torch.exp2(exponent.float() - 7),
    )
    expected = magnitude * torch.where(raw < 128, 1.0, -1.0)
    finite = (raw & 127) != 127
    actual = raw.to(torch.uint8).view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(actual[finite], expected[finite], rtol=0, atol=0)
    assert actual[~finite].isnan().all()


def test_decode_e8m0_groups():
    values = torch.ones((1, DIM)).to(torch.float8_e4m3fn)
    raw = torch.tensor([120, 125, 127, 135], dtype=torch.uint8)
    actual = _decode_mxfp8(values, raw.view(1, 2, 2).view(torch.float8_e8m0fnu))
    expected = torch.exp2(raw.float() - 127).repeat_interleave(32)[None]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp32_fma():
    generator = torch.Generator().manual_seed(2026111001)
    lhs, rhs, acc = (torch.randn((65, 33), generator=generator) for _ in range(3))
    expected = (acc.double() + lhs.double() * rhs.double()).float()
    assert torch.equal(_fp32_fma(lhs, rhs, acc), expected)
    broadcast = rhs[:, :1]
    expected = (acc.double() + lhs.double() * broadcast.double()).float()
    assert torch.equal(_fp32_fma(lhs, broadcast, acc), expected)
    hard = torch.full((65,), 1 + 2.0**-23)
    expected = torch.full((65,), 2.0**-46)
    assert torch.equal(
        _fp32_fma(hard, hard, torch.full_like(hard, -(1 + 2.0**-22))), expected
    )


def test_bf16_cast_round():
    actual = _cast_round_bf16(
        torch.tensor([1.00390625, -1.00390625, 1.01171875, -1.01171875])
    )
    expected = torch.tensor([1.0078125, -1.0078125, 1.015625, -1.015625]).bfloat16()
    assert torch.equal(actual, expected)


def test_cp_mask_reference():
    data = _make_inputs((4,), (9,), world=2, rank=1, stride=4, causal=(13,), used=(3,))
    assert _visible_counts(data, 0).tolist() == [4, 4, 5, 0]


@pytest.mark.parametrize(
    "kind",
    ["missing", "duplicate", "invisible", "wrong_value", "nonfinite", "far_boundary"],
)
def test_topk_reference_rejects_invalid_output(kind):
    length = 2068 if kind == "far_boundary" else 4
    scores = torch.ones((1, length))
    if kind == "far_boundary":
        scores[:, :TOPK] = 1000
        scores[:, TOPK:] = 0
        indices = torch.arange(20, length, dtype=torch.int32)[None]
    else:
        indices = torch.full((1, TOPK), -1, dtype=torch.int32)
        indices[:, :length] = torch.arange(length, dtype=torch.int32)
    values = torch.full((1, TOPK), -float("inf"), dtype=torch.bfloat16)
    count = min(TOPK, length)
    values[:, :count] = scores.gather(1, indices[:, :count].long()).bfloat16()
    if kind == "missing":
        indices[0, 0] = -1
    elif kind == "duplicate":
        indices[0, 1] = indices[0, 0]
    elif kind == "invisible":
        indices[0, 0] = length
    elif kind == "wrong_value":
        values[0, 0] = 100
    elif kind == "nonfinite":
        values[0, 0] = float("nan")
    with pytest.raises(AssertionError):
        bad, compared = _check_topk(
            indices,
            values,
            scores,
            torch.tensor([length]),
            torch.zeros((1, 1), dtype=torch.int32),
        )
        assert bad <= FAILURE_RATIO * compared, "returned score failure ratio"
