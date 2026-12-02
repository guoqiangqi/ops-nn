# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for the LRUCacheV2 TTK golden contract.

Reference: the original TBE kernel, canndev
ops/built-in/tbe/impl/dynamic/lru_cache_v2.py. The oracle below transcribes
its control flow — per-core classification against the INITIAL tag state
with cache_cnt counting hit occurrences, then a per-core exchange pass that
takes the k-th victim from the end of a stable descending sort of the
recency stamps, bounded by (way_num - cache_cnt) — plus the one thing the
kernel never implemented, the not_in_cache outputs, which the design
defines as the OVERFLOW (the misses a set could not take). Recency stamps
and the call counter persist across calls in the workspace.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location(
    "golden_contract_" + _PATH.parents[2].name, _PATH
)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)
# The reference math is torch-only (GOLDEN.05); without torch nothing here can run.
torch = pytest.importorskip(
    "torch", reason="lru_cache_v2 golden computes with torch operators"
)

WAY = 64


def _tbe_oracle(
    index_list, data, cache, tag, pre_route_count, time_stamp=None, core_num=8
):
    """Literal transcription of canndev lru_cache_v2.py (phase 1 + phase 2).

    Deliberate deviations, both documented in the module docstring:
      * the kernel never writes not_in_cache_index_list / _number; the design
        defines them as the overflow (misses at or beyond the per-set bound),
        which is what this oracle returns (as a list in index_list order —
        the kernel's slot order is a cross-set atomic);
      * the kernel's iterate_timestamp_refresh runs once per core; one
        counter increment per call is modelled (any monotone step is
        equivalent for ordering).
    Returns the six outputs followed by the updated workspace
    (stamps..., counter) so calls can be chained.
    """
    idx = [int(v) for v in np.asarray(index_list).reshape(-1)]
    data = np.asarray(data).copy()
    emb = data.shape[-1]
    cache_rows = np.asarray(cache).reshape(-1, emb).copy()
    tags = [int(v) for v in np.asarray(tag).reshape(-1)]
    way = 64
    set_num = len(tags) // way
    shift = int(pre_route_count).bit_length() - 1

    if time_stamp is None:
        wsp = [0] * (set_num * way + 1)
    else:
        wsp = [int(v) for v in np.asarray(time_stamp)]
    wsp[-1] += 1  # iterate_timestamp_refresh
    iterate_ts = wsp[-1]
    stamps = wsp  # shared storage: stamp updates propagate to the returned state
    miss_wsp = [[] for _ in range(set_num)]
    cache_cnt = [0] * set_num
    offsets = [-1] * len(idx)

    for core in range(core_num):
        for i, x in enumerate(idx):
            if not 0 <= x < len(data):  # out of range: miss, no exchange, no overflow
                continue
            s = (x >> shift) % set_num
            if s % core_num != core:
                continue
            row = tags[s * way : (s + 1) * way]
            hit = row.index(x) if x in row else -1  # vcmpvs/vreduce: first match
            if hit >= 0:
                cache_cnt[s] += 1
                stamps[s * way + hit] = iterate_ts
                offsets[i] = (s * way + hit) * emb
            else:
                miss_wsp[s].append(x)

    for core in range(core_num):
        for s in range(set_num):
            if s % core_num != core:
                continue
            st = stamps[s * way : (s + 1) * way]
            # vsort32 descending, stable (equal stamps keep ascending way
            # order), victim for miss k taken from the END of the list:
            # ascending stamp, ties -> highest way.
            order = sorted(range(way), key=lambda w: (st[w], -w))
            for k, x in enumerate(miss_wsp[s]):
                if k < way - cache_cnt[s]:
                    vw = order[k]
                    vt = tags[s * way + vw]
                    if 0 <= vt < len(data):  # empty victim slot: never written back
                        data[vt] = cache_rows[s * way + vw]
                    cache_rows[s * way + vw] = data[x]
                    tags[s * way + vw] = x
                    stamps[s * way + vw] = iterate_ts
    # report the overflow in index_list order (the kernel's slot order is a
    # cross-set atomic and undefined); the exchange pass above does not
    # change which positions were misses, so offsets still identify them.
    overflow_ordered = []
    seen = [0] * set_num
    for i, x in enumerate(idx):
        if offsets[i] == -1 and 0 <= x < len(data):
            s = (x >> shift) % set_num
            if seen[s] >= way - cache_cnt[s]:
                overflow_ordered.append(x)
            seen[s] += 1
    ov = np.zeros(len(idx), dtype=np.int64)
    ov[: len(overflow_ordered)] = overflow_ordered
    state_out = np.array(wsp, dtype=np.int64)
    if time_stamp is not None:
        np.asarray(time_stamp)[...] = state_out  # updated in place, like the golden
    return [
        data,
        cache_rows.reshape(np.asarray(cache).shape),
        np.array(tags),
        np.array(offsets),
        ov,
        np.array([len(overflow_ordered)]),
    ] + [state_out]


def _assert_six(got, ref):
    names = [
        "data",
        "cache",
        "tag",
        "index_offset_list",
        "not_in_cache_index_list",
        "not_in_cache_number",
    ]
    for k in range(6):
        a, b = np.asarray(got[k]), np.asarray(ref[k])
        if k == 4:
            cnt = int(np.asarray(got[5]).reshape(-1)[0])
            assert cnt == int(ref[5][0]), (
                f"{names[5]} mismatch: {cnt} vs {int(ref[5][0])}"
            )
            a, b = np.sort(a[:cnt]), np.sort(b[:cnt])
        np.testing.assert_array_equal(a, b, err_msg=f"{names[k]} mismatch")


def _case(seed, dup_rate=0.5, heavy=False):
    rng = np.random.default_rng(seed)
    set_num = int(2 ** rng.integers(0, 3))
    tag_num = set_num * WAY
    emb = int(rng.integers(1, 5))
    pre = int(2 ** rng.integers(0, 3))
    shift = pre.bit_length() - 1
    rows = int(rng.integers(tag_num // 2, tag_num * 2 + 1))
    vals = np.arange(rows)
    homes = (vals >> shift) % set_num
    tag = np.zeros(tag_num, dtype=np.int32)
    for s in range(set_num):
        v = vals[homes == s]
        if v.size == 0:
            v = vals
        tag[s * WAY : (s + 1) * WAY] = v[rng.integers(0, v.size, WAY)]
    # heavy: far more accesses per set than way_num, so the per-set exchange
    # bound (way_num - hit occurrences) binds and overflow is reported
    n = (
        int(rng.integers(1, 400))
        if not heavy
        else int(rng.integers(80 * set_num, 200 * set_num))
    )
    idx = rng.integers(0, rows, size=n).astype(np.int32)
    if n > 1 and rng.random() < dup_rate:
        for _ in range(n // 4):
            idx[rng.integers(0, n)] = idx[rng.integers(0, n)]
    data = rng.standard_normal((rows, emb)).astype(np.float32)
    cache = rng.standard_normal((tag_num, emb)).astype(np.float32)
    return idx, data, cache, tag, pre


@pytest.mark.parametrize("seed", range(120))
def test_golden_matches_tbe_oracle_random(seed):
    idx, data, cache, tag, pre = _case(seed)
    _assert_six(
        _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], np.int32), pre),
        _tbe_oracle(idx, data, cache, tag, pre),
    )


@pytest.mark.parametrize("seed", range(1000, 1020))
def test_golden_matches_tbe_oracle_heavy_per_set(seed):
    idx, data, cache, tag, pre = _case(seed, heavy=True)
    _assert_six(
        _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], np.int32), pre),
        _tbe_oracle(idx, data, cache, tag, pre),
    )


def _single_set(tag_values, idx, rows=400):
    tag = np.array(tag_values, dtype=np.int32)
    data = np.arange(rows, dtype=np.float32).reshape(rows, 1)
    cache = (np.arange(WAY, dtype=np.float32) + 1000).reshape(WAY, 1)
    return np.array(idx, dtype=np.int32), data, cache, tag


def _run(idx, data, cache, tag, pre=1, **kw):
    return _G.lru_cache_v2_golden(
        idx, data, cache, tag, np.array([0], np.int32), pre, **kw
    )


def test_repeated_miss_is_classified_against_initial_state():
    # Two-phase: a repeated miss is still a miss (phase 1 never updates tags).
    idx, data, cache, tag = _single_set(list(range(WAY)), [100, 100])
    out = _run(idx, data, cache, tag)
    assert out[3].tolist() == [-1, -1]
    assert int(out[5][0]) == 0  # both exchanged -> nothing overflowed
    assert out[2][63] == 100 and out[2][62] == 100
    np.testing.assert_array_equal(out[1].reshape(WAY, 1)[[63, 62], 0], [100.0, 100.0])


def test_repeated_hit_counts_once_per_occurrence_for_the_bound():
    # cache_cnt is hit OCCURRENCES: 3 hits on way 5 leave bound 64-3 = 61.
    idx, data, cache, tag = _single_set(list(range(WAY)), [5, 5, 5, 100, 101])
    out = _run(idx, data, cache, tag)
    assert out[3].tolist() == [5, 5, 5, -1, -1]
    assert int(out[5][0]) == 0
    assert out[2][63] == 100 and out[2][62] == 101 and out[2][5] == 5


def test_hit_occurrences_over_way_num_overflow_every_miss():
    # 70 hits on one way: bound 64-70 < 0 -> every miss of the set overflows
    # and is REPORTED (not silently dropped); the cache is not updated.
    idx, data, cache, tag = _single_set(list(range(WAY)), [7] * 70 + [100, 101])
    out = _run(idx, data, cache, tag)
    assert int(out[5][0]) == 2
    assert sorted(out[4][:2].tolist()) == [100, 101]
    assert out[3][-2:].tolist() == [-1, -1]
    np.testing.assert_array_equal(out[2], tag)
    np.testing.assert_array_equal(out[1].reshape(-1), cache.reshape(-1))


def test_bound_is_way_num_minus_hit_occurrences():
    # 63 distinct hits: bound 1 -> the first miss is exchanged (into the
    # single untouched way 63), the second overflows.
    idx, data, cache, tag = _single_set(list(range(WAY)), list(range(63)) + [100, 101])
    out = _run(idx, data, cache, tag)
    assert int(out[5][0]) == 1
    assert out[4][0] == 101
    assert out[2][63] == 100
    np.testing.assert_array_equal(out[1].reshape(WAY, 1)[63, 0], [100.0])


def test_repeated_hits_consume_bound_the_reference_reserves():
    # 30 ways x 2 hits = 60 occurrences -> bound 4: only 4 of 10 misses are
    # exchanged although 34 ways are untouched. This is the reference's
    # cache_cnt semantics (occurrences, not distinct ways).
    hits = [w for w in range(30) for _ in range(2)]
    misses = list(range(100, 110))
    idx, data, cache, tag = _single_set(list(range(WAY)), hits + misses)
    out = _run(idx, data, cache, tag)
    assert int(out[5][0]) == 6
    assert sorted(out[4][:6].tolist()) == misses[4:]
    assert out[2][63] == misses[0] and out[2][60] == misses[3]
    assert misses[4] not in out[2].tolist()  # the 5th miss overflowed


def test_victim_ties_resolve_to_highest_way():
    idx, data, cache, tag = _single_set(
        list(range(WAY)), [3, 3, 7, 100, 101, 102, 103, 104]
    )
    out = _run(idx, data, cache, tag)
    assert out[3][:3].tolist() == [3, 3, 7]
    victims = [63, 62, 61, 60, 59]
    assert out[2][victims].tolist() == [100, 101, 102, 103, 104]
    np.testing.assert_array_equal(
        out[1].reshape(WAY, 1)[victims, 0], [100.0, 101.0, 102.0, 103.0, 104.0]
    )
    assert out[2][3] == 3 and out[2][7] == 7


def test_misses_beyond_the_bound_are_reported_as_overflow():
    misses = list(range(100, 170))
    idx, data, cache, tag = _single_set(list(range(WAY)), misses)
    out = _run(idx, data, cache, tag)
    assert int(out[5][0]) == 6
    assert np.all(out[3] == -1)
    np.testing.assert_array_equal(
        out[2][::-1], misses[:WAY]
    )  # victims 63..0 take misses[0..63]
    np.testing.assert_array_equal(out[4][:6], misses[WAY:])
    assert np.all(out[4][6:] == 0)


def test_offset_is_element_offset_into_flattened_cache():
    tag = np.array(list(range(WAY)), dtype=np.int32)
    data = np.zeros((200, 4), dtype=np.float32)
    cache = np.zeros((WAY, 4), dtype=np.float32)
    out = _run(np.array([9], np.int32), data, cache, tag)
    assert out[3][0] == 9 * 4


def test_recency_persists_across_calls():
    # Call 1: hit way 3, load 100 into way 63 (stamps 1). Calls 2 and 3 miss:
    # the least recently used across CALLS goes first — ways 3 and 63 (touched
    # in call 1) survive while untouched ways (stamp 0) remain, and ties
    # among untouched ways go to the highest way.
    idx, data, cache, tag = _single_set(list(range(WAY)), [3, 100])
    state = np.zeros(WAY + 1, dtype=np.int64)
    out1 = _run(idx, data, cache, tag, time_stamp=state)
    assert (
        out1[2][63] == 100 and int(state[WAY]) == 1 and state[3] == 1 and state[63] == 1
    )
    out2 = _run(
        np.array([200], np.int32),
        out1[0],
        out1[1],
        out1[2].astype(np.int32),
        time_stamp=state,
    )
    assert (
        out2[2][62] == 200
        and out2[2][63] == 100
        and out2[2][3] == 3
        and int(state[WAY]) == 2
    )
    out3 = _run(
        np.array([300], np.int32),
        out2[0],
        out2[1],
        out2[2].astype(np.int32),
        time_stamp=state,
    )
    assert (
        out3[2][61] == 300
        and out3[2][62] == 200
        and out3[2][63] == 100
        and out3[2][3] == 3
    )
    # A fresh workspace (no time_stamp) has no memory: with all stamps 0 the
    # same call evicts way 63 instead, discarding what call 1 had loaded.
    out_fresh = _run(
        np.array([200], np.int32), out1[0], out1[1], out1[2].astype(np.int32)
    )
    assert out_fresh[2][63] == 200 and out_fresh[2][62] == 62


def test_flush_advances_the_counter_but_not_the_stamps():
    idx, data, cache, tag = _single_set(list(range(WAY)), [3, 100])
    state = np.zeros(WAY + 1, dtype=np.int64)
    out1 = _run(idx, data, cache, tag, time_stamp=state)
    _G.lru_cache_v2_golden(
        np.array([3], np.int32),
        out1[0],
        out1[1],
        out1[2].astype(np.int32),
        np.array([1], np.int32),
        1,
        time_stamp=state,
    )
    assert int(state[WAY]) == 2 and state[3] == 1 and state[63] == 1


def test_cross_call_chain_matches_the_oracle():
    rng = np.random.default_rng(11)
    set_num, rows, pre = 2, 300, 1
    shift = 0
    vals = np.arange(rows)
    homes = (vals >> shift) % set_num
    tag = np.zeros(set_num * WAY, dtype=np.int32)
    for s in range(set_num):
        v = vals[homes == s]
        tag[s * WAY : (s + 1) * WAY] = v[rng.integers(0, v.size, WAY)]
    data = rng.standard_normal((rows, 2)).astype(np.float32)
    cache = rng.standard_normal((set_num * WAY, 2)).astype(np.float32)
    state_g = np.zeros(set_num * WAY + 1, dtype=np.int64)
    state_o = np.zeros(set_num * WAY + 1, dtype=np.int64)
    for call in range(4):
        idx = rng.integers(0, rows, size=40).astype(np.int32)
        g = _G.lru_cache_v2_golden(
            idx,
            data,
            cache.reshape(-1),
            tag,
            np.array([0], np.int32),
            pre,
            time_stamp=state_g,
        )
        o = _tbe_oracle(idx, data, cache.reshape(-1), tag, pre, time_stamp=state_o)
        _assert_six(g, o)
        np.testing.assert_array_equal(state_g, o[6])
        data, cache, tag = g[0], g[1], g[2].astype(np.int32)


def _two_set_fixture(with_stale):
    # set_num=2, pre=1: set0 holds even rows, set1 odd rows. Row 30 freed from
    # set0 (way 15 -> 200). With stale=1, set1's LAST way (the first victim,
    # ties -> highest way) carries a stale tag 30.
    tag = np.zeros(2 * WAY, dtype=np.int32)
    tag[:WAY] = np.arange(WAY) * 2
    tag[WAY:] = np.arange(WAY) * 2 + 1
    tag[15] = 200
    if with_stale:
        tag[2 * WAY - 1] = 30  # stale: 30 belongs to set0 but sits in set1 way 63
    else:
        tag[2 * WAY - 1] = 253  # keep set1 way 63 an odd (own-set) row
    data = np.zeros((256, 1), dtype=np.float32)
    data[:, 0] = np.arange(256)
    cache = np.zeros((2 * WAY, 1), dtype=np.float32)
    cache[:, 0] = np.arange(2 * WAY) + 1000
    idx = np.array(
        [129, 30], dtype=np.int32
    )  # 129: set1, not tagged; 30: set0, not tagged
    assert 129 not in tag[WAY:].tolist() and 30 not in tag[:WAY].tolist()
    return idx, data, cache, tag


def test_load_reads_in_place_updated_data():
    # With a misplaced tag the two sets touch the same data row: set1 (i=0)
    # evicts its last way (stale 30) -> data[30] is written back; set0 (i=1)
    # then evicts its last way and loads data[30]. Sets 0 and 1 sit on lanes
    # 0 and 1 (round-robin), which run concurrently on the device, so this
    # case is NON-DETERMINISTIC there — see README. The golden's convention
    # (lane order) is pinned here only for the single-lane model.
    idx, data, cache, tag = _two_set_fixture(with_stale=True)
    out = _run(idx, data, cache, tag)
    assert out[3].tolist() == [-1, -1]
    # thread_num=1 serialises both sets on one lane (set0 then set1): the
    # set0 load happens BEFORE the set1 write-back and sees the pristine row.
    out_serial = _run(idx, data, cache, tag, thread_num=1)
    cr = out_serial[1].reshape(2 * WAY, 1)
    assert cr[WAY - 1, 0] == 30.0
    assert cr[2 * WAY - 1, 0] == 129.0
    assert out_serial[0][30, 0] == 1000.0 + 2 * WAY - 1


def test_in_place_load_is_unobservable_with_well_formed_cache():
    # Without the misplaced tag, no set writes a row another set loads.
    idx, data, cache, tag = _two_set_fixture(with_stale=False)
    out = _run(idx, data, cache, tag)
    cr = out[1].reshape(2 * WAY, 1)
    assert cr[WAY - 1, 0] == 30.0
    assert cr[2 * WAY - 1, 0] == 129.0


def test_is_last_call_two_is_an_incremental_call():
    # The reference flushes only on exactly 1 (is_last_call == 1); 2 — and any
    # other value — takes the incremental path, which the oracle models.
    for seed in (3, 4):
        idx, data, cache, tag, pre = _case(seed)
        inc = _run(idx, data, cache, tag, pre)
        two = _G.lru_cache_v2_golden(
            idx, data, cache, tag, np.array([2], np.int32), pre
        )
        _assert_six(two, inc)
        _assert_six(two, _tbe_oracle(idx, data, cache, tag, pre))


def test_torch_third_party_treats_is_last_call_two_as_incremental():
    idx, data, cache, tag, pre = _case(3)
    tp = _G._LruCacheV2Compose(pre_route_count=pre)(
        torch.from_numpy(idx),
        torch.from_numpy(data),
        torch.from_numpy(cache),
        torch.from_numpy(tag),
        torch.from_numpy(np.array([2], np.int32)),
    )
    g = _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([2], np.int32), pre)
    for j in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(np.asarray(g[j]), tp[j].numpy())


def test_flush_writes_every_slot_back_last_slot_wins_and_zeroes_aux_outputs():
    tag = (np.arange(WAY, dtype=np.int32) * 7) % 32  # 64 slots over 32 rows: duplicates
    data = np.arange(64, dtype=np.float32).reshape(32, 2)
    cache = np.arange(WAY * 2, dtype=np.float32).reshape(WAY, 2)
    out = _G.lru_cache_v2_golden(
        np.array([3, 7], np.int32), data, cache, tag, np.array([1], np.int32), 1
    )
    expected = data.copy()
    for slot in range(WAY):
        expected[int(out[2][slot])] = out[1][slot]
    np.testing.assert_array_equal(out[0], expected)
    assert out[3].tolist() == [0, 0] and out[4].tolist() == [0, 0] and out[5][0] == 0


def test_pre_compare_normalises_overflow_list_order():
    # 70 hits on one way: bound 64-70 < 0 -> all 3 misses overflow (cnt = 3).
    idx, data, cache, tag = _single_set(list(range(WAY)), [7] * 70 + [100, 101, 102])
    out = _run(idx, data, cache, tag)
    cnt = int(out[5][0])
    assert cnt == 3
    shuffled = out[4].copy()
    shuffled[:cnt] = shuffled[:cnt][::-1]  # kernel-like non-deterministic order
    shuffled[cnt:] = 7  # kernel-unwritten garbage tail
    # TTK passes ALL device outputs first, then ALL goldens (blocked layout)
    # and consumes the RETURN value (device outputs are read-only views).
    npu = [out[0], out[1], out[2], out[3], shuffled, out[5]]
    gol = [
        out[0].copy(),
        out[1].copy(),
        out[2].copy(),
        out[3].copy(),
        out[4].copy(),
        out[5],
    ]
    outputs = npu + gol
    transformed = _G.lru_cache_v2_pre_compare(*outputs)
    assert transformed is not None and len(transformed) == 12
    np.testing.assert_array_equal(transformed[4], transformed[10])
    np.testing.assert_array_equal(transformed[4][:cnt], [100, 101, 102])
    assert np.all(transformed[4][cnt:] == 0)
    # the inputs are left untouched
    np.testing.assert_array_equal(outputs[4], shuffled)
    np.testing.assert_array_equal(outputs[10], out[4])
    # a suppressed slot short-circuits
    assert _G.lru_cache_v2_pre_compare(*outputs[:11]) is None


def test_registration_and_tolerance():
    assert "lru_cache_v2" in _G.__spec__ and "LRUCacheV2" in _G.__spec__
    assert (
        "lru_cache_v2" in _G.__golden__["kernel"]
        and "LRUCacheV2" in _G.__golden__["kernel"]
    )
    spec = _G.LruCacheV2TestSpec
    assert spec.golden is _G.lru_cache_v2_golden
    assert spec.pre_compare is _G.lru_cache_v2_pre_compare
    assert spec.third_party == {"torch": _G._LruCacheV2Compose}
    for dt in ("float16", "float32"):
        # standard three-way comparison: `level` and `third_party` are only
        # consumed under cross_check, so mix_tolerance would silently skip
        # the third_party.
        assert spec.tolerance[dt] == {"standard": "cross_check", "level": "L0"}
    assert spec.tolerance["int32"]["standard"] == "binary_equal"
    assert spec.tolerance["int64"]["standard"] == "binary_equal"


@pytest.mark.parametrize(
    "idx_dt,data_dt",
    [
        (np.int32, np.float16),
        (np.int32, np.float32),
        (np.int64, np.float16),
        (np.int64, np.float32),
    ],
)
def test_registered_dtype_combos_pass_dtype_contract(idx_dt, data_dt):
    idx = np.array([3, 70], dtype=idx_dt)
    data = np.arange(128, dtype=data_dt).reshape(128, 1)
    cache = np.arange(WAY, dtype=data_dt).reshape(WAY, 1)
    tag = np.arange(WAY, dtype=idx_dt)
    out = _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], dtype=idx_dt), 1)
    assert out[0].dtype == data_dt and out[3].dtype == idx_dt and out[2].dtype == idx_dt


def _proto_args():
    return [
        np.array([3, 70], np.int32),
        np.arange(128, dtype=np.float32).reshape(128, 1),
        np.arange(64, dtype=np.float32).reshape(64, 1),
        np.arange(64, dtype=np.int32),
        np.array([0], np.int32),
    ]


@pytest.mark.parametrize(
    "slot,bad",
    [
        (0, np.int16),  # index_list
        (3, np.uint8),  # tag
        (3, np.float32),  # tag
        (4, np.int8),  # is_last_call
        (1, np.int32),  # data must be floating
    ],
)
def test_out_of_prototype_dtypes_are_rejected(slot, bad):
    args = _proto_args()
    args[slot] = args[slot].astype(bad)
    with pytest.raises(ValueError):
        _G.lru_cache_v2_golden(*args, pre_route_count=1)
    args_t = [torch.from_numpy(a) for a in args]
    with pytest.raises(ValueError):
        _G._LruCacheV2Compose(pre_route_count=1)(*args_t)


@pytest.mark.parametrize("slot", [1, 2])
@pytest.mark.parametrize("dt", [np.float16, np.float32, np.float64])
def test_any_float_width_is_computed_as_received(slot, dt):
    # float16/float32 by the prototype; float64 when cross_check promotes the
    # golden. The operator only moves data, so every width is exact and the
    # outputs keep the received dtype (precision is supplied by TTK).
    args = _proto_args()
    args[slot] = args[slot].astype(dt)
    out = _G.lru_cache_v2_golden(*args, pre_route_count=1)
    # each output mirrors its own input's dtype
    assert out[0].dtype == args[1].dtype and out[1].dtype == args[2].dtype
    tp = _G._LruCacheV2Compose(pre_route_count=1)(*[torch.from_numpy(a) for a in args])
    assert tp[0].dtype == torch.from_numpy(args[1]).dtype


def test_empty_slot_tags_never_hit_and_are_exchanged():
    # README: a tag outside [0, N) is an EMPTY slot — it never matches an
    # index and is never written back. A naive tag->way table indexed by the
    # tag value would alias tag=-1 to the LAST row (false hit, offset 0) and
    # raise on tag >= N.
    rows, emb = 200, 4
    data = np.arange(rows * emb, dtype=np.float32).reshape(rows, emb)
    cache = (1000 + np.arange(64 * emb, dtype=np.float32)).reshape(64, emb)
    for empty in (-1, rows + 5, -(1 << 30)):
        tag = np.full(64, empty, np.int32)
        idx = np.array([rows - 1, 0, 7], np.int32)
        out = _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], np.int32), 1)
        assert out[3].tolist() == [-1, -1, -1]  # all miss, nothing aliases
        assert out[2][63] == rows - 1 and out[2][62] == 0 and out[2][61] == 7
        # the empty victim slots are not written back: no data row changed
        np.testing.assert_array_equal(out[0], data)
        _assert_six(out, _tbe_oracle(idx, data, cache, tag, 1))
        tp = _G._LruCacheV2Compose(pre_route_count=1)(
            torch.from_numpy(idx),
            torch.from_numpy(data),
            torch.from_numpy(cache),
            torch.from_numpy(tag),
            torch.from_numpy(np.array([0], np.int32)),
        )
        for j in (0, 1, 2, 3, 5):
            np.testing.assert_array_equal(np.asarray(out[j]), tp[j].numpy())


def test_flush_skips_empty_slots():
    # data[tag[slot]] = cache[slot] only for non-empty slots; tag=-1 must not
    # alias to the last row.
    rows, emb = 200, 4
    data = np.arange(rows * emb, dtype=np.float32).reshape(rows, emb)
    cache = (1000 + np.arange(64 * emb, dtype=np.float32)).reshape(64, emb)
    tag = np.full(64, -1, np.int32)
    tag[5] = 10
    out = _G.lru_cache_v2_golden(
        np.array([0], np.int32), data, cache, tag, np.array([1], np.int32), 1
    )
    expected = data.copy()
    expected[10] = cache[5]
    np.testing.assert_array_equal(out[0], expected)
    tp = _G._LruCacheV2Compose(pre_route_count=1)(
        torch.from_numpy(np.array([0], np.int32)),
        torch.from_numpy(data),
        torch.from_numpy(cache),
        torch.from_numpy(tag),
        torch.from_numpy(np.array([1], np.int32)),
    )
    np.testing.assert_array_equal(out[0], tp[0].numpy())


def test_partially_empty_set_matches_oracle():
    # half of the ways empty: hits only on the real tags, empty ways are the
    # first victims (fresh stamps, ties -> highest way) and are never
    # written back.
    rng = np.random.default_rng(9)
    tag = np.full(64, -1, np.int32)
    tag[::2] = rng.choice(np.arange(200), 32, replace=False)
    data = rng.standard_normal((200, 2)).astype(np.float32)
    cache = rng.standard_normal((64, 2)).astype(np.float32)
    idx = rng.integers(0, 200, 40).astype(np.int32)
    _assert_six(
        _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], np.int32), 1),
        _tbe_oracle(idx, data, cache, tag, 1),
    )


def test_customize_inputs_projects_tags_into_home_sets():
    rng = np.random.default_rng(5)
    rows, tag_num, pre = 300, 4 * WAY, 2
    shift = pre.bit_length() - 1
    idx = rng.integers(0, rows, size=50).astype(np.int32)
    data = np.zeros((rows, 4), dtype=np.float32)
    cache = np.zeros(tag_num * 4, dtype=np.float32)
    raw = rng.integers(0, rows, size=tag_num).astype(np.int32)
    ret = _G.lru_cache_v2_customize_inputs(
        idx, data, cache, raw, np.array([0], np.int32), pre
    )
    tg = np.asarray(ret[3]).astype(np.int64)
    assert ret[0] is idx and ret[1] is data and ret[2] is cache
    assert np.asarray(ret[3]).dtype == raw.dtype and tg.shape == raw.shape
    assert tg.max() < rows  # -1 (empty slot) is the only value allowed below 0
    homes = (tg >> shift) % 4
    slot_sets = np.repeat(np.arange(4), WAY)
    reachable = np.isin(slot_sets, np.unique((np.arange(rows) >> shift) % 4))
    assert (homes == slot_sets)[reachable].all()


def test_out_of_range_indices_are_misses_without_exchange():
    # README: an index outside [0, N) is a miss that is neither exchanged nor
    # counted as overflow; the kernel skips it, and so must the references.
    rng = np.random.default_rng(12)
    rows, emb = 300, 2
    set_num, pre = 2, 1
    tag = np.zeros(set_num * WAY, np.int32)
    for s_ in range(set_num):
        tag[s_ * WAY : (s_ + 1) * WAY] = np.arange(rows)[
            np.arange(rows) % set_num == s_
        ][:WAY]
    data = rng.standard_normal((rows, emb)).astype(np.float32)
    cache = rng.standard_normal((set_num * WAY, emb)).astype(np.float32)
    idx = rng.integers(0, rows, 60).astype(np.int32)
    idx[::7] = -1  # negative
    idx[1::11] = rows + 5  # >= rows
    idx[2::13] = rows * 1000
    out = _G.lru_cache_v2_golden(idx, data, cache, tag, np.array([0], np.int32), pre)
    oor = (idx < 0) | (idx >= rows)
    assert np.all(out[3][oor] == -1)  # offset -1 on every out-of-range position
    assert not np.isin(
        out[4][: int(out[5][0])], idx[oor]
    ).any()  # never reported as overflow
    assert not np.isin(out[2], idx[oor]).any()  # never exchanged into the cache
    _assert_six(out, _tbe_oracle(idx, data, cache, tag, pre))
    tp = _G._LruCacheV2Compose(pre_route_count=pre)(
        torch.from_numpy(idx),
        torch.from_numpy(data),
        torch.from_numpy(cache),
        torch.from_numpy(tag),
        torch.from_numpy(np.array([0], np.int32)),
    )
    for j in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(np.asarray(out[j]), tp[j].numpy())


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_golden_does_not_mutate_its_inputs(idx_dtype):
    # TTK reuses the same input arrays for golden, third_party and the NPU;
    # a reference that wrote through an aliased input (an int64 tag needs no
    # dtype cast, so .to(int64) shares storage) would corrupt them.
    idx, data, cache, tag, pre = _case(21)
    idx = idx.astype(idx_dtype)
    tag = tag.astype(idx_dtype)
    last = np.array([0], idx_dtype)
    keep = [a.copy() for a in (idx, data, cache, tag, last)]
    out1 = _G.lru_cache_v2_golden(idx, data, cache, tag, last, pre)
    for a, b in zip((idx, data, cache, tag, last), keep):
        np.testing.assert_array_equal(a, b)
    out2 = _G.lru_cache_v2_golden(idx, data, cache, tag, last, pre)
    for a, b in zip(out1, out2):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    tp = _G._LruCacheV2Compose(pre_route_count=pre)(
        torch.from_numpy(idx),
        torch.from_numpy(data),
        torch.from_numpy(cache),
        torch.from_numpy(tag),
        torch.from_numpy(last),
    )
    for j in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(np.asarray(out1[j]), tp[j].numpy())


def test_customize_inputs_marks_unreachable_sets_as_empty():
    # rows=3, pre_route_count=2, tag_num=512 -> 8 sets but only 2 reachable.
    # Random tags in the 6 unreachable sets would be written back by a flush
    # concurrently with other lanes writing the same data row (undefined
    # winner on device); the hook must turn them into empty slots instead.
    rows, tag_num, pre, emb = 3, 512, 2, 2
    shift = pre.bit_length() - 1
    set_num = tag_num // WAY
    rng = np.random.default_rng(4)
    idx = rng.integers(0, rows, 20).astype(np.int32)
    data = rng.standard_normal((rows, emb)).astype(np.float32)
    cache = rng.standard_normal((tag_num, emb)).astype(np.float32)
    raw = rng.integers(0, rows, size=tag_num).astype(
        np.int32
    )  # every value duplicates across sets
    new_tag = _G.lru_cache_v2_customize_inputs(
        idx, data, cache.reshape(-1), raw, np.array([0], np.int32), pre
    )[3]
    tg = np.asarray(new_tag).reshape(set_num, WAY)
    reach = {(r >> shift) % set_num for r in range(rows)}
    for s_ in range(set_num):
        if s_ in reach:
            assert np.all((tg[s_] >= 0) & (tg[s_] < rows))
            assert np.all(((tg[s_] >> shift) % set_num) == s_)
        else:
            assert np.all(tg[s_] == -1)  # empty slots: flush must skip them
    # a flush with that state writes back only the reachable sets' rows
    out = _G.lru_cache_v2_golden(
        idx, data, cache, new_tag, np.array([1], np.int32), pre
    )
    expected = data.copy()
    for s_ in reach:
        for slot in range(s_ * WAY, (s_ + 1) * WAY):
            expected[int(out[2][slot])] = out[1].reshape(tag_num, emb)[slot]
    np.testing.assert_array_equal(out[0], expected)
    tp = _G._LruCacheV2Compose(pre_route_count=pre)(
        torch.from_numpy(idx),
        torch.from_numpy(data),
        torch.from_numpy(cache),
        torch.from_numpy(np.asarray(new_tag)),
        torch.from_numpy(np.array([1], np.int32)),
    )
    np.testing.assert_array_equal(out[0], tp[0].numpy())


def test_torch_third_party_matches_golden():
    for seed in list(range(20)) + list(range(1000, 1010)):
        idx, data, cache, tag, pre = _case(seed, heavy=seed >= 1000)
        gold = _G.lru_cache_v2_golden(
            idx, data, cache, tag, np.array([0], np.int32), pre
        )
        tp = _G._LruCacheV2Compose(pre_route_count=pre)(
            torch.from_numpy(idx),
            torch.from_numpy(data),
            torch.from_numpy(cache),
            torch.from_numpy(tag),
            torch.from_numpy(np.array([0], np.int32)),
        )
        for j in (0, 1, 2, 3, 5):
            np.testing.assert_array_equal(
                np.asarray(gold[j]), tp[j].numpy(), err_msg=f"slot {j} seed {seed}"
            )
        cnt = int(gold[5][0])
        canon = gold[4].copy()
        canon[:cnt] = np.sort(canon[:cnt])
        canon[cnt:] = 0
        np.testing.assert_array_equal(canon, tp[4].numpy())
