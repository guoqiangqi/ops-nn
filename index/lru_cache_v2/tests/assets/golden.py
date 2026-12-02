#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""LRUCacheV2 test assets: golden + pre_compare + tolerance (TTK TestSpec).

Registered: kernel + GEIR (GEIR reuses the kernel TestSpec). The operator is
GE IR graph mode only (aclnn_exclude), so no aclnn/e2e route is registered.

Third party (cross_check): the torch implementation below supplies the
independent reference. Tolerance: float outputs use cross_check level L0
(looser than the default L1); int outputs keep binary_equal — TTK
cross_check supports fp16/bf16/fp32 only and int outputs carry exact
semantics (a difference of 1 is a defect). The three-way comparison is
elementwise and pre_compare receives the NPU/golden pair only, so the
third_party emits not_in_cache_index_list already in canonical form
(sorted head + zero tail) to match the pre_compare-normalized sides.

customize_inputs: TTK generates tags fully at random, which would place
stale values in foreign sets — their eviction write-backs race across
lanes on the NPU (undefined winner), so precision cases must start from
the well-formed cache state the hook builds (tags projected into their
home sets; see lru_cache_v2_customize_inputs).

Semantics (README.md, op_kernel/arch35/lru_cache_v2.h; reference: the TBE
kernel canndev ops/built-in/tbe/impl/dynamic/lru_cache_v2.py, whose ST
golden test_lru_cache_v2_csv.py agrees on the two-phase split, victim order
and offsets):
    layout:   way_num is fixed to 64, set_num = tag_num // 64,
              set = (index >> log2(pre_route_count)) % set_num
    recency:  one stamp per cache slot plus a call counter, kept in the
              kernel workspace ACROSS calls. Every call (flush included)
              takes the next counter value as its timestamp; a slot that is
              hit or loaded gets that timestamp. "Least recently used" is
              therefore measured across calls, not within one call.
    The operator runs in TWO PHASES, which is what makes it differ from a
    plain sequential LRU walk:
    phase 1 (classify): every index is classified against the INITIAL tag
              state; no tag is modified in this phase, so a later access to
              an index that missed earlier in the same call is still a miss.
              hit:  index_offset_list[i] = (set*64 + way) * embedding_dim
                    (element offset into the flattened cache, -1 on miss),
                    the way is stamped with this call's timestamp and the
                    set's cache_count grows by one (hit OCCURRENCES, repeated
                    hits included — reference cache_cnt)
              miss: index_offset_list[i] = -1, the index is appended to its
                    set's miss list (in index_list order)
    phase 2 (exchange): each set independently replays its miss list. A set
              can take (way_num - cache_count) misses; the k-th of them
              evicts the k-th way in the set's victim order: ascending stamp,
              ties resolved to the HIGHEST way index (the reference sorts by
              stamp descending with a stable sort and takes from the end of
              the list). Ways hit in this call carry the largest stamp and
              so are never chosen.
              data[victim_tag] = cache[victim slot]   (write back),
              cache[victim slot] = data[index]        (load, IN PLACE:
                    data and the data output alias the same storage, so a
                    row written back by an earlier exchange is what a later
                    exchange reads),
              tag[victim slot]  = index, stamp[victim slot] = call timestamp
              The misses a set could NOT take are its OVERFLOW and are what
              the operator reports: not_in_cache_index_list holds them (in
              index_list order here; the kernel allocates slots with a
              cross-set atomic, so only the multiset is defined) and
              not_in_cache_number counts them. When a set is hit at least
              way_num times in one call, every miss of that set overflows.
    flush (is_last_call != 0): data[tag[slot]] = cache[slot] for every slot;
              the call counter still advances; the kernel writes
              not_in_cache_number = 0 and does NOT touch index_offset_list /
              not_in_cache_index_list (they keep the output buffer's prior
              content, zero from the graph runner's zero-initialisation).
              The golden returns all three zero-filled (suppress
              index_offset_list / not_in_cache_index_list in the case CSV if
              a runner does not zero-initialize them).

Implementation notes:
- data / cache / tag are in-place updated (input and output share the same
  name), the golden computes the post-update state directly.
- Recency stamps and the call counter live in the kernel workspace and
  PERSIST across calls; a single case (no ``time_stamp`` argument) models
  the first call on a fresh, zero-initialised workspace, so its LRU order
  is "touched in this call" before "never touched".
- The kernel allocates not_in_cache slots with an atomic counter racing
  across sets, so the ORDER of the first not_in_cache_number entries of
  not_in_cache_index_list is not deterministic: pre_compare sorts that head
  on both sides and clears the tail (the kernel never writes it).
- Case CSV: index values must be valid data rows (>= 0 and < N); tag_num
  must be a multiple of 64; pre_route_count must be a power of 2 (the tiling
  rejects invalid cases upstream).
- Dtypes follow the operator prototype (op_graph/lru_cache_v2_proto.h):
  index_list / tag / is_last_call accept int32|int64, data / cache accept
  float16|float32. Anything else is rejected by _check_dtypes — the operator
  registers no binary combo for it, so a golden computed for such dtypes
  could never be reproduced on the NPU.
"""

import numpy

# Registration notes (mirrors quant/wts_arq/tests/assets/golden.py):
# - Two registries: "__spec__" feeds the new TestSpec loader (class form,
#   carries golden/pre_compare/tolerance as a whole); "__golden__" feeds the
#   legacy CustomPluginManager compat layer — the geir golden generation
#   still scans it ("Scanning custom golden for type: kernel" in ttk logs),
#   so both tables are needed for full pathway coverage.
# - Two op-name keys in each table: the kernel route addresses the operator
#   by its lowercase kernel name "lru_cache_v2" (tbe main_func / ops-info
#   name), while the GEIR route builds the graph from the operator IR, so
#   the CSV op_name there must be the REG_OP type name "LRUCacheV2"
#   (ProtoLoader resolves REG_OP names only).
__golden__ = {
    "kernel": {
        "lru_cache_v2": "lru_cache_v2_golden",
        "LRUCacheV2": "lru_cache_v2_golden",
    },
}

__spec__ = {
    "lru_cache_v2": "LruCacheV2TestSpec",
    "LRUCacheV2": "LruCacheV2TestSpec",
}

WAY_NUM = 64

# Operator prototype dtype contract (op_graph/lru_cache_v2_proto.h):
#   index_list / tag / is_last_call : DT_INT32, DT_INT64
#   data / cache                    : DT_FLOAT16, DT_FLOAT (float32)
_INT_DTYPES = (numpy.dtype("int32"), numpy.dtype("int64"))
_FLOAT_DTYPES = (numpy.dtype("float16"), numpy.dtype("float32"))

_TOL_KERNEL = {
    # float outputs (data / cache rows) go through the three-way cross_check
    # with level L0 (mare 10.0 / mere 2.0 / rmse 2.0); int outputs keep
    # binary_equal — TTK cross_check supports fp16/bf16/fp32 only.
    "float16": {"standard": "mix_tolerance", "level": "L0"},
    "float32": {"standard": "mix_tolerance", "level": "L0"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}


def _check_dtypes(index_np, data_np, cache_np, tag_np, last_np):
    """Reject dtypes outside the operator prototype (e.g. float64 data or
    int16 index): a golden silently computed for such dtypes could never be
    reproduced on the NPU (no registered binary combo) and would surface as
    a confusing precision failure instead of a clear configuration error."""
    for name, arr, allowed in (
        ("index_list", index_np, _INT_DTYPES),
        ("data", data_np, _FLOAT_DTYPES),
        ("cache", cache_np, _FLOAT_DTYPES),
        ("tag", tag_np, _INT_DTYPES),
        ("is_last_call", last_np, _INT_DTYPES),
    ):
        if numpy.asarray(arr).dtype not in allowed:
            raise ValueError(
                f"{name} dtype {numpy.asarray(arr).dtype} is outside the operator prototype; "
                f"supported: {[str(t) for t in allowed]}"
            )


def _check_inputs(index_flat, data_np, tag_num, pre_route_count):
    emb = data_np.shape[-1]
    if tag_num <= 0 or tag_num % WAY_NUM != 0:
        raise ValueError(
            f"tag size {tag_num} must be a positive multiple of way_num {WAY_NUM}"
        )
    if emb <= 0:
        raise ValueError(f"data embedding_dim must be positive, got {emb}")
    if pre_route_count < 1 or (pre_route_count & (pre_route_count - 1)) != 0:
        raise ValueError(f"pre_route_count {pre_route_count} must be a power of 2")
    if index_flat.size and (
        index_flat.min() < 0 or int(index_flat.max()) >= data_np.shape[0]
    ):
        raise ValueError("index_list values must be >= 0 and < data row number")


def lru_cache_v2_golden(
    index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs
):
    """CPU golden for lru_cache_v2 (kernel/GEIR route, numpy.ndarray in/out).

    Inputs follow the operator definition order (index_list, data, cache,
    tag, is_last_call); pre_route_count is the only attribute. Returns the
    six outputs in definition order: data, cache, tag, index_offset_list,
    not_in_cache_index_list, not_in_cache_number.

    Cross-call state (the recency stamps and the call counter) lives in the
    kernel's workspace, not in a tensor, so a single TTK case cannot see it:
    by default the golden models the FIRST call on a fresh workspace (all
    stamps 0, counter 0). To chain calls, pass an int64 array of length
    tag_num + 1 as ``time_stamp`` (stamps, then the counter): it is updated
    in place so it can be fed into the next call. ``thread_num`` sets the
    lane count of the replay model (the kernel launches 512 threads).
    """
    time_stamp = kwargs.get("time_stamp")
    thread_num = int(kwargs.get("thread_num", 512))
    idx_np = numpy.asarray(index_list)
    idx_dtype = idx_np.dtype
    idx_flat = idx_np.reshape(-1).astype(numpy.int64)
    data_np = numpy.asarray(data)
    cache_np = numpy.asarray(cache)
    tag_np = numpy.asarray(tag)

    # Dtype guard: the kernel/GEIR pathway does not consume customize_inputs
    # (aclnn/framework_api only), so TTK's input pipeline may hand float64
    # tensors to the golden even though the CSV declares float16/float32.
    # Demote to the widest operator-supported float type before validation.
    if data_np.dtype == numpy.float64:
        data_np = data_np.astype(numpy.float32)
    if cache_np.dtype == numpy.float64:
        cache_np = cache_np.astype(numpy.float32)

    tag_flat = tag_np.reshape(-1)
    tag_dtype = tag_np.dtype
    pre_route_count = int(pre_route_count)

    emb = int(data_np.shape[-1])
    tag_num = int(tag_flat.size)
    _check_dtypes(idx_np, data_np, cache_np, tag_np, is_last_call)
    _check_inputs(idx_flat, data_np, tag_num, pre_route_count)
    set_num = tag_num // WAY_NUM
    shift = pre_route_count.bit_length() - 1

    out_data = data_np.copy()
    out_cache_rows = cache_np.reshape(tag_num, emb).copy()
    out_tag = tag_flat.astype(numpy.int64)
    n_idx = int(idx_flat.size)
    is_last = int(numpy.asarray(is_last_call).reshape(-1)[0]) != 0

    # Cross-call state: stamps[0..tag_num) + counter. A fresh workspace is
    # zero-initialised (verified on device); every call, flush included,
    # takes the next counter value as its timestamp.
    if time_stamp is None:
        state = numpy.zeros(tag_num + 1, dtype=numpy.int64)
    else:
        state = numpy.asarray(time_stamp)
        if state.dtype != numpy.int64 or state.size != tag_num + 1:
            raise ValueError("time_stamp must be an int64 array of length tag_num + 1")
    stamps = state[:tag_num].copy()
    state[tag_num] += 1
    iterate_ts = int(state[tag_num])

    if is_last:
        for slot in range(tag_num):
            out_data[int(out_tag[slot])] = out_cache_rows[slot]
        return [
            out_data,
            out_cache_rows.reshape(cache_np.shape),
            out_tag.astype(tag_dtype, copy=False),
            numpy.zeros(n_idx, dtype=idx_dtype),
            numpy.zeros(n_idx, dtype=idx_dtype),
            numpy.zeros(1, dtype=idx_dtype),
        ]

    # Two-phase set-associative LRU with cross-call recency (reference: the
    # TBE kernel lru_cache_v2.py; its ST golden test_lru_cache_v2_csv.py
    # agrees on the two-phase split, victim order and offsets).
    # Phase 1 classifies every index against the INITIAL tag state (no tag
    # is modified, so an index that missed earlier is still a miss when it
    # repeats); a hit stamps its way with this call's number and counts as
    # one cache entry for the exchange bound (repeats included).
    # Phase 2 exchanges, per set, the first (way_num - hit occurrences)
    # misses against the set's ways ordered by ascending stamp (ties ->
    # highest way): the least recently used across ALL calls goes first, the
    # ways hit in this call carry the largest stamp and go last. Misses at
    # or beyond the bound are the set's OVERFLOW and are reported through
    # not_in_cache_index_list / not_in_cache_number.
    offsets = numpy.full(n_idx, -1, dtype=numpy.int64)
    rows = int(data_np.shape[0])
    sets_all = (idx_flat >> shift) % set_num
    order = numpy.argsort(sets_all, kind="stable")
    sorted_sets = sets_all[order]
    sorted_idx = idx_flat[order].tolist()
    order_list = order.tolist()
    set_starts = numpy.searchsorted(sorted_sets, numpy.arange(set_num))
    set_ends = numpy.searchsorted(sorted_sets, numpy.arange(set_num) + 1)

    set_events = [
        [] for _ in range(set_num)
    ]  # per set: (victim_tag, victim_slot, miss_index)
    overflow = []  # (global_pos, miss_index)
    final_tags = [None] * set_num

    for s in range(set_num):
        base = s * WAY_NUM
        tags = out_tag[base : base + WAY_NUM].tolist()
        final_tags[s] = tags
        start = int(set_starts[s])
        end = int(set_ends[s])
        if start == end:
            continue

        # Phase 1: classify against the initial tag state. tts: tag -> first
        # way holding it (.index()); hit_cnt: hit OCCURRENCES (reference
        # cache_cnt).
        tts = [-1] * rows
        for w in range(WAY_NUM):
            t = tags[w]
            if tts[t] == -1:
                tts[t] = w
        set_stamps = stamps[base : base + WAY_NUM].copy()
        positions = order_list[start:end]
        indices = sorted_idx[start:end]
        set_misses = []  # (global_pos, miss_index) in index_list order
        hit_cnt = 0
        for k in range(len(indices)):
            index = indices[k]
            i = positions[k]
            w = tts[index]
            if w >= 0:
                set_stamps[w] = iterate_ts
                hit_cnt += 1
                # element offset into the flattened cache (reference output)
                offsets[i] = (base + w) * emb
            else:
                set_misses.append((i, index))

        # Phase 2: exchange bound = way_num - hit occurrences (never below
        # 0). Victim order: the reference sorts by stamp DESCENDING with a
        # stable sort (equal stamps keep ascending way order) and takes the
        # k-th victim from the END, i.e. ascending stamp, ties -> HIGHEST way.
        quota = max(0, WAY_NUM - hit_cnt)
        processed = min(len(set_misses), quota)
        victims = numpy.lexsort((-numpy.arange(WAY_NUM), set_stamps))[
            :processed
        ].tolist()
        for (i, index), victim_way in zip(set_misses[:processed], victims):
            victim_tag = tags[victim_way]
            set_events[s].append((victim_tag, base + victim_way, index))
            set_stamps[victim_way] = iterate_ts
            tags[victim_way] = index
        overflow.extend(set_misses[processed:])
        stamps[base : base + WAY_NUM] = set_stamps

    # Replay the exchanges in the kernel's execution model: set s is owned by
    # lane s % thread_num, a lane runs its sets one after another, lanes run
    # concurrently. With well-formed tags no two sets touch the same data
    # row, so only the per-lane order matters; it is reproduced here so that
    # in-place loads see the write-backs of the same lane's earlier sets.
    for tid in range(min(thread_num, set_num)):
        for s in range(set_num):
            if s % thread_num != tid:
                continue
            for victim_tag, victim_slot, index in set_events[s]:
                out_data[victim_tag] = out_cache_rows[victim_slot]
                out_cache_rows[victim_slot] = out_data[index]
    for s in range(set_num):
        out_tag[s * WAY_NUM : (s + 1) * WAY_NUM] = final_tags[s]
    state[:tag_num] = stamps

    # Overflow (the set's misses beyond its exchange bound) is what the
    # operator reports as "not in cache". Slots are allocated with a
    # cross-set atomic in the kernel, so only the multiset is defined; the
    # golden lists them in index_list order and pre_compare sorts both sides.
    overflow.sort(key=lambda e: e[0])
    overflow_count = len(overflow)
    overflow_list = numpy.zeros(n_idx, dtype=numpy.int64)
    if overflow:
        overflow_list[:overflow_count] = [index for _, index in overflow]

    return [
        out_data,
        out_cache_rows.reshape(cache_np.shape),
        out_tag.astype(tag_dtype, copy=False),
        offsets.astype(idx_dtype, copy=False),
        overflow_list.astype(idx_dtype, copy=False),
        numpy.array([overflow_count], dtype=idx_dtype),
    ]


def lru_cache_v2_pre_compare(*outputs, **kwargs):
    """Order-agnostic normalization for not_in_cache_index_list.

    TTK invoke_pre_compare passes ALL device outputs first, then ALL goldens
    (ttk/core_modules/common/comparison/comparison.py: func(*outputs, *goldens)).
    For this six-output operator the 12 positional args are:
        outputs[0..5]  = NPU data, cache, tag, index_offset_list,
                        not_in_cache_index_list, not_in_cache_number
        outputs[6..11] = golden data, cache, tag, index_offset_list,
                        not_in_cache_index_list, not_in_cache_number
    The kernel allocates not_in_cache slots (the OVERFLOW report) with a
    cross-set atomic counter, so only the first not_in_cache_number entries
    are meaningful and their order is not deterministic: sort that head on
    both sides and clear the tail. None / suppressed slots never reach this
    hook; skipped anyway.

    Device outputs arrive as read-only numpy views, so normalize on copies
    and return the transformed squence (TTK uses the return value).
    """
    del kwargs
    if len(outputs) < 12:
        return
    npu_miss_list = outputs[4]
    npu_miss_num = outputs[5]
    gold_miss_list = outputs[10]
    if npu_miss_list is None or gold_miss_list is None or npu_miss_num is None:
        return
    if npu_miss_list.size == 0 or gold_miss_list.size == 0:
        return
    count = int(numpy.asarray(npu_miss_num).reshape(-1)[0])
    count = max(0, min(count, npu_miss_list.size, gold_miss_list.size))
    npu_norm = numpy.array(npu_miss_list, copy=True)
    gold_norm = numpy.array(gold_miss_list, copy=True)
    npu_norm[:count] = numpy.sort(npu_norm[:count])
    gold_norm[:count] = numpy.sort(gold_norm[:count])
    npu_norm[count:] = 0
    gold_norm[count:] = 0
    transformed = list(outputs)
    transformed[4] = npu_norm
    transformed[10] = gold_norm
    return transformed


def _torch_compute(index_list, data, cache, tag, is_last_call, pre_route_count):
    """Independent torch reference used as the cross_check third_party.

    Deliberately structured differently from the numpy golden: a single
    flat pass builds the per-set miss lists (no argsort grouping), the
    per-set recency lives in a [set_num, way_num] tensor, and the victim
    order is obtained with a composite-key argsort instead of lexsort.
    Semantics are those of the reference TBE kernel: classification against
    the initial tag state, then per-set exchange of the first
    (way_num - hit occurrences) misses with the set's ways in (ascending
    stamp, ties -> highest way) order; the remaining misses are the overflow
    reported through not_in_cache. The third_party receives tensors only,
    so it models the first call on a fresh workspace (stamps 0, call 1).
    """
    import torch

    # same prototype dtype contract as the numpy golden (see _check_dtypes)
    _torch_int = (torch.int32, torch.int64)
    _torch_float = (torch.float16, torch.float32)
    for name, arr, allowed in (
        ("index_list", index_list, _torch_int),
        ("data", data, _torch_float),
        ("cache", cache, _torch_float),
        ("tag", tag, _torch_int),
        ("is_last_call", is_last_call, _torch_int),
    ):
        dt = torch.as_tensor(arr).dtype
        if dt not in allowed:
            raise ValueError(
                f"{name} dtype {dt} is outside the operator prototype; "
                f"supported: {[str(t) for t in allowed]}"
            )

    idx = torch.as_tensor(index_list).detach().cpu().to(torch.int64).reshape(-1)
    data_t = torch.as_tensor(data).detach().cpu()
    cache_t = torch.as_tensor(cache).detach().cpu()
    tag_t = torch.as_tensor(tag).detach().cpu()
    idx_dtype = torch.as_tensor(index_list).dtype
    tag_dtype = tag_t.dtype
    tag_flat = tag_t.reshape(-1).to(torch.int64)
    is_last = int(torch.as_tensor(is_last_call).detach().cpu().reshape(-1)[0]) != 0

    emb = int(data_t.shape[-1])
    tag_num = int(tag_flat.numel())
    set_num = tag_num // WAY_NUM
    shift = int(pre_route_count).bit_length() - 1
    n_idx = int(idx.numel())

    out_data = data_t.clone()
    out_cache_rows = cache_t.reshape(tag_num, emb).clone()
    out_tag = tag_flat.clone()

    zero_offsets = torch.zeros(n_idx, dtype=idx_dtype)
    zero_miss = torch.zeros(n_idx, dtype=idx_dtype)
    zero_num = torch.zeros(1, dtype=idx_dtype)
    if is_last:
        # plain sequential copy: duplicate tags exist in real caches and
        # index_copy_ leaves the winning writer undefined on duplicates,
        # while the kernel/golden semantics are last-slot-wins.
        for slot in range(tag_num):
            out_data[int(out_tag[slot])] = out_cache_rows[slot]
        return [
            out_data,
            out_cache_rows.reshape(cache_t.shape),
            out_tag.to(tag_dtype),
            zero_offsets,
            zero_miss,
            zero_num,
        ]

    # Cross-call recency lives in the kernel workspace; the third_party
    # receives tensors only, so it models the first call on a fresh
    # workspace: every stamp starts at 0 and this call's number is 1.
    iterate_ts = 1

    # Phase 1: classify every index against the initial tag state.
    tag_of_slot = out_tag.reshape(set_num, WAY_NUM)  # view, read-only here
    sets_of_idx = (idx >> shift) % set_num
    offsets = torch.full((n_idx,), -1, dtype=torch.int64)
    stamps = torch.zeros(set_num, WAY_NUM, dtype=torch.int64)  # fresh workspace: all 0
    hit_cnt = [0] * set_num  # hit OCCURRENCES per set (reference cache_cnt)
    miss_pos = []  # per set: list of (global_pos, miss_index), index_list order
    for _ in range(set_num):
        miss_pos.append([])
    idx_list = idx.tolist()
    set_list = sets_of_idx.tolist()
    tag_rows = tag_of_slot.tolist()
    for i in range(n_idx):
        index = idx_list[i]
        s = set_list[i]
        row = tag_rows[s]
        try:
            w = row.index(index)  # first matching way (lowest way index)
        except ValueError:
            miss_pos[s].append((i, index))
            continue
        stamps[s, w] = iterate_ts
        hit_cnt[s] += 1
        offsets[i] = (s * WAY_NUM + w) * emb

    # Phase 2: exchange bound = way_num - hit occurrences (reference). Victim
    # order: ascending stamp, ties -> HIGHEST way, i.e. the reference's stable
    # descending sort read from the end. Encoded as one composite key
    # (stamp * WAY_NUM + (WAY_NUM-1-way)): stamps are non-negative so the key
    # is monotone in that order and unique per way. Misses at or beyond the
    # bound are the set's overflow -> not_in_cache outputs.
    events = [
        [] for _ in range(set_num)
    ]  # per set: (victim_tag, victim_slot, miss_index)
    overflow = []
    tags_work = out_tag.reshape(set_num, WAY_NUM).clone()
    key = stamps * WAY_NUM + (WAY_NUM - 1 - torch.arange(WAY_NUM, dtype=torch.int64))
    order_v = torch.argsort(key, dim=1).tolist()
    for s in range(set_num):
        quota = max(0, WAY_NUM - hit_cnt[s])
        processed = min(len(miss_pos[s]), quota)
        for (i, index), vw in zip(miss_pos[s][:processed], order_v[s][:processed]):
            victim_tag = int(tags_work[s, vw])
            events[s].append((victim_tag, s * WAY_NUM + vw, index))
            tags_work[s, vw] = index
        overflow.extend(miss_pos[s][processed:])
    out_tag = tags_work.reshape(-1)

    # Replay per lane (set s is owned by lane s % thread_num, lanes run
    # concurrently); loads read the in-place data output.
    thread_num = 512
    for tid in range(min(thread_num, set_num)):
        for s in range(set_num):
            if s % thread_num == tid:
                for victim_tag, victim_slot, index in events[s]:
                    out_data[victim_tag] = out_cache_rows[victim_slot]
                    out_cache_rows[victim_slot] = out_data[index]

    # canonical form to match the pre_compare-normalized NPU/golden sides:
    # sorted head (the kernel's slot order is a cross-set atomic) + zero tail
    miss_out = torch.zeros(n_idx, dtype=torch.int64)
    if overflow:
        miss_out[: len(overflow)] = torch.tensor(
            sorted(index for _, index in overflow), dtype=torch.int64
        )
    return [
        out_data,
        out_cache_rows.reshape(cache_t.shape),
        out_tag.to(tag_dtype),
        offsets.to(idx_dtype),
        miss_out.to(idx_dtype),
        torch.tensor([len(overflow)], dtype=idx_dtype),
    ]


def lru_cache_v2_customize_inputs(
    index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs
):
    """Project random tag values into their home sets (well-formed cache state).

    The kernel searches for hits inside the index's own set only and
    serializes each set on one lane, so a well-formed cache (every tag
    sitting in the set it hashes to) is fully deterministic. Fully random
    tags place stale values in foreign sets; their eviction write-backs then
    race across lanes on the NPU (undefined winner) and no golden can match
    them bit-exactly. This hook keeps values in [0, rows), derives them from
    the original random tags (diversity preserved) and only rewrites the set
    bits. Sets with no reachable row keep their original tags — such sets
    are never accessed by any index < rows.
    """
    del kwargs
    # Dtype guard: the TTK input pipeline may promote float16/float32 data and
    # cache tensors to float64 (e.g., via numpy.random.uniform without a final
    # cast on some paths). The operator prototype only supports float16 and
    # float32; _check_dtypes would reject float64. Cast to the widest supported
    # float type before the golden sees the inputs.
    if isinstance(data, numpy.ndarray) and data.dtype == numpy.float64:
        data = data.astype(numpy.float32)
    if isinstance(cache, numpy.ndarray) and cache.dtype == numpy.float64:
        cache = cache.astype(numpy.float32)

    tag_np = numpy.asarray(tag)
    data_np = numpy.asarray(data)
    rows = int(data_np.shape[0])
    tag_num = int(tag_np.size)
    pre_route_count = int(pre_route_count)
    if rows <= 0 or tag_num == 0 or tag_num % WAY_NUM != 0:
        return (index_list, data, cache, tag, is_last_call)
    if pre_route_count < 1 or (pre_route_count & (pre_route_count - 1)) != 0:
        return (index_list, data, cache, tag, is_last_call)
    set_num = tag_num // WAY_NUM
    shift = pre_route_count.bit_length() - 1
    values = numpy.arange(rows, dtype=numpy.int64)
    homes = (values >> shift) % set_num
    new_tag = tag_np.reshape(-1).astype(numpy.int64, copy=True)
    for s in range(set_num):
        valid = values[homes == s]
        if valid.size == 0:
            continue
        slots = slice(s * WAY_NUM, (s + 1) * WAY_NUM)
        new_tag[slots] = valid[new_tag[slots] % valid.size]
    new_tag = new_tag.reshape(tag_np.shape).astype(tag_np.dtype, copy=False)
    return (index_list, data, cache, new_tag, is_last_call)


class _LruCacheV2Compose:
    """third_party entry: framework passes inputs by name (torch tensors for
    the kernel/GEIR route, converted from numpy) and attrs to __init__."""

    def __init__(self, pre_route_count=1, **kwargs):
        self.pre_route_count = int(pre_route_count)

    def __call__(self, index_list, data, cache, tag, is_last_call, **kwargs):
        return _torch_compute(
            index_list, data, cache, tag, is_last_call, self.pre_route_count
        )


class LruCacheV2TestSpec:
    """lru_cache_v2 kernel/GEIR TestSpec (GEIR reuses the kernel registration)."""

    golden = lru_cache_v2_golden
    pre_compare = lru_cache_v2_pre_compare
    customize_inputs = lru_cache_v2_customize_inputs
    third_party = {"torch": _LruCacheV2Compose}
    tolerance = _TOL_KERNEL
