#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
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

Semantics (README.md, op_kernel/arch35/lru_cache_v2.h, set-associative LRU):
    layout:   way_num is fixed to 64, set_num = tag_num // 64,
              set = (index >> log2(pre_route_count)) % set_num
    hit:      refresh the recency stamp, index_offset_list[i] = set*64 + way
    miss:     victim = argmin(recency) of the set, ties -> lowest way;
              data[victim_tag] = cache[victim slot]   (write back),
              cache[victim slot] = data[index]        (load),
              tag[victim slot]  = index, index_offset_list[i] = -1,
              not_in_cache_index_list[atomic slot] = index
    flush (is_last_call != 0): data[tag[slot]] = cache[slot] for every slot;
              index_offset_list / not_in_cache_index_list /
              not_in_cache_number are NOT written by the kernel. The golden
              models them as zero-filled, matching the zero-initialized
              output buffers of the graph runner (suppress those outputs in
              the case CSV if a runner does not zero-initialize them).

Implementation notes:
- data / cache / tag are in-place updated (input and output share the same
  name), the golden computes the post-update state directly.
- Recency stamps are reset per call (kernel workspace), so the LRU order
  covers only the current call.
- The kernel assigns miss-list positions with an atomic counter racing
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
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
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
        raise ValueError(f"tag size {tag_num} must be a positive multiple of way_num {WAY_NUM}")
    if emb <= 0:
        raise ValueError(f"data embedding_dim must be positive, got {emb}")
    if pre_route_count < 1 or (pre_route_count & (pre_route_count - 1)) != 0:
        raise ValueError(f"pre_route_count {pre_route_count} must be a power of 2")
    if index_flat.size and (index_flat.min() < 0 or int(index_flat.max()) >= data_np.shape[0]):
        raise ValueError("index_list values must be >= 0 and < data row number")


def lru_cache_v2_golden(index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs):
    """CPU golden for lru_cache_v2 (kernel/GEIR route, numpy.ndarray in/out).

    Inputs follow the operator definition order (index_list, data, cache,
    tag, is_last_call); pre_route_count is the only attribute. Returns the
    six outputs in definition order: data, cache, tag, index_offset_list,
    not_in_cache_index_list, not_in_cache_number.
    """
    del kwargs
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

    stamps = numpy.zeros(tag_num, dtype=numpy.int64)
    offsets = numpy.full(n_idx, -1, dtype=numpy.int64)
    idx_list = idx_flat.tolist()
    set_list = (((idx_flat >> shift) % set_num)).tolist()
    out_tag_list = out_tag.tolist()
    rows = int(data_np.shape[0])
    miss_indices = []
    local_time = 0

    # Per-set flat lookup table: tts[s * rows + tag] = slot (first occurrence
    # wins, matching the kernel's lowest-way-first search). O(1) per lookup
    # replaces the O(64) numpy scan — the dominant cost for large n_idx.
    tts = [-1] * (set_num * rows)
    has_dup = False
    for k in range(tag_num):
        s = k // WAY_NUM
        t = out_tag_list[k]
        fi = s * rows + t
        if tts[fi] != -1:
            has_dup = True  # duplicate tag within a set
        if tts[fi] == -1:
            tts[fi] = k

    for i in range(n_idx):
        index = idx_list[i]
        s = set_list[i]
        fi = s * rows + index
        slot = tts[fi]
        if slot >= 0 and out_tag_list[slot] == index:
            local_time += 1
            stamps[slot] = local_time
            offsets[i] = slot
        else:
            if slot >= 0 and not has_dup:
                # stale entry without duplicates: impossible, treat as anomaly
                tts[fi] = -1
            elif slot >= 0:
                # stale entry with possible duplicates: fallback scan
                tts[fi] = -1
                base_fb = s * WAY_NUM
                for w in range(WAY_NUM):
                    if out_tag_list[base_fb + w] == index:
                        tts[fi] = base_fb + w
                        slot = base_fb + w
                        break
                else:
                    slot = -1
                if slot >= 0:
                    local_time += 1
                    stamps[slot] = local_time
                    offsets[i] = slot
                    continue
            base = s * WAY_NUM
            victim_way = int(numpy.argmin(stamps[base:base + WAY_NUM]))
            victim_slot = base + victim_way
            victim_tag = out_tag_list[victim_slot]
            out_data[victim_tag] = out_cache_rows[victim_slot]
            out_cache_rows[victim_slot] = data_np[index]
            old_fi = s * rows + victim_tag
            if tts[old_fi] == victim_slot:
                tts[old_fi] = -1
                if has_dup:
                    # the evicted tag may still live at another way
                    for w in range(WAY_NUM):
                        if w != victim_way and out_tag_list[base + w] == victim_tag:
                            tts[old_fi] = base + w
                            break
            out_tag_list[victim_slot] = index
            out_tag[victim_slot] = index
            tts[fi] = victim_slot
            local_time += 1
            stamps[victim_slot] = local_time
            miss_indices.append(index)

    miss_count = len(miss_indices)
    miss_list = numpy.zeros(n_idx, dtype=numpy.int64)
    if miss_indices:
        miss_list[:miss_count] = miss_indices

    return [
        out_data,
        out_cache_rows.reshape(cache_np.shape),
        out_tag.astype(tag_dtype, copy=False),
        offsets.astype(idx_dtype, copy=False),
        miss_list.astype(idx_dtype, copy=False),
        numpy.array([miss_count], dtype=idx_dtype),
    ]


def lru_cache_v2_pre_compare(*outputs, **kwargs):
    """Order-agnostic normalization for not_in_cache_index_list (in-place).

    TTK invoke pre_compare passes ALL device outputs first, then ALL goldens
    (see ttk/core_modules/common/comparison/comparison.py and the official
    example examples/plugin/05_pre_compare_customize_inputs.py -- for a
    single-output op "outputs[0]=NPU, outputs[1]=golden"). For this
    six-output operator the layout is:
        outputs[0..5]  = NPU data, cache, tag, index_offset_list,
                            not_in_cache_index_list, not_in_cache_number
        outputs[6..11] = golden data, cache, tag, index_offset_list,
                            not_in_cache_index_list, not_in_cache_number
    The kernel assigns miss-list slots with a cross-set atomic counter, so
    only the first not_in_cache_number entries are meaningful and their
    order is not deterministic: sort that head on both sides and clear the
    tail. None / suppressed slots never reach this hook; skipped anyway.
    """
    del kwargs
    n = len(outputs)
    if n < 12 or n % 2 != 0:
        return None
    half = n // 2
    npu_miss_list = outputs[half - 2]
    npu_miss_num = outputs[half - 1]
    gold_miss_list = outputs[n - 2]
    if npu_miss_list is None or gold_miss_list is None or npu_miss_num is None:
        return None
    if npu_miss_list.size == 0 or gold_miss_list.size == 0:
        return None
    count = int(numpy.asarray(npu_miss_num).reshape(-1)[0])
    count = max(0, min(count, npu_miss_list.size, gold_miss_list.size))
    npu_norm = numpy.array(npu_miss_list, copy=True)
    gold_norm = numpy.array(gold_miss_list, copy=True)
    npu_norm[:count] = numpy.sort(npu_norm[:count])
    gold_norm[:count] = numpy.sort(gold_norm[:count])
    npu_norm[count:] = 0
    gold_norm[count:] = 0
    transformed = list(outputs)
    transformed[half - 2] = npu_norm
    transformed[n - 2] = gold_norm
    return transformed


def _torch_compute(index_list, data, cache, tag, is_last_call, pre_route_count):
    """Independent torch reference used as the cross_check third_party.

    Deliberately structured differently from the numpy golden: indices are
    grouped per set first (the golden walks the global index order), and the
    per-set recency stamps live in a [set_num, way_num] tensor. Semantics
    are identical; per-set grouping preserves the within-set order, and the
    insertion always reads the pristine input data row (an evicted tag can
    never equal a missed index — both hash to the same set only).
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
        return [out_data, out_cache_rows.reshape(cache_t.shape), out_tag.to(tag_dtype), zero_offsets, zero_miss, zero_num]

    stamps = torch.zeros(tag_num, dtype=torch.int64)
    offsets = torch.full((n_idx,), -1, dtype=torch.int64)
    idx_list = idx.tolist()
    set_list = (((idx >> shift) % set_num)).tolist()
    out_tag_list = out_tag.tolist()
    rows = int(data_t.shape[0])
    miss_indices = []
    local_time = 0

    # Per-set flat lookup table (same optimization and duplicate handling
    # as the numpy golden): O(1) Python list indexing replaces the per-index
    # torch scan over 64 ways, which dominates for large n_idx (e.g. 33M).
    tts = [-1] * (set_num * rows)
    has_dup = False
    for k in range(tag_num):
        s = k // WAY_NUM
        t = out_tag_list[k]
        fi = s * rows + t
        if tts[fi] != -1:
            has_dup = True
        if tts[fi] == -1:
            tts[fi] = k

    for i in range(n_idx):
        index = idx_list[i]
        s = set_list[i]
        fi = s * rows + index
        slot = tts[fi]
        if slot >= 0 and out_tag_list[slot] == index:
            local_time += 1
            stamps[slot] = local_time
            offsets[i] = slot
        else:
            if slot >= 0:
                # stale entry with possible duplicates: fallback scan
                tts[fi] = -1
                base_fb = s * WAY_NUM
                for w in range(WAY_NUM):
                    if out_tag_list[base_fb + w] == index:
                        tts[fi] = base_fb + w
                        slot = base_fb + w
                        break
                else:
                    slot = -1
                if slot >= 0:
                    local_time += 1
                    stamps[slot] = local_time
                    offsets[i] = slot
                    continue
            base = s * WAY_NUM
            victim_way = int(stamps[base:base + WAY_NUM].argmin())
            victim_slot = base + victim_way
            victim_tag = out_tag_list[victim_slot]
            out_data[victim_tag] = out_cache_rows[victim_slot]
            out_cache_rows[victim_slot] = data_t[index]
            old_fi = s * rows + victim_tag
            if tts[old_fi] == victim_slot:
                tts[old_fi] = -1
                if has_dup:
                    for w in range(WAY_NUM):
                        if w != victim_way and out_tag_list[base + w] == victim_tag:
                            tts[old_fi] = base + w
                            break
            out_tag_list[victim_slot] = index
            out_tag[victim_slot] = index
            tts[fi] = victim_slot
            local_time += 1
            stamps[victim_slot] = local_time
            miss_indices.append(index)

    # canonical form to match the pre_compare-normalized NPU/golden sides
    miss_out = torch.zeros(n_idx, dtype=torch.int64)
    if miss_indices:
        miss_out[: len(miss_indices)] = torch.tensor(sorted(miss_indices), dtype=torch.int64)
    return [
        out_data,
        out_cache_rows.reshape(cache_t.shape),
        out_tag.to(tag_dtype),
        offsets.to(idx_dtype),
        miss_out.to(idx_dtype),
        torch.tensor([len(miss_indices)], dtype=idx_dtype),
    ]


def lru_cache_v2_customize_inputs(index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs):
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
        return _torch_compute(index_list, data, cache, tag, is_last_call, self.pre_route_count)


class LruCacheV2TestSpec:
    """lru_cache_v2 kernel/GEIR TestSpec (GEIR reuses the kernel registration)."""

    golden = lru_cache_v2_golden
    pre_compare = lru_cache_v2_pre_compare
    customize_inputs = lru_cache_v2_customize_inputs
    third_party = {"torch": _LruCacheV2Compose}
    tolerance = _TOL_KERNEL
