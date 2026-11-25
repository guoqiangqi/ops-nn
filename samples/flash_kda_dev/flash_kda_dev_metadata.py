# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Cost-aware AICPU metadata producer for FlashKDA."""
__all__ = ['HEADER_TEMPLATE', 'HEADER_CHUNK_TASK_NUM', 'TEMPLATE_AUTO', 'TEMPLATE_STAGED', 'TEMPLATE_PERSISTENT', 'TEMPLATE_WARPED', 'WARPED_GROUP_CHUNKS', 'WARPED_SEQUENCE_LENGTH', 'WARPED_WORDS', 'WARPED_PRODUCER_CORES', 'WARPED_VALUE_SPLITS', 'CHUNK_TASK_WORDS', 'CHUNK_TASK_BATCH', 'CHUNK_TASK_STORAGE_BATCH', 'CHUNK_TASK_TOKEN_START', 'CHUNK_TASK_LENGTH', 'CHUNK_TASK_VALUE_HEAD', 'CHUNK_TASK_NEXT', 'ABI_VERSION', 'FlashKDAMetadataArgs', 'HEADER_CORE_NUM', 'HEADER_STAGE12_ROUND_NUM', 'HEADER_STATUS', 'HEADER_WORDS', 'MAGIC', 'MAX_AIC_CORES', 'STATUS_BAD_CORE_NUM', 'STATUS_BAD_CU_START', 'STATUS_BAD_FLAGS', 'STATUS_BAD_LENGTH', 'STATUS_BAD_METADATA_CAPACITY', 'STATUS_BAD_PACKED_END', 'STATUS_BAD_PADDED_LENGTH', 'STATUS_BAD_SHAPE', 'STATUS_BAD_WORKSPACE_SLOTS', 'STATUS_OK', 'WORKSPACE_SLOTS', 'clear_metadata_caches', 'decode_metadata', 'flash_kda_dev_metadata', 'flash_kda_dev_metadata_kernel', 'metadata_capacity_upper_bound', 'round_record_words']
import os
import tempfile
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional
from cannbotdsl import get_platform_info
from cannbotdsl.aicpu import I32, I64, U32, gm_in, gm_out, aicpu_kernel, current_raw_stream
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel
import torch
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
MAGIC = 1262764338
ABI_VERSION = 5
MAX_AIC_CORES = 64
MAX_LAUNCH_CORES = 32
FOCUS_HEADS = 12
PIPELINED_LENGTH = 16384
PIPELINED_GROUP_CHUNKS = 32
PIPELINED_PRODUCER_CORES = 20
PIPELINED_WINDOW_CHUNKS = 4
WORKSPACE_SLOTS = 861
CHUNK_SIZE = 64
ROUND_FIXED_WORDS = 5 + MAX_AIC_CORES * 4
ROUND_WORDS_PER_BATCH = 9
HEADER_MAGIC = 0
HEADER_ABI_VERSION = 1
HEADER_STATUS = 2
HEADER_CORE_NUM = 3
HEADER_STAGE12_ROUND_NUM = 4
# Persistent reserves the round-count slot for an optional task-plan offset.
PERSISTENT_PLAN_OFFSET = HEADER_STAGE12_ROUND_NUM
PERSISTENT_NORMAL = 0
PERSISTENT_ONE_STATE = 1
PERSISTENT_TWO_STATES = 2
PERSISTENT_VALUE_SLICED = 3
PERSISTENT_MQK = 4
PERSISTENT_DISTRIBUTED_TAIL = 5
PERSISTENT_WAVES = 6
PERSISTENT_GROUP_WORDS = 5
HEADER_BATCH = 5
HEADER_VALUE_HEADS = 6
HEADER_HAS_CU = 7
HEADER_WORKSPACE_SLOTS = 8
HEADER_TEMPLATE = 9
HEADER_CHUNK_TASK_NUM = 10
HEADER_WORDS = 11
TEMPLATE_AUTO = 0
TEMPLATE_STAGED = 1
TEMPLATE_PERSISTENT = 2
TEMPLATE_WARPED = 3
WARPED_GROUP_CHUNKS = HEADER_WORDS
WARPED_SEQUENCE_LENGTH = HEADER_WORDS + 1
WARPED_PRODUCER_CORES = HEADER_WORDS + 2
WARPED_VALUE_SPLITS = HEADER_WORDS + 3
WARPED_WORDS = HEADER_WORDS + 4
WARPED_STREAM_WORDS = 6
CHUNK_TASK_WORDS = 6
CHUNK_TASK_BATCH = 0
CHUNK_TASK_STORAGE_BATCH = 1
CHUNK_TASK_TOKEN_START = 2
CHUNK_TASK_LENGTH = 3
CHUNK_TASK_VALUE_HEAD = 4
CHUNK_TASK_NEXT = 5
STATUS_OK = 0
STATUS_BAD_CORE_NUM = 1
STATUS_BAD_WORKSPACE_SLOTS = 2
STATUS_BAD_FLAGS = 3
STATUS_BAD_SHAPE = 4
STATUS_BAD_CU_START = 5
STATUS_BAD_LENGTH = 6
STATUS_BAD_PADDED_LENGTH = 7
STATUS_BAD_PACKED_END = 8
STATUS_BAD_METADATA_CAPACITY = 9
MAX_ACTIVE_BATCHES = WORKSPACE_SLOTS
MAX_STAGE1_TASKS = WORKSPACE_SLOTS
MAX_STAGE2_TASKS = WORKSPACE_SLOTS * 8

def _interpolate_stage1_task_cost(valid_row_num, left_row_num, left_cost, right_row_num, right_cost):
    row_span = right_row_num - left_row_num
    numerator = left_cost * row_span + (valid_row_num - left_row_num) * (right_cost - left_cost)
    denominator = row_span * 1000
    return (numerator + denominator // 2) // denominator

def _stage1_task_cost(valid_row_num):
    cost = 0
    if valid_row_num > 0:
        if valid_row_num <= 16:
            cost = _interpolate_stage1_task_cost(valid_row_num, 1, 4892380, 16, 4920438)
        elif valid_row_num <= 32:
            cost = _interpolate_stage1_task_cost(valid_row_num, 16, 4920438, 32, 4970718)
        elif valid_row_num <= 48:
            cost = _interpolate_stage1_task_cost(valid_row_num, 32, 4970718, 48, 4992347)
        elif valid_row_num <= 63:
            cost = _interpolate_stage1_task_cost(valid_row_num, 48, 4992347, 63, 4952972)
        else:
            cost = 4930
    return cost

def _stage2_task_cost(candidate_idx, chunk_num):
    item_init = 352
    chunk_cost = 1839
    if candidate_idx == 1:
        item_init = 133
        chunk_cost = 1186
    elif candidate_idx == 2:
        item_init = 19
        chunk_cost = 884
    elif candidate_idx == 3:
        item_init = 65
        chunk_cost = 729
    return item_init + chunk_num * chunk_cost

def round_record_words(active_batch_num: int) -> int:
    """Return the words in one variable record."""
    active_batch_num = int(active_batch_num)
    if active_batch_num <= 0:
        raise ValueError('active_batch_num must be positive')
    return ROUND_FIXED_WORDS + ROUND_WORDS_PER_BATCH * active_batch_num

def metadata_capacity_upper_bound(batch: int, storage_length: int, *, is_packed: bool, value_heads: int=WORKSPACE_SLOTS) -> int:
    """Return a safe capacity for every legal round decomposition."""
    batch = int(batch)
    storage_length = int(storage_length)
    if batch <= 0:
        raise ValueError('batch must be positive')
    if storage_length <= 0:
        raise ValueError('storage_length must be positive')
    storage_chunk_num = (storage_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    if is_packed:
        chunk_entries = storage_chunk_num + batch - 1
    else:
        chunk_entries = batch * storage_chunk_num
    if not 1 <= int(value_heads) <= WORKSPACE_SLOTS:
        raise ValueError('value_heads must be in [1, 861]')
    group_capacity = HEADER_WORDS + 1 + (1 + ROUND_FIXED_WORDS + ROUND_WORDS_PER_BATCH) * chunk_entries
    chunk_capacity = HEADER_WORDS + MAX_AIC_CORES + CHUNK_TASK_WORDS * batch * int(value_heads) + batch
    return max(group_capacity, chunk_capacity)

class FlashKDAMetadataArgs:
    cu_seqlens: gm_in(I32)
    route_coefficients: gm_in(I64)
    calibration_enabled: U32
    layout_kind: U32
    metadata: gm_out(U32)
    metadata_word_capacity: U32
    batch: U32
    physical_batches: U32
    storage_length: U32
    value_heads: U32
    query_heads: U32
    has_cu: U32
    is_packed: U32
    core_num: U32
    workspace_slots: U32
    template_kind: U32

def _select_group_num(remaining_chunk_num, active_batch_num, value_heads, workspace_slots):
    max_remaining_chunk_num = 0
    for active_idx in range(0, active_batch_num):
        if remaining_chunk_num[active_idx] > max_remaining_chunk_num:
            max_remaining_chunk_num = remaining_chunk_num[active_idx]
    selected_group_num = 1
    lower_group_num = 1
    upper_group_num = max_remaining_chunk_num
    if upper_group_num > 512:
        upper_group_num = 512
    workspace_group_limit = workspace_slots // value_heads
    if upper_group_num > workspace_group_limit:
        upper_group_num = workspace_group_limit
    while lower_group_num <= upper_group_num:
        candidate_group_num = (lower_group_num + upper_group_num) // 2
        slot_num = 0
        for active_idx in range(0, active_batch_num):
            current_chunk_num = remaining_chunk_num[active_idx]
            if current_chunk_num > candidate_group_num:
                current_chunk_num = candidate_group_num
            slot_num += value_heads * current_chunk_num
        if slot_num <= workspace_slots:
            selected_group_num = candidate_group_num
            lower_group_num = candidate_group_num + 1
        else:
            upper_group_num = candidate_group_num - 1
    return selected_group_num

def _partition_costs(task_costs, task_num, core_num, core_ranges, core_costs):
    for core_idx in range(0, MAX_AIC_CORES):
        core_ranges[core_idx * 2] = 0
        core_ranges[core_idx * 2 + 1] = 0
        core_costs[core_idx] = 0
    if task_num > 0:
        active_core_num = task_num
        if active_core_num > core_num:
            active_core_num = core_num
        remaining_cost = 0
        for task_idx in range(0, task_num):
            remaining_cost += task_costs[task_idx]
        start = 0
        for core_idx in range(0, active_core_num):
            remaining_core_num = active_core_num - core_idx
            if remaining_core_num == 1:
                end = task_num
            else:
                max_end = task_num - (remaining_core_num - 1)
                end = start + 1
                segment_cost = task_costs[start]
                while end < max_end:
                    next_cost = segment_cost + task_costs[end]
                    next_error = abs(next_cost * remaining_core_num - remaining_cost)
                    current_error = abs(segment_cost * remaining_core_num - remaining_cost)
                    if next_error <= current_error:
                        segment_cost = next_cost
                        end += 1
                    else:
                        break
            segment_cost = 0
            for task_idx in range(start, end):
                segment_cost += task_costs[task_idx]
            core_ranges[core_idx * 2] = start
            core_ranges[core_idx * 2 + 1] = end
            core_costs[core_idx] = segment_cost
            remaining_cost -= segment_cost
            start = end

def _chunk_batch_precedes(cu_seqlens, left_batch, right_batch):
    left_length = cu_seqlens[left_batch + 1] - cu_seqlens[left_batch]
    right_length = cu_seqlens[right_batch + 1] - cu_seqlens[right_batch]
    left_chunks = (left_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    right_chunks = (right_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    precedes = 0
    if left_chunks > right_chunks:
        precedes = 1
    elif left_chunks == right_chunks and left_batch < right_batch:
        precedes = 1
    return precedes

def _chunk_heap_sift_down(cu_seqlens, metadata, heap_base, heap_num, root_idx):
    while root_idx * 2 + 1 < heap_num:
        child_idx = root_idx * 2 + 1
        if child_idx + 1 < heap_num:
            if _chunk_batch_precedes(cu_seqlens, metadata[heap_base + child_idx + 1], metadata[heap_base + child_idx]) == 1:
                child_idx += 1
        root_batch = metadata[heap_base + root_idx]
        child_batch = metadata[heap_base + child_idx]
        if _chunk_batch_precedes(cu_seqlens, child_batch, root_batch) == 0:
            break
        metadata[heap_base + root_idx] = child_batch
        metadata[heap_base + child_idx] = root_batch
        root_idx = child_idx

def _route_add_cost(time, cost, quantity):
    if time < 0 or cost < 0 or quantity < 0:
        return -1
    if quantity > 0 and cost > (9223372036854775807 - time) // quantity:
        return -1
    return time + cost * quantity

def _route_rounds(schedule_args, max_group, remaining_chunks):
    rounds = 0
    batch_start = 0
    batches_per_set = schedule_args.workspace_slots // schedule_args.value_heads
    while batch_start < schedule_args.batch:
        batch_count = min(batches_per_set, schedule_args.batch - batch_start)
        longest = 0
        for local_batch in range(batch_count):
            batch = batch_start + local_batch
            length = schedule_args.storage_length
            if schedule_args.has_cu == 1:
                length = schedule_args.cu_seqlens[batch + 1] - schedule_args.cu_seqlens[batch]
            chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
            remaining_chunks[local_batch] = chunks
            longest = max(longest, chunks)
        while longest > 0:
            low = 1
            high = min(max_group, min(longest, batches_per_set))
            while low < high:
                middle = (low + high + 1) // 2
                chunk_count = 0
                for local_batch in range(batch_count):
                    chunk_count += min(remaining_chunks[local_batch], middle)
                if chunk_count <= schedule_args.workspace_slots // schedule_args.value_heads:
                    low = middle
                else:
                    high = middle - 1
            longest = 0
            for local_batch in range(batch_count):
                chunks = max(0, remaining_chunks[local_batch] - low)
                remaining_chunks[local_batch] = chunks
                longest = max(longest, chunks)
            rounds += 1
        batch_start += batch_count
    return rounds

def _route_persistent_loads(schedule_args, uniform_chunks, core_chunks, core_rows, core_jobs, metrics):
    task_count = schedule_args.batch * schedule_args.value_heads
    heap_base = HEADER_WORDS + MAX_AIC_CORES + CHUNK_TASK_WORDS * task_count
    if heap_base + schedule_args.batch > schedule_args.metadata_word_capacity:
        return -1
    heap_count = schedule_args.batch
    if uniform_chunks == 0:
        for batch in range(schedule_args.batch):
            schedule_args.metadata[heap_base + batch] = batch
        root = heap_count // 2
        while root > 0:
            root -= 1
            _chunk_heap_sift_down(schedule_args.cu_seqlens, schedule_args.metadata, heap_base, heap_count, root)
    peak = 0
    for scheduled_batch in range(schedule_args.batch):
        batch = scheduled_batch
        if uniform_chunks == 0:
            batch = schedule_args.metadata[heap_base]
            heap_count -= 1
            if heap_count > 0:
                schedule_args.metadata[heap_base] = schedule_args.metadata[heap_base + heap_count]
                _chunk_heap_sift_down(schedule_args.cu_seqlens, schedule_args.metadata, heap_base, heap_count, 0)
        length = schedule_args.storage_length
        if schedule_args.has_cu == 1:
            length = schedule_args.cu_seqlens[batch + 1] - schedule_args.cu_seqlens[batch]
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        metrics[0] = max(metrics[0], chunks)
        for head in range(schedule_args.value_heads):
            if scheduled_batch * schedule_args.value_heads + head == schedule_args.core_num:
                metrics[1] = chunks
            selected_core = 0
            for core in range(1, schedule_args.core_num):
                if core_chunks[core] < core_chunks[selected_core]:
                    selected_core = core
            core_chunks[selected_core] += chunks
            core_rows[selected_core] += length
            core_jobs[selected_core] += 1
            peak = max(peak, core_chunks[selected_core])
    return peak

def _estimate_warped_time(schedule_args, group_chunks, producer_cores, value_splits):
    consumer_cores = schedule_args.core_num - producer_cores
    if group_chunks < 1 or producer_cores < 1 or consumer_cores < 1:
        return -1
    base = 64 + schedule_args.layout_kind * 8
    if schedule_args.route_coefficients[base + 7] != 9:
        return -1
    for index in range(7):
        if schedule_args.route_coefficients[base + index] < 0:
            return -1
    head_count = schedule_args.batch * schedule_args.value_heads
    chunks = (schedule_args.storage_length - 1) // CHUNK_SIZE + 1
    rounds = (chunks - 1) // group_chunks + 1
    tail_chunks = chunks - (rounds - 1) * group_chunks
    consumer_items = (head_count * value_splits - 1) // consumer_cores + 1
    query_cost = _route_add_cost(0, schedule_args.route_coefficients[base + 3], schedule_args.query_heads)
    if query_cost < 0:
        return -1
    producer_task = _route_add_cost(schedule_args.route_coefficients[base + 2], query_cost // schedule_args.value_heads, 1)
    consumer_chunk = _route_add_cost(schedule_args.route_coefficients[base + 5], schedule_args.route_coefficients[base + 6], 4 // value_splits)
    if producer_task < 0 or consumer_chunk < 0:
        return -1
    producer = _route_add_cost(schedule_args.route_coefficients[base + 1], producer_task, (head_count * group_chunks - 1) // producer_cores + 1)
    consumer = _route_add_cost(schedule_args.route_coefficients[base + 4], consumer_chunk, group_chunks)
    if producer < 0 or consumer < 0:
        return -1
    consumer = _route_add_cost(0, consumer, consumer_items)
    if consumer < 0:
        return -1
    time = _route_add_cost(schedule_args.route_coefficients[base], producer, 1)
    if rounds == 1:
        time = _route_add_cost(time, consumer, 1)
    else:
        producer_tail = _route_add_cost(schedule_args.route_coefficients[base + 1], producer_task, (head_count * tail_chunks - 1) // producer_cores + 1)
        consumer_tail = _route_add_cost(schedule_args.route_coefficients[base + 4], consumer_chunk, tail_chunks)
        if producer_tail < 0 or consumer_tail < 0:
            return -1
        consumer_tail = _route_add_cost(0, consumer_tail, consumer_items)
        if consumer_tail < 0:
            return -1
        time = _route_add_cost(time, max(producer, consumer), rounds - 2)
        time = _route_add_cost(time, max(producer_tail, consumer), 1)
        time = _route_add_cost(time, consumer_tail, 1)
    return _route_add_cost(0, time, CHUNK_SIZE)

def _continuous_mha_fits(a):
    heads = a.value_heads
    return (a.query_heads == heads and FOCUS_HEADS // 2 <= heads and heads <= FOCUS_HEADS
            and FOCUS_HEADS % heads == 0 and a.core_num >= 2 * heads)


def _select_route_from_model(schedule_args, staged_peak, total_chunks, total_rows, query_rows,
                             persistent_peak, core_rows, max_group, remaining_chunks, warped_time,
                             uniform_warped, persistent_ratio):
    if staged_peak < 1 or total_chunks < 1 or total_rows < 1 or (query_rows < 1) or (persistent_peak < 1):
        return TEMPLATE_STAGED
    parallel_chunks = (total_chunks - 1) // schedule_args.core_num + 1
    head_count = schedule_args.batch * schedule_args.value_heads
    rounds = _route_rounds(schedule_args, max_group, remaining_chunks)
    if parallel_chunks > 144115188075855871 or staged_peak > 144115188075855871 or persistent_peak > 144115188075855871 or (rounds > 144115188075855871) or (head_count > 144115188075855871):
        return TEMPLATE_STAGED
    base = schedule_args.layout_kind * 16
    if uniform_warped != 0 and schedule_args.route_coefficients[base + 15] > 0:
        base += 32
    schema = schedule_args.route_coefficients[base + 13]
    if schema != 6 and schema != 7:
        return TEMPLATE_STAGED
    for index in range(13):
        if schedule_args.route_coefficients[base + index] < 0:
            return TEMPLATE_STAGED
    staged = 0
    for index in range(5):
        quantity = 64
        if index == 1:
            quantity = parallel_chunks * 64
        elif index == 2:
            quantity = staged_peak * 64
        elif index == 3:
            quantity = rounds * 64
        elif index == 4:
            quantity = query_rows
        staged = _route_add_cost(staged, schedule_args.route_coefficients[base + index], quantity)
        if staged < 0:
            return TEMPLATE_STAGED
    compute = _route_add_cost(0, schedule_args.route_coefficients[base + 5], parallel_chunks * 64)
    memory = _route_add_cost(0, schedule_args.route_coefficients[base + 6], total_rows)
    if compute < 0 or memory < 0:
        return TEMPLATE_STAGED
    staged = _route_add_cost(staged, max(compute, memory), 1)
    if staged < 0:
        return TEMPLATE_STAGED
    persistent = 0
    for index in range(7, 11):
        quantity = 64
        if index == 8:
            quantity = persistent_peak * 64
        elif index == 9:
            quantity = head_count * 64
        elif index == 10:
            quantity = query_rows
        persistent = _route_add_cost(persistent, schedule_args.route_coefficients[base + index], quantity)
        if persistent < 0:
            return TEMPLATE_STAGED
    previous_rows = 0
    for phase in range(schedule_args.core_num):
        next_rows = 0
        active_cores = 0
        for core in range(schedule_args.core_num):
            rows = core_rows[core]
            if rows > previous_rows:
                active_cores += 1
                if next_rows == 0 or rows < next_rows:
                    next_rows = rows
        if next_rows == 0:
            break
        memory = _route_add_cost(0, schedule_args.route_coefficients[base + 12], active_cores)
        if memory < 0:
            return TEMPLATE_STAGED
        cost = max(schedule_args.route_coefficients[base + 11], memory)
        persistent = _route_add_cost(persistent, cost, next_rows - previous_rows)
        if persistent < 0:
            return TEMPLATE_STAGED
        previous_rows = next_rows
    # Preserve the device-calibrated common cost scale, adjusting for the
    # planned graph only where it can be compared against the plain critical path.
    normal_time = persistent
    persistent = _route_add_cost(0, normal_time // 1000000, persistent_ratio)
    if persistent < 0:
        return TEMPLATE_STAGED
    persistent += (normal_time % 1000000) * persistent_ratio // 1000000
    margin = schedule_args.route_coefficients[base + 14]
    if margin < 0 or margin >= 1000000:
        return TEMPLATE_STAGED
    required_gain = staged // 1000000 * margin + staged % 1000000 * margin // 1000000
    selected_template = TEMPLATE_STAGED
    selected_time = staged
    if persistent < staged - required_gain:
        selected_template = TEMPLATE_PERSISTENT
        selected_time = persistent
    warped_margin = schedule_args.route_coefficients[base + 15] - 1
    if warped_time >= 0 and warped_margin >= 0 and (warped_margin < 1000000):
        warped = warped_time
        if (selected_template == TEMPLATE_STAGED and schedule_args.batch == 1
                and _continuous_mha_fits(schedule_args)
                and schedule_args.storage_length >= CHUNK_SIZE * PIPELINED_GROUP_CHUNKS):
            # The continuous 32-chunk pipeline overlaps the legacy window drain.
            warped = warped // 100 * 84 + warped % 100 * 84 // 100
        required_gain = selected_time // 1000000 * warped_margin
        required_gain += selected_time % 1000000 * warped_margin // 1000000
        if warped >= 0 and warped < selected_time - required_gain:
            selected_template = TEMPLATE_WARPED
    return selected_template

def _warped_cost_bound(a, heads, chunks, largest_group, producers, consumers, splits):
    base = 64 + a.layout_kind * 8
    if a.route_coefficients[base + 7] != 9:
        return -1
    for i in range(7):
        if a.route_coefficients[base + i] < 0:
            return -1
    rounds = (chunks - 1) // largest_group + 1
    tasks = (heads * chunks - 1) // producers + 1
    items = (heads * splits - 1) // consumers + 1
    query = _route_add_cost(0, a.route_coefficients[base + 3], a.query_heads)
    if query < 0:
        return -1
    producer_task = _route_add_cost(a.route_coefficients[base + 2], query // a.value_heads, 1)
    consumer_chunk = _route_add_cost(a.route_coefficients[base + 5], a.route_coefficients[base + 6], 4 // splits)
    producer = _route_add_cost(0, a.route_coefficients[base + 1], rounds)
    producer = _route_add_cost(producer, producer_task, tasks)
    consumer = _route_add_cost(0, a.route_coefficients[base + 4], rounds)
    consumer = _route_add_cost(consumer, consumer_chunk, chunks)
    consumer = _route_add_cost(0, consumer, items)
    if producer < 0 or consumer < 0:
        return -1
    # All groups must execute on each side even with perfect overlap.
    bound = _route_add_cost(a.route_coefficients[base], max(producer, consumer), 1)
    return _route_add_cost(0, bound, CHUNK_SIZE)


def _make_warped_plan(schedule_args, uniform_storage, plan):
    cores = schedule_args.core_num
    if uniform_storage == 0 or cores < 2 or cores > MAX_AIC_CORES:
        return -1
    if schedule_args.storage_length > 2147483647:
        return -1
    if schedule_args.value_heads < 1 or schedule_args.batch > 384 // schedule_args.value_heads:
        return -1
    heads = schedule_args.batch * schedule_args.value_heads
    chunks = (schedule_args.storage_length - 1) // CHUNK_SIZE + 1
    best_time = -1
    # No DV configuration can provide work for more than four consumers per head.
    min_producers = max(1, cores - 4 * heads)
    bounds = zeros(I64, 3)
    for producers in range(min_producers, cores):
        consumers = cores - producers
        window_slots = schedule_args.workspace_slots // (2 * producers) * producers
        largest_group = min(chunks, window_slots // heads)
        if largest_group < 1:
            continue
        for split_choice in range(3):
            splits = 1 << split_choice
            bounds[split_choice] = -1
            if consumers <= heads * splits:
                bounds[split_choice] = _warped_cost_bound(
                    schedule_args, heads, chunks, largest_group, producers, consumers, splits,
                )
        for group in range(1, largest_group + 1):
            for split_choice in range(3):
                bound = bounds[split_choice]
                if bound >= 0 and (best_time < 0 or bound < best_time):
                    splits = 1 << split_choice
                    time = _estimate_warped_time(schedule_args, group, producers, splits)
                    if time >= 0 and (best_time < 0 or time < best_time):
                        best_time = time
                        plan[0] = group
                        plan[1] = producers
                        plan[2] = splits
    return best_time

def _continuous_head_capacity(cores, producers, workspace_slots):
    return min(cores - producers, workspace_slots // (2 * PIPELINED_GROUP_CHUNKS))


def _make_continuous_warped_plan(schedule_args, plan):
    cores = schedule_args.core_num
    if schedule_args.calibration_enabled != 1 or cores < 2 or cores > MAX_AIC_CORES:
        return -1
    heads = schedule_args.value_heads
    keys = schedule_args.query_heads
    if heads < 1 or keys < 1 or heads % keys != 0:
        return -1
    if schedule_args.storage_length < 1 or schedule_args.storage_length > 2147483647:
        return -1
    base = 64 + schedule_args.layout_kind * 8
    if schedule_args.route_coefficients[base + 7] != 9:
        return -1
    for index in range(7):
        if schedule_args.route_coefficients[base + index] < 0:
            return -1
    best = -1
    # Short records can coalesce into one wave with one workspace group per consumer.
    min_producers = max(1, cores - schedule_args.workspace_slots // PIPELINED_GROUP_CHUNKS)
    for producers in range(min_producers, cores):
        capacity = _continuous_head_capacity(cores, producers, schedule_args.workspace_slots)
        if capacity > 0:
            time = _ragged_warped_plan_cost(schedule_args, base, producers, capacity)
            if time >= 0 and (best < 0 or time <= best):
                best = time
                plan[0] = PIPELINED_GROUP_CHUNKS
                plan[1] = producers
                plan[2] = 0
    return best


def _ragged_warped_plan_cost(schedule_args, base, producers, head_capacity):
    heads = schedule_args.value_heads
    keys = schedule_args.query_heads
    consumers = schedule_args.core_num - producers
    total = 0
    per_key = heads // keys
    for batch in range(schedule_args.batch):
        length = schedule_args.storage_length
        if schedule_args.has_cu == 1:
            length = schedule_args.cu_seqlens[batch + 1] - schedule_args.cu_seqlens[batch]
        chunks = (length - 1) // CHUNK_SIZE + 1
        head = 0
        while head < heads:
            count = min(head_capacity, heads - head)
            if per_key <= head_capacity:
                count = min(head_capacity // per_key * per_key, heads - head)
            else:
                count = min(count, per_key - head % per_key)
            splits = 1
            if 4 * count <= consumers:
                splits = 4
            elif 2 * count <= consumers:
                splits = 2
            producer = _route_add_cost(schedule_args.route_coefficients[base + 1], schedule_args.route_coefficients[base + 2], (count * chunks - 1) // producers + 1)
            query = _route_add_cost(0, schedule_args.route_coefficients[base + 3], ((count - 1) // per_key + 1) * chunks)
            if producer < 0 or query < 0:
                return -1
            producer = _route_add_cost(producer, query // producers, 1)
            consumer_chunk = _route_add_cost(schedule_args.route_coefficients[base + 5], schedule_args.route_coefficients[base + 6], 4 // splits)
            consumer = _route_add_cost(schedule_args.route_coefficients[base + 4], consumer_chunk, chunks)
            if producer < 0 or consumer < 0:
                return -1
            # Independent waves release old slots, clear flags and synchronize
            # before the following wave. Reuse the calibrated setup cost for
            # these handoffs as well as the first wave's launch cost.
            setup_phases = 1
            if total > 0:
                setup_phases = 4
            total = _route_add_cost(total, schedule_args.route_coefficients[base], setup_phases)
            # The first ready window and the last consume window cannot overlap.
            windows = (chunks + PIPELINED_WINDOW_CHUNKS - 1) // PIPELINED_WINDOW_CHUNKS
            total = _route_add_cost(total, max(producer, consumer), 1)
            total = _route_add_cost(total, min(producer, consumer) // windows, 1)
            if total < 0:
                return -1
            head += count
    return _route_add_cost(0, total, CHUNK_SIZE)


def _persistent_profile(batch, cores, packed, nq, nv):
    if nq != nv:
        return PERSISTENT_NORMAL
    task_num = batch * nv
    if task_num <= cores:
        if packed == 1 and cores == 32 and nq == 12 and batch == 2:
            return PERSISTENT_ONE_STATE
        return PERSISTENT_NORMAL
    # The distributed-tail image has a dedicated three-batch workspace protocol.
    if packed == 1 and cores == 32 and nq == 12 and batch == 3:
        return PERSISTENT_DISTRIBUTED_TAIL
    if packed == 1 and cores == 32 and nq == 12 and batch == 7:
        return PERSISTENT_VALUE_SLICED
    if nq == 96 or task_num > 2 * cores:
        return PERSISTENT_MQK
    if nv % 2 == 0:
        return PERSISTENT_TWO_STATES
    if 2 * (task_num - cores) <= cores:
        return PERSISTENT_WAVES
    return PERSISTENT_NORMAL


def _write_group(a, cursor, task, heads, stride, value_start, value_width):
    a.metadata[cursor] = task
    a.metadata[cursor + 1] = heads
    a.metadata[cursor + 2] = stride
    a.metadata[cursor + 3] = value_start
    a.metadata[cursor + 4] = value_width


def _persistent_core_cost(chunks, jobs):
    if jobs == 1:
        return 3180 * chunks + 18000
    return 3300 * chunks + 24000 * jobs


def _can_rank_persistent_profile(profile):
    return (profile == PERSISTENT_TWO_STATES or profile == PERSISTENT_VALUE_SLICED
            or profile == PERSISTENT_WAVES or profile == PERSISTENT_DISTRIBUTED_TAIL)


def _choose_persistent_profile(cores, task_num, profile, plain, longest, residual, uniform_chunks, workspace_slots, cost):
    cost[0] = plain
    chosen = PERSISTENT_NORMAL
    if profile == PERSISTENT_DISTRIBUTED_TAIL:
        remaining = task_num % cores
        if uniform_chunks != 0 and remaining > 0 and longest <= workspace_slots // remaining:
            tail = 73000 + 4250 * longest
            if tail < plain:
                cost[0] = tail
                chosen = PERSISTENT_DISTRIBUTED_TAIL
        return chosen
    if profile != PERSISTENT_WAVES:
        resident = 2 if profile == PERSISTENT_TWO_STATES else 3
        grouped = 2600 * longest * resident + 40000
        if grouped < cost[0]:
            cost[0] = grouped
            chosen = profile
    if ((profile == PERSISTENT_TWO_STATES or profile == PERSISTENT_WAVES)
            and task_num > cores and 2 * (task_num - cores) <= cores and residual > 0):
        waves = 73000 + 2750 * longest + 2500 * residual
        if 2 * residual <= longest and 100 * waves < 95 * cost[0]:
            cost[0] = waves
            chosen = PERSISTENT_WAVES
    return chosen


def _select_persistent_profile(a, base, task_num, loads, profile, uniform_chunks):
    if not _can_rank_persistent_profile(profile):
        return profile
    plain = 0
    for core in range(a.core_num):
        task = a.metadata[HEADER_WORDS + core]
        jobs = 0
        while task != 0:
            jobs += 1
            task = a.metadata[task + CHUNK_TASK_NEXT]
        plain = max(plain, _persistent_core_cost(loads[core], jobs))
    longest = (a.metadata[base + CHUNK_TASK_LENGTH] + CHUNK_SIZE - 1) // CHUNK_SIZE
    residual = 0
    if task_num > a.core_num:
        offset = base + a.core_num * CHUNK_TASK_WORDS
        residual = (a.metadata[offset + CHUNK_TASK_LENGTH] + CHUNK_SIZE - 1) // CHUNK_SIZE
    cost = zeros(I64, 1)
    return _choose_persistent_profile(a.core_num, task_num, profile, plain, longest, residual,
                                      uniform_chunks, a.workspace_slots, cost)


def _persistent_plan_ratio(a, loads, jobs, metrics, uniform_chunks):
    profile = _persistent_profile(a.batch, a.core_num, a.is_packed, a.query_heads, a.value_heads)
    if profile == PERSISTENT_DISTRIBUTED_TAIL or not _can_rank_persistent_profile(profile):
        return 1000000
    plain = 0
    for core in range(a.core_num):
        plain = max(plain, _persistent_core_cost(loads[core], jobs[core]))
    if plain < 1:
        return 1000000
    cost = zeros(I64, 1)
    _choose_persistent_profile(a.core_num, a.batch * a.value_heads, profile, plain,
                               metrics[0], metrics[1], uniform_chunks, a.workspace_slots, cost)
    scaled = _route_add_cost(0, cost[0], 1000000)
    if scaled < 0:
        return 1000000
    return scaled // plain


def _write_persistent_waves(a, task_base, task_num, plan):
    a.metadata[plan] = PERSISTENT_WAVES
    cursor = plan + 1 + 2 * (a.core_num + 1)
    for wave in range(2):
        offsets = plan + 1 + wave * (a.core_num + 1)
        for core in range(a.core_num):
            a.metadata[offsets + core] = cursor
            if wave == 0:
                task = task_base + core * CHUNK_TASK_WORDS
                _write_group(a, cursor, task, 1, 1, 0, 128)
                cursor += PERSISTENT_GROUP_WORDS
            elif core < 2 * (task_num - a.core_num):
                task = task_base + (a.core_num + core // 2) * CHUNK_TASK_WORDS
                _write_group(a, cursor, task, 1, 1, core % 2 * 64, 64)
                cursor += PERSISTENT_GROUP_WORDS
        a.metadata[offsets + a.core_num] = cursor


def _write_persistent_plan(a, base, task_num, profile, plan):
    a.metadata[plan] = profile
    offsets = plan + 1
    cursor = offsets + a.core_num + 1
    for core in range(a.core_num):
        a.metadata[offsets + core] = cursor
        if profile == PERSISTENT_MQK and (a.value_heads != 12 or a.batch * 4 > a.core_num):
            task = a.metadata[HEADER_WORDS + core]
            while task != 0:
                batch = a.metadata[task + CHUNK_TASK_BATCH]
                head = a.metadata[task + CHUNK_TASK_VALUE_HEAD]
                heads = 1
                stride = a.core_num
                next_task = a.metadata[task + CHUNK_TASK_NEXT]
                if next_task != 0 and a.metadata[next_task + CHUNK_TASK_BATCH] == batch:
                    second = a.metadata[next_task + CHUNK_TASK_VALUE_HEAD]
                    stride = second - head
                    if stride > 0:
                        heads = 2
                        next_task = a.metadata[next_task + CHUNK_TASK_NEXT]
                        if (next_task != 0 and a.metadata[next_task + CHUNK_TASK_BATCH] == batch
                                and a.metadata[next_task + CHUNK_TASK_VALUE_HEAD] == second + stride):
                            heads = 3
                            next_task = a.metadata[next_task + CHUNK_TASK_NEXT]
                _write_group(a, cursor, task, heads, stride, 0, 128)
                cursor += PERSISTENT_GROUP_WORDS
                task = next_task
        else:
            heads = 3
            if profile == PERSISTENT_ONE_STATE:
                heads = 1
            elif profile == PERSISTENT_TWO_STATES:
                heads = 2
            head_index = core * heads
            value_start = 0
            value_width = 128
            if profile == PERSISTENT_VALUE_SLICED and core >= (a.batch - 1) * (a.value_heads // heads):
                slice_core = core - (a.batch - 1) * (a.value_heads // heads)
                head_index = (a.batch - 1) * a.value_heads + slice_core // 2 * heads
                value_start = slice_core % 2 * 64
                value_width = 64
            if head_index < task_num:
                _write_group(a, cursor, base + head_index * CHUNK_TASK_WORDS, heads, 1, value_start, value_width)
                cursor += PERSISTENT_GROUP_WORDS
    a.metadata[offsets + a.core_num] = cursor


@aicpu_kernel
def flash_kda_dev_metadata_kernel(a: FlashKDAMetadataArgs):
    remaining_chunk_num = zeros(I64, MAX_ACTIVE_BATCHES)
    route_core_costs = zeros(I64, MAX_AIC_CORES)
    route_lpt_costs = zeros(I64, MAX_AIC_CORES)
    route_valid_rows = zeros(I64, MAX_AIC_CORES)
    route_jobs = zeros(I64, MAX_AIC_CORES)
    route_persistent_metrics = zeros(I64, 2)
    if a.metadata_word_capacity < HEADER_WORDS:
        return STATUS_OK
    a.metadata[HEADER_MAGIC] = MAGIC
    a.metadata[HEADER_ABI_VERSION] = ABI_VERSION
    a.metadata[HEADER_STATUS] = STATUS_OK
    a.metadata[HEADER_CORE_NUM] = a.core_num
    a.metadata[HEADER_STAGE12_ROUND_NUM] = 0
    a.metadata[HEADER_BATCH] = a.batch
    a.metadata[HEADER_VALUE_HEADS] = a.value_heads
    a.metadata[HEADER_HAS_CU] = a.has_cu
    a.metadata[HEADER_WORKSPACE_SLOTS] = a.workspace_slots
    a.metadata[HEADER_TEMPLATE] = TEMPLATE_AUTO
    a.metadata[HEADER_CHUNK_TASK_NUM] = 0
    if a.metadata_word_capacity > HEADER_WORDS:
        a.metadata[HEADER_WORDS] = HEADER_WORDS + 1
    status = STATUS_OK
    if a.core_num < 1 or a.core_num > MAX_AIC_CORES:
        status = STATUS_BAD_CORE_NUM
    elif a.template_kind != TEMPLATE_AUTO and a.template_kind != TEMPLATE_STAGED and (a.template_kind != TEMPLATE_PERSISTENT) and (a.template_kind != TEMPLATE_WARPED):
        status = STATUS_BAD_FLAGS
    elif a.calibration_enabled != 0 and a.calibration_enabled != 1:
        status = STATUS_BAD_FLAGS
    elif a.layout_kind != 0 and a.layout_kind != 1:
        status = STATUS_BAD_FLAGS
    elif a.workspace_slots != WORKSPACE_SLOTS:
        status = STATUS_BAD_WORKSPACE_SLOTS
    elif not (a.has_cu == 0 or a.has_cu == 1):
        status = STATUS_BAD_FLAGS
    elif not (a.is_packed == 0 or a.is_packed == 1):
        status = STATUS_BAD_FLAGS
    elif a.is_packed == 1 and a.has_cu == 0:
        status = STATUS_BAD_FLAGS
    elif a.batch < 1 or a.storage_length < 1 or a.value_heads < 1:
        status = STATUS_BAD_SHAPE
    elif a.value_heads > a.workspace_slots:
        status = STATUS_BAD_SHAPE
    elif a.is_packed == 1 and a.physical_batches != 1:
        status = STATUS_BAD_SHAPE
    elif a.is_packed == 0 and a.physical_batches != a.batch:
        status = STATUS_BAD_SHAPE
    if status != STATUS_OK:
        a.metadata[HEADER_STATUS] = status
        return STATUS_OK
    if a.has_cu == 1:
        if a.cu_seqlens[0] != 0:
            a.metadata[HEADER_STATUS] = STATUS_BAD_CU_START
            return STATUS_OK
    uniform_chunk_num = 1
    uniform_storage = 1
    first_chunk_num = 0
    route_total_chunk_num = 0
    route_peak_chunk_num = 0
    route_total_rows = 0
    route_query_rows = 0
    evaluate_route = 0
    if a.template_kind == TEMPLATE_AUTO and a.calibration_enabled == 1:
        evaluate_route = 1
    for batch_idx in range(0, a.batch):
        valid_seq_len = a.storage_length
        if a.has_cu == 1:
            valid_seq_len = a.cu_seqlens[batch_idx + 1] - a.cu_seqlens[batch_idx]
        if valid_seq_len != a.storage_length:
            uniform_storage = 0
        if valid_seq_len <= 0:
            status = STATUS_BAD_LENGTH
        elif a.is_packed == 0 and valid_seq_len > a.storage_length:
            status = STATUS_BAD_PADDED_LENGTH
        else:
            current_chunk_num = (valid_seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
            if batch_idx == 0:
                first_chunk_num = current_chunk_num
            elif current_chunk_num != first_chunk_num:
                uniform_chunk_num = 0
            if evaluate_route == 1:
                if current_chunk_num > 9223372036854775807 // a.value_heads:
                    evaluate_route = 0
                else:
                    batch_chunk_num = a.value_heads * current_chunk_num
                    if route_total_chunk_num > 9223372036854775807 - batch_chunk_num:
                        evaluate_route = 0
                    else:
                        route_total_chunk_num += batch_chunk_num
                        route_total_rows = _route_add_cost(route_total_rows, a.value_heads, valid_seq_len)
                        route_query_rows = _route_add_cost(route_query_rows, a.query_heads, valid_seq_len)
                        if route_total_rows < 0 or route_query_rows < 0:
                            evaluate_route = 0
                        for value_head_idx in range(0, a.value_heads):
                            cyclic_core = (batch_idx * a.value_heads + value_head_idx) % a.core_num
                            route_core_costs[cyclic_core] += current_chunk_num
    if status == STATUS_OK and a.is_packed == 1:
        if a.cu_seqlens[a.batch] != a.storage_length:
            status = STATUS_BAD_PACKED_END
    if status != STATUS_OK:
        a.metadata[HEADER_STATUS] = status
        return STATUS_OK
    warped_plan = zeros(I64, 3)
    warped_time = -1
    ordinary_warped_time = -1
    uniform_warped = 0
    continuous_warped = False
    if a.template_kind == TEMPLATE_WARPED or evaluate_route == 1:
        ordinary_warped_time = _make_warped_plan(a, uniform_storage, warped_plan)
        warped_time = ordinary_warped_time
        if ordinary_warped_time >= 0:
            uniform_warped = 1
        continuous_plan = zeros(I64, 3)
        continuous_cost = _make_continuous_warped_plan(a, continuous_plan)
        if continuous_cost >= 0 and (warped_time < 0 or continuous_cost < warped_time):
            continuous_warped = True
            warped_time = continuous_cost
            warped_plan[0] = continuous_plan[0]
            warped_plan[1] = continuous_plan[1]
            warped_plan[2] = continuous_plan[2]
    warped_group_num = warped_plan[0]
    selected_template = a.template_kind
    if selected_template == TEMPLATE_AUTO:
        selected_template = TEMPLATE_STAGED
        if evaluate_route == 1:
            for core_idx in range(0, a.core_num):
                route_peak_chunk_num = max(route_peak_chunk_num, route_core_costs[core_idx])
            persistent_peak = _route_persistent_loads(a, uniform_chunk_num, route_lpt_costs,
                                                      route_valid_rows, route_jobs, route_persistent_metrics)
            persistent_ratio = _persistent_plan_ratio(a, route_lpt_costs, route_jobs, route_persistent_metrics, uniform_chunk_num)
            selected_template = _select_route_from_model(
                a, route_peak_chunk_num, route_total_chunk_num, route_total_rows, route_query_rows,
                persistent_peak, route_valid_rows, 512, remaining_chunk_num, warped_time,
                uniform_warped, persistent_ratio,
            )
            # The continuous path shares staged's score and state rounding.
            # Preserve the persistent selection when it wins the original
            # comparison. A ragged stream can otherwise change output bits.
            if selected_template == TEMPLATE_WARPED and continuous_warped:
                ordinary_template = _select_route_from_model(
                    a, route_peak_chunk_num, route_total_chunk_num, route_total_rows, route_query_rows,
                    persistent_peak, route_valid_rows, 512, remaining_chunk_num, ordinary_warped_time,
                    uniform_warped, persistent_ratio,
                )
                if ordinary_template == TEMPLATE_PERSISTENT:
                    selected_template = TEMPLATE_PERSISTENT
    if selected_template == TEMPLATE_WARPED and warped_group_num < 1:
        selected_template = TEMPLATE_STAGED
    a.metadata[HEADER_TEMPLATE] = selected_template
    if selected_template == TEMPLATE_WARPED:
        if a.metadata_word_capacity < WARPED_WORDS:
            a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
            return STATUS_OK
        a.metadata[WARPED_GROUP_CHUNKS] = warped_group_num
        a.metadata[WARPED_SEQUENCE_LENGTH] = a.storage_length
        a.metadata[WARPED_PRODUCER_CORES] = warped_plan[1]
        a.metadata[WARPED_VALUE_SPLITS] = warped_plan[2]
        if not continuous_warped:
            chunks = (a.storage_length - 1) // CHUNK_SIZE + 1
            a.metadata[HEADER_STAGE12_ROUND_NUM] = (chunks - 1) // warped_group_num + 1
            return STATUS_OK
        cursor = WARPED_WORDS
        stream_count = 0
        total_groups = 0
        per_key = a.value_heads // a.query_heads
        head_capacity = _continuous_head_capacity(a.core_num, warped_plan[1], a.workspace_slots)
        for batch in range(a.batch):
            storage_batch = batch
            token_start = 0
            length = a.storage_length
            if a.has_cu == 1:
                length = a.cu_seqlens[batch + 1] - a.cu_seqlens[batch]
                if a.is_packed == 1:
                    token_start = a.cu_seqlens[batch]
            if a.is_packed == 1:
                storage_batch = 0
            chunks = (length - 1) // CHUNK_SIZE + 1
            head = 0
            while head < a.value_heads:
                count = min(head_capacity, a.value_heads - head)
                if per_key <= head_capacity:
                    count = min(head_capacity // per_key * per_key, a.value_heads - head)
                else:
                    count = min(count, per_key - head % per_key)
                if cursor + WARPED_STREAM_WORDS > a.metadata_word_capacity:
                    a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
                    return STATUS_OK
                a.metadata[cursor] = batch
                a.metadata[cursor + 1] = storage_batch
                a.metadata[cursor + 2] = token_start
                a.metadata[cursor + 3] = length
                a.metadata[cursor + 4] = head
                a.metadata[cursor + 5] = count
                cursor += WARPED_STREAM_WORDS
                stream_count += 1
                total_groups += (chunks - 1) // warped_group_num + 1
                head += count
        a.metadata[HEADER_CHUNK_TASK_NUM] = stream_count
        a.metadata[HEADER_STAGE12_ROUND_NUM] = total_groups
        return STATUS_OK
    valid_seq_len_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)
    token_start_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)
    chunk_num_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)
    tail_row_num_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)
    active_local_batch_idx = zeros(I64, MAX_ACTIVE_BATCHES)
    chunk_num_per_group = zeros(I64, MAX_ACTIVE_BATCHES)
    stage1_task_costs = zeros(I64, MAX_STAGE1_TASKS)
    stage1_core_ranges = zeros(I64, MAX_AIC_CORES * 2)
    stage1_core_costs = zeros(I64, MAX_AIC_CORES)
    stage2_task_costs = zeros(I64, MAX_STAGE2_TASKS)
    candidate_stage2_core_ranges = zeros(I64, MAX_AIC_CORES * 2)
    candidate_stage2_core_costs = zeros(I64, MAX_AIC_CORES)
    selected_stage2_core_ranges = zeros(I64, MAX_AIC_CORES * 2)
    chunk_core_costs = zeros(I64, MAX_AIC_CORES)
    chunk_core_tails = zeros(I64, MAX_AIC_CORES)
    if selected_template == TEMPLATE_PERSISTENT:
        task_num = a.batch * a.value_heads
        task_base = HEADER_WORDS + MAX_AIC_CORES
        used_words = task_base + CHUNK_TASK_WORDS * task_num
        heap_base = used_words
        if used_words + a.batch > a.metadata_word_capacity:
            a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
            return STATUS_OK
        for core_idx in range(0, MAX_AIC_CORES):
            a.metadata[HEADER_WORDS + core_idx] = 0
        heap_num = a.batch
        if uniform_chunk_num == 0:
            for batch_idx in range(0, a.batch):
                a.metadata[heap_base + batch_idx] = batch_idx
            heap_root = a.batch // 2
            while heap_root > 0:
                heap_root -= 1
                _chunk_heap_sift_down(a.cu_seqlens, a.metadata, heap_base, heap_num, heap_root)
        task_cursor = task_base
        for scheduled_batch_idx in range(0, a.batch):
            batch_idx = scheduled_batch_idx
            if uniform_chunk_num == 0:
                batch_idx = a.metadata[heap_base]
                heap_num -= 1
                if heap_num > 0:
                    a.metadata[heap_base] = a.metadata[heap_base + heap_num]
                    _chunk_heap_sift_down(a.cu_seqlens, a.metadata, heap_base, heap_num, 0)
            storage_batch_idx = batch_idx
            token_start = 0
            valid_seq_len = a.storage_length
            if a.has_cu == 1:
                token_start = a.cu_seqlens[batch_idx]
                valid_seq_len = a.cu_seqlens[batch_idx + 1] - token_start
            if a.is_packed == 1:
                storage_batch_idx = 0
            else:
                token_start = 0
            chunk_num = (valid_seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
            for value_head_idx in range(0, a.value_heads):
                selected_core = 0
                for core_idx in range(1, a.core_num):
                    if chunk_core_costs[core_idx] < chunk_core_costs[selected_core]:
                        selected_core = core_idx
                a.metadata[task_cursor + CHUNK_TASK_BATCH] = batch_idx
                a.metadata[task_cursor + CHUNK_TASK_STORAGE_BATCH] = storage_batch_idx
                a.metadata[task_cursor + CHUNK_TASK_TOKEN_START] = token_start
                a.metadata[task_cursor + CHUNK_TASK_LENGTH] = valid_seq_len
                a.metadata[task_cursor + CHUNK_TASK_VALUE_HEAD] = value_head_idx
                a.metadata[task_cursor + CHUNK_TASK_NEXT] = 0
                previous_task = chunk_core_tails[selected_core]
                if previous_task == 0:
                    a.metadata[HEADER_WORDS + selected_core] = task_cursor
                else:
                    a.metadata[previous_task + CHUNK_TASK_NEXT] = task_cursor
                chunk_core_tails[selected_core] = task_cursor
                chunk_core_costs[selected_core] += chunk_num
                task_cursor += CHUNK_TASK_WORDS
        a.metadata[HEADER_CHUNK_TASK_NUM] = task_num
        profile = _persistent_profile(a.batch, a.core_num, a.is_packed, a.query_heads, a.value_heads)
        profile = _select_persistent_profile(a, task_base, task_num, chunk_core_costs, profile, uniform_chunk_num)
        plan = used_words + a.batch
        if profile == PERSISTENT_WAVES:
            end = plan + 1 + 2 * (a.core_num + 1) + (2 * task_num - a.core_num) * PERSISTENT_GROUP_WORDS
            if end <= a.metadata_word_capacity:
                _write_persistent_waves(a, task_base, task_num, plan)
                a.metadata[PERSISTENT_PLAN_OFFSET] = -plan
        elif profile == PERSISTENT_DISTRIBUTED_TAIL:
            if plan < a.metadata_word_capacity:
                a.metadata[plan] = PERSISTENT_DISTRIBUTED_TAIL
                a.metadata[PERSISTENT_PLAN_OFFSET] = plan
        elif PERSISTENT_NORMAL < profile and profile < PERSISTENT_DISTRIBUTED_TAIL:
            end = plan + a.core_num + 2 + PERSISTENT_GROUP_WORDS * max(task_num, a.core_num)
            if end <= a.metadata_word_capacity:
                _write_persistent_plan(a, task_base, task_num, profile, plan)
                a.metadata[PERSISTENT_PLAN_OFFSET] = plan
        return STATUS_OK
    batch_num_per_set = a.workspace_slots // a.value_heads
    stage12_round_num = 0
    total_active_batch_entries = 0
    batch_start = 0
    while batch_start < a.batch:
        batch_num_in_set = a.batch - batch_start
        if batch_num_in_set > batch_num_per_set:
            batch_num_in_set = batch_num_per_set
        for local_batch_idx in range(0, batch_num_in_set):
            batch_idx = batch_start + local_batch_idx
            token_start = 0
            valid_seq_len = a.storage_length
            if a.has_cu == 1:
                token_start = a.cu_seqlens[batch_idx]
                token_end = a.cu_seqlens[batch_idx + 1]
                valid_seq_len = token_end - token_start
            valid_seq_len_by_batch[local_batch_idx] = valid_seq_len
            token_start_by_batch[local_batch_idx] = token_start
            if valid_seq_len <= 0:
                status = STATUS_BAD_LENGTH
                chunk_num_by_batch[local_batch_idx] = 0
                tail_row_num_by_batch[local_batch_idx] = 0
            elif a.is_packed == 0 and valid_seq_len > a.storage_length:
                status = STATUS_BAD_PADDED_LENGTH
                chunk_num_by_batch[local_batch_idx] = 0
                tail_row_num_by_batch[local_batch_idx] = 0
            else:
                chunk_num_by_batch[local_batch_idx] = (valid_seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
                tail_row_num_by_batch[local_batch_idx] = (valid_seq_len - 1) % CHUNK_SIZE + 1
        chunk_start = 0
        while True:
            active_batch_num = 0
            for local_batch_idx in range(0, batch_num_in_set):
                if chunk_num_by_batch[local_batch_idx] > chunk_start:
                    active_local_batch_idx[active_batch_num] = local_batch_idx
                    remaining_chunk_num[active_batch_num] = chunk_num_by_batch[local_batch_idx] - chunk_start
                    active_batch_num += 1
            if active_batch_num == 0:
                break
            group_num = _select_group_num(remaining_chunk_num, active_batch_num, a.value_heads, a.workspace_slots)
            stage12_round_num += 1
            total_active_batch_entries += active_batch_num
            chunk_start += group_num
        batch_start += batch_num_in_set
    if status == STATUS_OK and a.is_packed == 1:
        if a.cu_seqlens[a.batch] != a.storage_length:
            status = STATUS_BAD_PACKED_END
    if status != STATUS_OK:
        a.metadata[HEADER_STATUS] = status
        return STATUS_OK
    record_begin = HEADER_WORDS + stage12_round_num + 1
    used_words = record_begin + ROUND_FIXED_WORDS * stage12_round_num + ROUND_WORDS_PER_BATCH * total_active_batch_entries
    if used_words > a.metadata_word_capacity:
        a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
        return STATUS_OK
    a.metadata[HEADER_STAGE12_ROUND_NUM] = stage12_round_num
    record_cursor = record_begin
    global_round_idx = 0
    batch_start = 0
    while batch_start < a.batch:
        batch_num_in_set = a.batch - batch_start
        if batch_num_in_set > batch_num_per_set:
            batch_num_in_set = batch_num_per_set
        for local_batch_idx in range(0, batch_num_in_set):
            batch_idx = batch_start + local_batch_idx
            token_start = 0
            valid_seq_len = a.storage_length
            if a.has_cu == 1:
                token_start = a.cu_seqlens[batch_idx]
                token_end = a.cu_seqlens[batch_idx + 1]
                valid_seq_len = token_end - token_start
            valid_seq_len_by_batch[local_batch_idx] = valid_seq_len
            token_start_by_batch[local_batch_idx] = token_start
            chunk_num_by_batch[local_batch_idx] = (valid_seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
            tail_row_num_by_batch[local_batch_idx] = (valid_seq_len - 1) % CHUNK_SIZE + 1
        chunk_start = 0
        while True:
            active_batch_num = 0
            for local_batch_idx in range(0, batch_num_in_set):
                if chunk_num_by_batch[local_batch_idx] > chunk_start:
                    active_local_batch_idx[active_batch_num] = local_batch_idx
                    remaining_chunk_num[active_batch_num] = chunk_num_by_batch[local_batch_idx] - chunk_start
                    active_batch_num += 1
            if active_batch_num == 0:
                break
            group_num = _select_group_num(remaining_chunk_num, active_batch_num, a.value_heads, a.workspace_slots)
            for active_idx in range(0, active_batch_num):
                current_chunk_num = remaining_chunk_num[active_idx]
                if current_chunk_num > group_num:
                    current_chunk_num = group_num
                chunk_num_per_group[active_idx] = current_chunk_num
            a.metadata[HEADER_WORDS + global_round_idx] = record_cursor
            cursor = record_cursor
            a.metadata[cursor] = global_round_idx
            a.metadata[cursor + 1] = active_batch_num
            cursor += 2
            for active_idx in range(0, active_batch_num):
                a.metadata[cursor + active_idx] = batch_start + active_local_batch_idx[active_idx]
            cursor += active_batch_num
            for active_idx in range(0, active_batch_num):
                logical_batch_idx = batch_start + active_local_batch_idx[active_idx]
                if a.is_packed == 1:
                    a.metadata[cursor + active_idx] = 0
                else:
                    a.metadata[cursor + active_idx] = logical_batch_idx
            cursor += active_batch_num
            for active_idx in range(0, active_batch_num):
                local_batch_idx = active_local_batch_idx[active_idx]
                if a.is_packed == 1:
                    a.metadata[cursor + active_idx] = token_start_by_batch[local_batch_idx]
                else:
                    a.metadata[cursor + active_idx] = 0
            cursor += active_batch_num
            for active_idx in range(0, active_batch_num):
                local_batch_idx = active_local_batch_idx[active_idx]
                a.metadata[cursor + active_idx] = valid_seq_len_by_batch[local_batch_idx]
            cursor += active_batch_num
            a.metadata[cursor] = group_num
            cursor += 1
            for active_idx in range(0, active_batch_num):
                a.metadata[cursor + active_idx] = chunk_start
            cursor += active_batch_num
            for active_idx in range(0, active_batch_num):
                a.metadata[cursor + active_idx] = chunk_num_per_group[active_idx]
            cursor += active_batch_num
            stage1_task_num = 0
            a.metadata[cursor] = 0
            for active_idx in range(0, active_batch_num):
                stage1_task_num += a.value_heads * chunk_num_per_group[active_idx]
                a.metadata[cursor + active_idx + 1] = stage1_task_num
            cursor += active_batch_num + 1
            stage1_task_idx = 0
            for active_idx in range(0, active_batch_num):
                local_batch_idx = active_local_batch_idx[active_idx]
                for _ in range(0, a.value_heads):
                    for local_chunk_idx in range(0, chunk_num_per_group[active_idx]):
                        global_chunk_idx = chunk_start + local_chunk_idx
                        stage1_cost = 4930
                        if global_chunk_idx + 1 == chunk_num_by_batch[local_batch_idx] and tail_row_num_by_batch[local_batch_idx] < CHUNK_SIZE:
                            stage1_cost = _stage1_task_cost(tail_row_num_by_batch[local_batch_idx])
                        stage1_task_costs[stage1_task_idx] = stage1_cost
                        stage1_task_idx += 1
            _partition_costs(stage1_task_costs, stage1_task_num, a.core_num, stage1_core_ranges, stage1_core_costs)
            for range_idx in range(0, MAX_AIC_CORES * 2):
                a.metadata[cursor + range_idx] = stage1_core_ranges[range_idx]
            cursor += MAX_AIC_CORES * 2
            selected_dv_splits_num = 1
            selected_max_core_cost = 0
            selected_total_cost = 0
            selected_task_num = 0
            selected_is_set = 0
            for candidate_idx in range(0, 4):
                candidate_dv_splits_num = 1 << candidate_idx
                candidate_task_num = 0
                candidate_total_cost = 0
                for active_idx in range(0, active_batch_num):
                    task_cost = _stage2_task_cost(candidate_idx, chunk_num_per_group[active_idx])
                    batch_task_num = a.value_heads * candidate_dv_splits_num
                    for _ in range(0, batch_task_num):
                        stage2_task_costs[candidate_task_num] = task_cost
                        candidate_task_num += 1
                        candidate_total_cost += task_cost
                _partition_costs(stage2_task_costs, candidate_task_num, a.core_num, candidate_stage2_core_ranges, candidate_stage2_core_costs)
                candidate_max_core_cost = 0
                for core_idx in range(0, MAX_AIC_CORES):
                    if candidate_stage2_core_costs[core_idx] > candidate_max_core_cost:
                        candidate_max_core_cost = candidate_stage2_core_costs[core_idx]
                candidate_is_better = 0
                if selected_is_set == 0:
                    candidate_is_better = 1
                elif candidate_max_core_cost < selected_max_core_cost:
                    candidate_is_better = 1
                elif candidate_max_core_cost == selected_max_core_cost:
                    if candidate_total_cost < selected_total_cost:
                        candidate_is_better = 1
                    elif candidate_total_cost == selected_total_cost:
                        if candidate_task_num < selected_task_num:
                            candidate_is_better = 1
                        elif candidate_task_num == selected_task_num:
                            if candidate_dv_splits_num < selected_dv_splits_num:
                                candidate_is_better = 1
                if candidate_is_better == 1:
                    selected_is_set = 1
                    selected_dv_splits_num = candidate_dv_splits_num
                    selected_max_core_cost = candidate_max_core_cost
                    selected_total_cost = candidate_total_cost
                    selected_task_num = candidate_task_num
                    for range_idx in range(0, MAX_AIC_CORES * 2):
                        selected_stage2_core_ranges[range_idx] = candidate_stage2_core_ranges[range_idx]
            for active_idx in range(0, active_batch_num):
                a.metadata[cursor + active_idx] = selected_dv_splits_num
            cursor += active_batch_num
            stage2_task_num = 0
            a.metadata[cursor] = 0
            for active_idx in range(0, active_batch_num):
                stage2_task_num += a.value_heads * selected_dv_splits_num
                a.metadata[cursor + active_idx + 1] = stage2_task_num
            cursor += active_batch_num + 1
            for range_idx in range(0, MAX_AIC_CORES * 2):
                a.metadata[cursor + range_idx] = selected_stage2_core_ranges[range_idx]
            cursor += MAX_AIC_CORES * 2
            record_cursor = cursor
            global_round_idx += 1
            chunk_start += group_num
        batch_start += batch_num_in_set
    a.metadata[HEADER_WORDS + stage12_round_num] = record_cursor
    return STATUS_OK

def _take(words: list[int], cursor: int, count: int) -> tuple[list[int], int]:
    end = cursor + count
    if end > len(words):
        raise ValueError('metadata record extends past available words')
    return (words[cursor:end], end)

def _decode_ranges(flat: list[int]) -> list[tuple[int, int]]:
    if len(flat) != MAX_AIC_CORES * 2:
        raise ValueError('core range block must contain 64 words')
    return [(flat[index], flat[index + 1]) for index in range(0, len(flat), 2)]

def _validate_prefix(prefix: list[int], name: str) -> None:
    if not prefix or prefix[0] != 0:
        raise ValueError(f'{name} must start at zero')
    if any((end < start for start, end in zip(prefix, prefix[1:]))):
        raise ValueError(f'{name} must be nondecreasing')

def _validate_ranges(ranges: list[tuple[int, int]], total: int, name: str) -> None:
    cursor = 0
    saw_empty = False
    for start, end in ranges:
        if (start, end) == (0, 0):
            saw_empty = True
            continue
        if saw_empty:
            raise ValueError(f'{name} has work after an unused core')
        if start != cursor or end <= start or end > total:
            raise ValueError(f'{name} is not a contiguous partition')
        cursor = end
    if cursor != total:
        raise ValueError(f'{name} does not cover its task total')

def _decode_round(words: list[int], start: int, end: int, *, batch: int, value_heads: int) -> dict[str, object]:
    if start + 2 > end:
        raise ValueError('metadata round record is truncated')
    cursor = start
    header_end = cursor + 2
    stage12_round_idx, active_batch_num = words[cursor:header_end]
    cursor += 2
    if start + round_record_words(active_batch_num) != end:
        raise ValueError('metadata round record length does not match active batches')
    batch_idx, cursor = _take(words, cursor, active_batch_num)
    storage_batch_idx, cursor = _take(words, cursor, active_batch_num)
    token_start, cursor = _take(words, cursor, active_batch_num)
    valid_seq_len, cursor = _take(words, cursor, active_batch_num)
    group_num = words[cursor]
    cursor += 1
    chunk_start_per_group, cursor = _take(words, cursor, active_batch_num)
    chunk_num_per_group, cursor = _take(words, cursor, active_batch_num)
    stage1_task_prefix, cursor = _take(words, cursor, active_batch_num + 1)
    stage1_ranges_flat, cursor = _take(words, cursor, MAX_AIC_CORES * 2)
    dv_splits_num, cursor = _take(words, cursor, active_batch_num)
    stage2_task_prefix, cursor = _take(words, cursor, active_batch_num + 1)
    stage2_ranges_flat, cursor = _take(words, cursor, MAX_AIC_CORES * 2)
    if cursor != end:
        raise ValueError('metadata round decoder did not consume the full record')
    if group_num <= 0:
        raise ValueError('group_num must be positive')
    if any((index >= batch for index in batch_idx)):
        raise ValueError('batch_idx is outside logical batch')
    if any((length <= 0 for length in valid_seq_len)):
        raise ValueError('valid_seq_len must be positive')
    if any((count <= 0 for count in chunk_num_per_group)):
        raise ValueError('chunk_num_per_group must be positive')
    if any((value not in (1, 2, 4, 8) for value in dv_splits_num)):
        raise ValueError('dv_splits_num must be 1, 2, 4, or 8')
    _validate_prefix(stage1_task_prefix, 'stage1_task_prefix')
    _validate_prefix(stage2_task_prefix, 'stage2_task_prefix')
    for index, chunk_num in enumerate(chunk_num_per_group):
        if stage1_task_prefix[index + 1] - stage1_task_prefix[index] != value_heads * chunk_num:
            raise ValueError('stage1_task_prefix does not match chunk tasks')
        if stage2_task_prefix[index + 1] - stage2_task_prefix[index] != value_heads * dv_splits_num[index]:
            raise ValueError('stage2_task_prefix does not match DV tasks')
    if stage1_task_prefix[-1] > WORKSPACE_SLOTS:
        raise ValueError('stage1 task total exceeds workspace slots')
    stage1_core_ranges = _decode_ranges(stage1_ranges_flat)
    stage2_core_ranges = _decode_ranges(stage2_ranges_flat)
    _validate_ranges(stage1_core_ranges, stage1_task_prefix[-1], 'stage1_core_ranges')
    _validate_ranges(stage2_core_ranges, stage2_task_prefix[-1], 'stage2_core_ranges')
    return {'stage12_round_idx': stage12_round_idx, 'active_batch_num': active_batch_num, 'batch_idx': batch_idx, 'storage_batch_idx': storage_batch_idx, 'token_start': token_start, 'valid_seq_len': valid_seq_len, 'group_num': group_num, 'chunk_start_per_group': chunk_start_per_group, 'chunk_num_per_group': chunk_num_per_group, 'stage1_task_prefix': stage1_task_prefix, 'stage1_core_ranges': stage1_core_ranges, 'dv_splits_num': dv_splits_num, 'stage2_task_prefix': stage2_task_prefix, 'stage2_core_ranges': stage2_core_ranges}

def _decode_persistent_waves(words, plan, header, task_offsets):
    cores = header['core_num']
    begin = plan + 1 + 2 * (cores + 1)
    if begin > len(words) or words[plan] != PERSISTENT_WAVES:
        raise ValueError('persistent wave plan is truncated or invalid')
    full, half = [], []
    cursor = begin
    for wave, records in enumerate((full, half)):
        table = plan + 1 + wave * (cores + 1)
        width = 128 if wave == 0 else 64
        for core in range(cores):
            start, end = words[table + core:table + core + 2]
            if start != cursor or end > len(words) or end - start not in (0, PERSISTENT_GROUP_WORDS):
                raise ValueError('persistent wave descriptor offset is invalid')
            if start == end:
                continue
            task, heads, stride, col, group_width = words[start:end]
            if (task not in task_offsets or heads != 1 or stride != 1 or group_width != width
                    or col not in range(0, 128, width)):
                raise ValueError('persistent wave descriptor is invalid')
            records.append(dict(task=task, heads=heads, head_stride=stride, value_start=col,
                                value_width=width, chunk_start=0,
                                chunk_count=(words[task + CHUNK_TASK_LENGTH] + 63) // 64))
            cursor = end
        if words[table + cores] != cursor:
            raise ValueError('persistent wave descriptor table has an invalid end')
    full_tasks = {record['task'] for record in full}
    half_tasks = {(record['task'], record['value_start']) for record in half}
    remaining = {(task, col) for task in task_offsets - full_tasks for col in (0, 64)}
    if (len(full_tasks) != cores or len(half_tasks) != len(half) or not half
            or half_tasks != remaining):
        raise ValueError('persistent waves must cover each state and output slice exactly once')
    header.update(persistent_profile=PERSISTENT_WAVES, persistent_waves_by_core=[full, half])
    return cursor


def _decode_persistent_plan(words, plan, header, offsets, jobs):
    if plan < len(words) and words[plan] == PERSISTENT_DISTRIBUTED_TAIL:
        if header['core_num'] != 32 or header['batch'] != 3 or header['value_heads'] != 12:
            raise ValueError('persistent distributed-tail resources do not match the plan')
        header['persistent_profile'] = PERSISTENT_DISTRIBUTED_TAIL
        return plan + 1
    cores = header['core_num']
    begin = plan + cores + 2
    if begin > len(words):
        raise ValueError('persistent core table is truncated')
    profile = words[plan]
    if profile not in (PERSISTENT_ONE_STATE, PERSISTENT_TWO_STATES, PERSISTENT_VALUE_SLICED, PERSISTENT_MQK):
        raise ValueError('persistent plan has an invalid resource profile')
    table = words[plan + 1:begin]
    if (table[0] != begin or table[-1] > len(words)
            or any(b < a or (b - a) % PERSISTENT_GROUP_WORDS for a, b in zip(table, table[1:]))):
        raise ValueError('persistent task-group offsets are invalid')
    groups = []
    halves = set()
    for first, end in zip(table, table[1:]):
        core_groups = []
        for cursor in range(first, end, PERSISTENT_GROUP_WORDS):
            task, heads, stride, start, width = words[cursor:cursor + PERSISTENT_GROUP_WORDS]
            if task not in offsets or heads not in (1, 2, 3) or (heads > 1 and stride <= 0):
                raise ValueError('persistent task group is invalid')
            if (profile == PERSISTENT_ONE_STATE and heads != 1
                    or profile == PERSISTENT_TWO_STATES and heads != 2
                    or profile == PERSISTENT_VALUE_SLICED and heads != 3):
                raise ValueError('persistent group does not fit its resource profile')
            if ((start, width) != (0, 128)
                    and (profile != PERSISTENT_VALUE_SLICED or width != 64 or start not in (0, 64))):
                raise ValueError('persistent value slice is invalid')
            batch = words[task + CHUNK_TASK_BATCH]
            first_head = words[task + CHUNK_TASK_VALUE_HEAD]
            for i in range(heads):
                job = (batch, first_head + i * stride)
                if job not in jobs:
                    raise ValueError('persistent group references a missing head')
                for half in range(start // 64, (start + width) // 64):
                    key = (*job, half)
                    if key in halves:
                        raise ValueError('persistent group duplicates an output slice')
                    halves.add(key)
            core_groups.append(dict(task=task, heads=heads, head_stride=stride, value_start=start, value_width=width,
                                    chunk_start=0, chunk_count=(words[task+CHUNK_TASK_LENGTH]+63)//64))
        if profile != PERSISTENT_MQK and len(core_groups) > 1:
            raise ValueError('persistent fixed-residency profile allows one group per core')
        groups.append(core_groups)
    if len(halves) != 2 * len(jobs):
        raise ValueError('persistent groups do not cover all output slices')
    header.update(persistent_profile=profile, persistent_groups_by_core=groups)
    return table[-1]


def decode_metadata(raw: Sequence[int]) -> dict[str, object]:
    """Decode and validate metadata for tests and diagnostics."""
    words = [int(value) for value in raw]
    if len(words) < HEADER_WORDS:
        raise ValueError('metadata is shorter than its header')
    if words[HEADER_MAGIC] != MAGIC:
        raise ValueError('metadata magic does not match')
    if words[HEADER_ABI_VERSION] != ABI_VERSION:
        raise ValueError('metadata ABI version does not match')
    status = words[HEADER_STATUS]
    header = {'magic': words[HEADER_MAGIC], 'abi_version': words[HEADER_ABI_VERSION], 'status': status, 'core_num': words[HEADER_CORE_NUM], 'stage12_round_num': words[HEADER_STAGE12_ROUND_NUM], 'batch': words[HEADER_BATCH], 'value_heads': words[HEADER_VALUE_HEADS], 'has_cu': words[HEADER_HAS_CU], 'workspace_slots': words[HEADER_WORKSPACE_SLOTS], 'template': {TEMPLATE_STAGED: 'staged', TEMPLATE_PERSISTENT: 'persistent', TEMPLATE_WARPED: 'warped'}.get(words[HEADER_TEMPLATE], 'unknown')}
    if status != STATUS_OK:
        header['used_words'] = HEADER_WORDS
        header['stage12_rounds'] = []
        return header
    if not 1 <= header['core_num'] <= MAX_AIC_CORES:
        raise ValueError('metadata core_num must be in [1, 64]')
    if header['workspace_slots'] != WORKSPACE_SLOTS:
        raise ValueError('metadata workspace_slots must be 861')
    if header['batch'] <= 0 or header['value_heads'] <= 0:
        raise ValueError('successful metadata requires positive shapes')
    if header['template'] == 'unknown':
        raise ValueError('metadata template is invalid')
    if header['template'] == 'warped' and words[HEADER_CHUNK_TASK_NUM] > 0:
        count = words[HEADER_CHUNK_TASK_NUM]
        used = WARPED_WORDS + count * WARPED_STREAM_WORDS
        if used > len(words):
            raise ValueError('warped stream records are truncated')
        producers = words[WARPED_PRODUCER_CORES]
        consumers = header['core_num'] - producers
        head_capacity = _continuous_head_capacity(header['core_num'], producers, WORKSPACE_SLOTS)
        if (not 1 <= producers < header['core_num']
                or consumers > WORKSPACE_SLOTS // PIPELINED_GROUP_CHUNKS
                or words[WARPED_GROUP_CHUNKS] != PIPELINED_GROUP_CHUNKS
                or words[WARPED_VALUE_SPLITS] != 0):
            raise ValueError('warped stream layout is invalid')
        storage_length = words[WARPED_SEQUENCE_LENGTH]
        if not 1 <= storage_length <= 2147483647 or header['value_heads'] > WORKSPACE_SLOTS:
            raise ValueError('warped stream storage dimensions are invalid')
        streams = []
        sequences = {}
        seen = set()
        groups = 0
        for index in range(count):
            offset = WARPED_WORDS + index * WARPED_STREAM_WORDS
            batch, storage, start, length, head, heads = words[offset:offset + WARPED_STREAM_WORDS]
            if (not 0 <= batch < header['batch'] or storage not in (0, batch)
                    or start < 0 or length <= 0 or start + length > storage_length
                    or not 1 <= heads <= head_capacity or head < 0
                    or head + heads > header['value_heads']):
                raise ValueError('warped stream coordinates are invalid')
            coordinates = storage, start, length
            if batch in sequences and sequences[batch] != coordinates:
                raise ValueError('warped head waves disagree on their sequence')
            sequences[batch] = coordinates
            for h in range(head, head + heads):
                if (batch, h) in seen:
                    raise ValueError('warped stream heads overlap')
                seen.add((batch, h))
            splits = 4 if 4 * heads <= consumers else 2 if 2 * heads <= consumers else 1
            chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
            groups += (chunks + PIPELINED_GROUP_CHUNKS - 1) // PIPELINED_GROUP_CHUNKS
            streams.append(dict(batch_idx=batch, storage_batch_idx=storage, token_start=start,
                                sequence_length=length, head_start=head, head_count=heads,
                                value_splits=splits, value_tile=128 // splits))
        if len(seen) != header['batch'] * header['value_heads']:
            raise ValueError('warped streams do not cover every state head')
        packed = header['batch'] > 1 and any(b > 0 and v[0] == 0 for b, v in sequences.items())
        cursor = 0
        for batch in range(header['batch']):
            storage, start, length = sequences[batch]
            if packed:
                if storage != 0 or start != cursor:
                    raise ValueError('packed warped sequences must be contiguous')
                cursor += length
            elif storage != batch or start != 0:
                raise ValueError('padded warped sequence storage is invalid')
        if packed and cursor != storage_length:
            raise ValueError('packed warped sequences do not cover storage')
        if groups != header['stage12_round_num']:
            raise ValueError('warped stream group count is invalid')
        header.update(used_words=used, stage12_rounds=[], group_chunks=PIPELINED_GROUP_CHUNKS,
                      sequence_length=storage_length, producer_cores=producers,
                      consumer_cores=consumers,
                      value_splits=0, value_tile=0, stream_count=count, sequence_streams=streams)
        return header
    if header['template'] == 'warped':
        if len(words) < WARPED_WORDS or header['core_num'] < 2:
            raise ValueError('warped metadata is truncated or has an unsupported core count')
        heads = header['batch'] * header['value_heads']
        group = words[WARPED_GROUP_CHUNKS]
        length = words[WARPED_SEQUENCE_LENGTH]
        producers = words[WARPED_PRODUCER_CORES]
        splits = words[WARPED_VALUE_SPLITS]
        if not 1 <= heads <= 384 or group < 1 or (not 1 <= length <= 2147483647):
            raise ValueError('warped metadata has invalid dimensions')
        if not 1 <= producers < header['core_num'] or splits not in (1, 2, 4):
            raise ValueError('warped metadata has invalid core or column partitions')
        chunks = (length - 1) // CHUNK_SIZE + 1
        window_slots = WORKSPACE_SLOTS // (2 * producers) * producers
        if group > min(chunks, window_slots // heads) or header['stage12_round_num'] != (chunks - 1) // group + 1:
            raise ValueError('warped metadata group plan is inconsistent')
        if words[HEADER_CHUNK_TASK_NUM] != 0:
            raise ValueError('warped metadata has unexpected chunk-task records')
        header.update(used_words=WARPED_WORDS, stage12_rounds=[], group_chunks=group, sequence_length=length, producer_cores=producers, consumer_cores=header['core_num'] - producers, value_splits=splits, value_tile=128 // splits)
        return header
    if header['template'] == 'persistent':
        task_num = words[HEADER_CHUNK_TASK_NUM]
        task_base = HEADER_WORDS + MAX_AIC_CORES
        used_words = task_base + CHUNK_TASK_WORDS * task_num
        plan = words[PERSISTENT_PLAN_OFFSET]
        header['stage12_round_num'] = 0
        if task_num != header['batch'] * header['value_heads']:
            raise ValueError('chunk metadata task count does not match its shape')
        if used_words > len(words):
            raise ValueError('chunk metadata tasks are truncated')
        seen_offsets = set()
        seen_jobs = set()
        tasks_by_core = []
        for core_idx in range(MAX_AIC_CORES):
            cursor = words[HEADER_WORDS + core_idx]
            if core_idx >= header['core_num'] and cursor:
                raise ValueError('inactive core has chunk tasks')
            tasks = []
            while cursor:
                if cursor in seen_offsets:
                    raise ValueError('chunk task chain contains a cycle or duplicate')
                if cursor < task_base or cursor + CHUNK_TASK_WORDS > used_words or (cursor - task_base) % CHUNK_TASK_WORDS:
                    raise ValueError('chunk task pointer is out of bounds or unaligned')
                seen_offsets.add(cursor)
                batch_idx = words[cursor + CHUNK_TASK_BATCH]
                head_idx = words[cursor + CHUNK_TASK_VALUE_HEAD]
                if not 0 <= batch_idx < header['batch'] or not 0 <= head_idx < header['value_heads']:
                    raise ValueError('chunk task batch/head index is out of bounds')
                if (batch_idx, head_idx) in seen_jobs:
                    raise ValueError('chunk sequence/head task is duplicated')
                seen_jobs.add((batch_idx, head_idx))
                length = words[cursor + CHUNK_TASK_LENGTH]
                storage_batch = words[cursor + CHUNK_TASK_STORAGE_BATCH]
                token_start = words[cursor + CHUNK_TASK_TOKEN_START]
                if length <= 0 or token_start < 0 or storage_batch not in (0, batch_idx):
                    raise ValueError('chunk task has invalid sequence coordinates')
                tasks.append(dict(batch_idx=batch_idx, storage_batch_idx=storage_batch, token_start=token_start, sequence_length=length, value_head_idx=head_idx))
                cursor = words[cursor + CHUNK_TASK_NEXT]
            tasks_by_core.append(tasks)
        if len(seen_jobs) != task_num:
            raise ValueError('chunk metadata does not cover every task')
        if plan:
            if abs(plan) != used_words + header['batch']:
                raise ValueError('persistent plan offset does not follow the task records')
            if plan < 0:
                used_words = _decode_persistent_waves(words, -plan, header, seen_offsets)
            else:
                used_words = _decode_persistent_plan(words, plan, header, seen_offsets, seen_jobs)
        header.update(used_words=used_words, stage12_rounds=[], chunk_task_num=task_num, chunk_tasks_by_core=tasks_by_core)
        return header
    stage12_round_num = int(header['stage12_round_num'])
    offset_begin = HEADER_WORDS
    offset_end = offset_begin + stage12_round_num + 1
    if offset_end > len(words):
        raise ValueError('metadata offset table is truncated')
    offsets = words[offset_begin:offset_end]
    if offsets[0] < offset_end:
        raise ValueError('metadata first record offset overlaps the offset table')
    if offsets[-1] > len(words):
        raise ValueError('metadata final offset exceeds capacity')
    if any((end <= start for start, end in zip(offsets, offsets[1:]))):
        raise ValueError('metadata offsets must be strictly increasing')
    header['used_words'] = offsets[-1]
    header['stage12_rounds'] = [_decode_round(words, offsets[index], offsets[index + 1], batch=int(header['batch']), value_heads=int(header['value_heads'])) for index in range(stage12_round_num)]
    return header
SUPPORTED_HEAD_DIM = 128
_AICPU_COMPILED = None
_AICPU_LOCK = threading.RLock()
_AICPU_STREAMS = {}

def _device_block_num(ref: Optional[torch.Tensor]=None) -> int:
    """Return a grid-barrier-safe launch size for the current NPU stream."""
    if ref is not None and ref.device.type not in {'npu', 'privateuseone'}:
        return MAX_AIC_CORES
    npu = getattr(torch, 'npu', None)
    if npu is None:
        return MAX_AIC_CORES
    device_index = ref.device.index if ref is not None else None
    if device_index is None:
        try:
            device_index = npu.current_device()
        except RuntimeError:
            return MAX_AIC_CORES
    stream = npu.current_stream(device_index)
    platform_info = get_platform_info(stream=stream)
    try:
        cube_core_num = int(platform_info.cube_core_num)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f'NPU {device_index} does not expose a valid cube_core_num') from exc
    if cube_core_num <= 0:
        raise RuntimeError(f'NPU {device_index} reports invalid cube_core_num={cube_core_num}')
    return min(cube_core_num, MAX_AIC_CORES)

def _get_aicpu_kernel():
    global _AICPU_COMPILED
    with _AICPU_LOCK:
        if _AICPU_COMPILED is None:
            _AICPU_COMPILED = compile_aicpu_kernel(flash_kda_dev_metadata_kernel, workdir=tempfile.mkdtemp(prefix='flash_kda_metadata_'), launch_mode='interface', npu_arch='dav-3510')
        return _AICPU_COMPILED

@dataclass
class _PreparedPlan:
    owner: object
    version: int
    core_num: int
    template: object
    header: object = None
    ready: object = None
    persistent_profile: int = 0
    resolve_profile: bool = False

_PREPARED_PLANS = {}
_PREPARED_PLAN_LOCK = threading.RLock()

def remember_metadata_plan(metadata, stream, core_num, requested_template, persistent_profile=0, resolve_profile=False):
    try:
        version = metadata._version
    except RuntimeError:
        # Inference tensors cannot safely cache a mutation-sensitive plan.
        return metadata
    known = {'persistent': TEMPLATE_PERSISTENT, 'staged': TEMPLATE_STAGED}
    selected = known.get(requested_template)
    header = ready = None
    if selected is None or resolve_profile:
        with torch.npu.device(metadata.device), torch.npu.stream(stream):
            if torch.npu.is_current_stream_capturing():
                return metadata
            header = torch.empty(HEADER_WORDS, dtype=torch.int32, pin_memory=True)
            header.copy_(metadata[:HEADER_WORDS], non_blocking=True)
            ready = torch.npu.Event()
            ready.record(stream)
    key = metadata._cdata
    def discard(reference):
        with _PREPARED_PLAN_LOCK:
            current = _PREPARED_PLANS.get(key)
            if current is not None and current.owner is reference:
                del _PREPARED_PLANS[key]
    reference = weakref.ref(metadata, discard)
    with _PREPARED_PLAN_LOCK:
        _PREPARED_PLANS[key] = _PreparedPlan(reference, version, core_num, selected, header, ready, persistent_profile, resolve_profile)
    return metadata

def prepared_template(metadata, core_num):
    with _PREPARED_PLAN_LOCK:
        plan = _PREPARED_PLANS.get(metadata._cdata)
        if plan is None or plan.owner() is None or plan.core_num != core_num:
            return None
        try:
            version = metadata._version
        except RuntimeError:
            return None
        if version != plan.version:
            return None
        if plan.ready is not None:
            if not plan.ready.query():
                return None
            words = plan.header.tolist()
            valid = (words[HEADER_MAGIC] == MAGIC and words[HEADER_ABI_VERSION] == ABI_VERSION
                     and words[HEADER_STATUS] == STATUS_OK and words[HEADER_CORE_NUM] == core_num)
            plan.template = words[HEADER_TEMPLATE] if valid else 0
            if plan.template == TEMPLATE_PERSISTENT and plan.resolve_profile:
                offset = words[PERSISTENT_PLAN_OFFSET]
                if offset < 0:
                    plan.persistent_profile = PERSISTENT_WAVES
                elif offset == 0:
                    plan.persistent_profile = PERSISTENT_NORMAL
            plan.header = plan.ready = None
        return plan.template if plan.template in (
            TEMPLATE_STAGED, TEMPLATE_PERSISTENT, TEMPLATE_WARPED,
        ) else None



def prepared_persistent_profile(metadata, core_num):
    ready = None
    with _PREPARED_PLAN_LOCK:
        plan = _PREPARED_PLANS.get(metadata._cdata)
        if plan is not None and plan.resolve_profile and plan.core_num == core_num and plan.owner() is metadata:
            try:
                if metadata._version == plan.version:
                    ready = plan.ready
            except RuntimeError:
                pass
    if ready is not None and not ready.query():
        ready.synchronize()
    with _PREPARED_PLAN_LOCK:
        if prepared_template(metadata, core_num) == TEMPLATE_PERSISTENT:
            return _PREPARED_PLANS[metadata._cdata].persistent_profile
        return 0


def flash_kda_dev_metadata(q: torch.Tensor, v: torch.Tensor, initial_state: torch.Tensor, layout_qkv: str, cu_seqlens: Optional[torch.Tensor]=None, *, template: str='auto') -> torch.Tensor:
    """Submit metadata asynchronously; consume it on this same stream.

    Warped partitions the available cores for uniform BNSD/BSND or one full-length
    sequence with cu_seqlens. Unsupported explicit requests use staged.
    """
    if template not in ('auto', 'staged', 'persistent', 'warped'):
        raise ValueError('template must be auto, staged, persistent, or warped')
    template_id = {'auto': TEMPLATE_AUTO, 'staged': TEMPLATE_STAGED, 'persistent': TEMPLATE_PERSISTENT, 'warped': TEMPLATE_WARPED}[template]
    assert layout_qkv in ('TND', 'BNSD', 'BSND'), f'layout_qkv must be TND, BNSD, or BSND, got {layout_qkv!r}'
    assert initial_state.dim() == 4, 'initial_state must be rank-4'
    batch, n_v, state_dv, state_dk = initial_state.shape
    assert state_dv == state_dk == SUPPORTED_HEAD_DIM, f'FlashKDA only supports D={SUPPORTED_HEAD_DIM}'
    if layout_qkv == 'TND':
        assert cu_seqlens is not None, 'cu_seqlens is required for TND'
    if cu_seqlens is not None:
        assert cu_seqlens.dtype == torch.int32, 'cu_seqlens must be int32'
        assert cu_seqlens.dim() == 1, 'cu_seqlens must be rank-1'
        assert cu_seqlens.shape == (batch + 1,), f'cu_seqlens shape must be ({batch + 1},)'
        assert cu_seqlens.is_contiguous(), 'cu_seqlens must be contiguous'
    if layout_qkv == 'TND':
        assert q.dim() == v.dim() == 3, 'TND q/v must be rank-3'
        storage_length, n_qk, dim = q.shape
        assert v.shape == (storage_length, n_v, dim), 'v shape does not match TND layout'
        physical_batches = 1
        is_packed = True
    elif layout_qkv == 'BNSD':
        assert q.dim() == v.dim() == 4, 'BNSD q/v must be rank-4'
        physical_batches, n_qk, storage_length, dim = q.shape
        assert v.shape == (physical_batches, n_v, storage_length, dim), 'v shape does not match BNSD layout'
        is_packed = False
    else:
        assert q.dim() == v.dim() == 4, 'BSND q/v must be rank-4'
        physical_batches, storage_length, n_qk, dim = q.shape
        assert v.shape == (physical_batches, storage_length, n_v, dim), 'v shape does not match BSND layout'
        is_packed = False
    if layout_qkv != 'TND':
        assert physical_batches == batch, 'padded storage batch must match initial_state'
    assert dim == SUPPORTED_HEAD_DIM, f'FlashKDA only supports D={SUPPORTED_HEAD_DIM}'
    assert n_v % n_qk == 0, f'GQA requires Nv % Nqk == 0, got Nv={n_v}, Nqk={n_qk}'
    assert storage_length > 0, 'storage sequence length must be positive'
    assert q.dtype == v.dtype == torch.bfloat16, 'q/v must be bf16'
    assert initial_state.dtype == torch.float32, 'initial_state must be fp32'
    assert q.device == v.device == initial_state.device, 'all inputs must be on the same device'
    assert q.is_contiguous() and v.is_contiguous() and initial_state.is_contiguous(), 'all public inputs must be contiguous'
    if cu_seqlens is not None:
        assert cu_seqlens.device == q.device, 'all inputs must be on the same device'
    core_num = _device_block_num(q)
    metadata_capacity = metadata_capacity_upper_bound(batch, storage_length, is_packed=is_packed, value_heads=n_v)
    profile = _persistent_profile(batch, core_num, int(is_packed), n_qk, n_v)
    if PERSISTENT_NORMAL < profile < PERSISTENT_DISTRIBUTED_TAIL:
        task_num = batch * n_v
        plan = HEADER_WORDS + MAX_AIC_CORES + CHUNK_TASK_WORDS * task_num + batch
        metadata_capacity = max(metadata_capacity, plan + core_num + 2 + PERSISTENT_GROUP_WORDS * max(task_num, core_num))
    task_num = batch * n_v
    if profile == PERSISTENT_DISTRIBUTED_TAIL:
        metadata_capacity = max(metadata_capacity, HEADER_WORDS + MAX_AIC_CORES
                                + CHUNK_TASK_WORDS * task_num + batch + 1)
    if profile in (PERSISTENT_TWO_STATES, PERSISTENT_WAVES) and 0 < 2 * (task_num - core_num) <= core_num:
        plan = HEADER_WORDS + MAX_AIC_CORES + CHUNK_TASK_WORDS * task_num + batch
        metadata_capacity = max(metadata_capacity, plan + 1 + 2 * (core_num + 1)
                                + (2 * task_num - core_num) * PERSISTENT_GROUP_WORDS)
    with torch.inference_mode(False):
        metadata = torch.empty(metadata_capacity, dtype=torch.int32, device=q.device)
    route_parameters, calibration_enabled = _get_route_parameters(q.device)
    device_id = q.get_device()
    with torch.npu.device(device_id), _AICPU_LOCK:
        stream = torch.npu.current_stream(device_id)
        for tensor in (cu_seqlens, route_parameters, metadata):
            if tensor is not None:
                tensor.record_stream(stream)
        _AICPU_STREAMS[device_id, stream.npu_stream] = stream
        try:
            aicpu = _get_aicpu_kernel()
            aicpu.launch(current_raw_stream(device_id), route_coefficients=0 if route_parameters is None else route_parameters.data_ptr(), calibration_enabled=calibration_enabled, layout_kind=0 if layout_qkv == 'BNSD' else 1, cu_seqlens=0 if cu_seqlens is None else cu_seqlens.data_ptr(), metadata=metadata.data_ptr(), metadata_word_capacity=metadata.numel(), batch=batch, physical_batches=physical_batches, storage_length=storage_length, value_heads=n_v, query_heads=n_qk, has_cu=int(cu_seqlens is not None), is_packed=int(is_packed), core_num=core_num, workspace_slots=WORKSPACE_SLOTS, template_kind=template_id)
        except Exception:
            stream.synchronize()
            raise
    resolve_profile = profile != PERSISTENT_NORMAL and template in ('auto', 'persistent')
    return remember_metadata_plan(metadata, stream, core_num, template, persistent_profile=profile,
                                  resolve_profile=resolve_profile)

def clear_metadata_caches():
    """Wait for used streams before releasing the metadata executable."""
    global _AICPU_COMPILED
    with _AICPU_LOCK:
        for (device_id, _), stream in _AICPU_STREAMS.items():
            with torch.npu.device(device_id):
                stream.synchronize()
        _AICPU_STREAMS.clear()
        if _AICPU_COMPILED is not None:
            close = getattr(_AICPU_COMPILED, 'close', None)
            if callable(close):
                close()
        _AICPU_COMPILED = None
_ROUTE_PARAMETERS = (9186814023, 3370564786, 626406153, 1128025498, 1373387, 23671856, 47343712, 9356401945, 2784094742, 90806944, 1389569, 0, 0, 6, 49308, 1, 11215843015, 3436210752, 639794481, 0, 3384284, 26886339, 54626213, 9689783166, 3494674921, 162687905, 0, 0, 0, 6, 9144, 1, 8938945156, 3279623784, 609505128, 1097590310, 1336332, 23033168, 46066333, 9331343622, 2776638378, 90563745, 1385848, 0, 0, 6, 0, 1, 10776533242, 3301618910, 614734575, 0, 3251726, 25833237, 52486577, 8500582708, 3065783072, 142721665, 0, 0, 0, 6, 0, 1, 8383527077, 10983544318, 2944121743, 44268537, 770353232, 482337949, 296236792, 9, 4811744859, 14913478444, 2536001012, 452850337, 0, 553432004, 291832338, 9)
_DT_ROUTE_PARAMETERS = (0, 841493061, 532419893, 11710626189, 1162927, 1209759570, 121657864, 10225836548, 2753011972, 0, 388072, 36292141, 3475842, 7, 0, 1, 10144697961, 4777475466, 700198041, 0, 4107235, 0, 0, 9689783166, 3494674921, 162687905, 0, 0, 0, 7, 0, 1, 0, 849966651, 537781206, 11828548781, 1174637, 1221941497, 122882923, 10211105832, 2749046151, 0, 387513, 36239861, 3470835, 7, 0, 1, 9516323177, 4481552894, 656826932, 0, 3852828, 0, 0, 8574927305, 3092595870, 143969884, 0, 0, 0, 7, 0, 1, 5947216513, 7840346440, 3098763214, 14668444, 1596307787, 464269157, 298645911, 9, 11236705350, 10321321226, 3092517976, 680490, 1242335107, 509114545, 285123958, 9)
_ROUTE_TENSORS = {}
_ROUTE_PARAMETER_LOCK = threading.Lock()

def _get_route_parameters(device):
    device = torch.device(device)
    with torch.npu.device(device):
        stream = torch.npu.current_stream(device)
        key = (device, stream.npu_stream)
        with _ROUTE_PARAMETER_LOCK:
            tensor = _ROUTE_TENSORS.get(key)
            if tensor is None:
                device_name = torch.npu.get_device_properties(device).name.upper()
                parameters = _DT_ROUTE_PARAMETERS if device_name.startswith('ASCEND950DT') else _ROUTE_PARAMETERS
                tensor = torch.tensor(parameters, dtype=torch.int64).to(device=device, non_blocking=True)
                _ROUTE_TENSORS[key] = tensor
        tensor.record_stream(stream)
    return (tensor, 1)


# Keep the callable names exposed by the previous metadata module.
flash_kda_metadata = flash_kda_metadata_dev = flash_kda_dev_metadata
flash_kda_metadata_kernel = flash_kda_dev_metadata_kernel
__all__ += ["flash_kda_metadata", "flash_kda_metadata_dev", "flash_kda_metadata_kernel"]
