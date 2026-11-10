# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off
"""Asynchronous AICPU metadata for ChunkFlashKDA's staged template."""

import os
import tempfile
import threading
from typing import Optional

import torch
from cannbotdsl import get_platform_info
from cannbotdsl.aicpu import I32, I64, U32, gm_in, gm_out, aicpu_kernel, current_raw_stream
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

MAGIC = 0x434B4431
ABI_VERSION = 2
MAX_AIC_CORES = 64
WORKSPACE_SLOTS = 861
CHUNK_SIZE = 64
ROUND_FIXED_WORDS = 5 + MAX_AIC_CORES * 4
ROUND_WORDS_PER_BATCH = 9

HEADER_MAGIC = 0
HEADER_ABI_VERSION = 1
HEADER_STATUS = 2
HEADER_CORE_NUM = 3
HEADER_STAGE12_ROUND_NUM = 4
HEADER_BATCH = 5
HEADER_VALUE_HEADS = 6
HEADER_HAS_CU = 7
HEADER_WORKSPACE_SLOTS = 8
HEADER_TEMPLATE = 9
HEADER_CHUNK_TASK_NUM = 10
HEADER_GATE_CHUNK_SIZE = 11
HEADER_WORDS = 12

TEMPLATE_STAGED = 1
DEFAULT_CHUNK_SIZE = 32
SUPPORTED_HEAD_DIM = 128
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



class ChunkFlashKDAMetadataArgs:
    cu_seqlens: gm_in(I32)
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
    gate_chunk_size: U32


def _interpolate_stage1_task_cost(
    valid_row_num,
    left_row_num,
    left_cost,
    right_row_num,
    right_cost,
):
    # Fit coefficients use picoseconds; scheduler costs use nanoseconds.
    row_span = right_row_num - left_row_num
    numerator = left_cost * row_span + (valid_row_num - left_row_num) * (
        right_cost - left_cost
    )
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
        raise ValueError("active_batch_num must be positive")
    return ROUND_FIXED_WORDS + ROUND_WORDS_PER_BATCH * active_batch_num

def _select_group_num(
    remaining_chunk_num,
    active_batch_num,
    value_heads,
    workspace_slots,
):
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
    # Slot use grows monotonically with group size.  Select the exact largest
    # feasible group so long sequences cross fewer global Stage1/Stage2 barriers.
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

def _partition_costs(
    task_costs,
    task_num,
    core_num,
    core_ranges,
    core_costs,
):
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

def metadata_capacity_upper_bound(
    batch: int,
    storage_length: int,
    *,
    is_packed: bool,
    value_heads: int = WORKSPACE_SLOTS,
) -> int:
    """Return a safe capacity for every legal round decomposition."""

    batch = int(batch)
    storage_length = int(storage_length)
    if batch <= 0:
        raise ValueError("batch must be positive")
    if storage_length <= 0:
        raise ValueError("storage_length must be positive")
    storage_chunk_num = (storage_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    if is_packed:
        chunk_entries = storage_chunk_num + batch - 1
    else:
        chunk_entries = batch * storage_chunk_num
    if not 1 <= int(value_heads) <= WORKSPACE_SLOTS:
        raise ValueError("value_heads must be in [1, 861]")
    # One directory word and one single-batch record per possible chunk entry.
    group_capacity = (
        HEADER_WORDS
        + 1
        + (1 + ROUND_FIXED_WORDS + ROUND_WORDS_PER_BATCH) * chunk_entries
    )
    return group_capacity

@aicpu_kernel
def chunk_flash_kda_metadata_kernel(a: ChunkFlashKDAMetadataArgs):
    remaining_chunk_num = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821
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
    a.metadata[HEADER_TEMPLATE] = TEMPLATE_STAGED
    a.metadata[HEADER_CHUNK_TASK_NUM] = 0
    a.metadata[HEADER_GATE_CHUNK_SIZE] = a.gate_chunk_size
    status = STATUS_OK
    if a.core_num < 1 or a.core_num > MAX_AIC_CORES:
        status = STATUS_BAD_CORE_NUM
    elif a.workspace_slots != WORKSPACE_SLOTS:
        status = STATUS_BAD_WORKSPACE_SLOTS
    elif a.has_cu > 1 or a.is_packed > 1 or (a.is_packed == 1 and a.has_cu == 0):
        status = STATUS_BAD_FLAGS
    elif a.batch < 1 or a.storage_length < 1 or a.value_heads < 1:
        status = STATUS_BAD_SHAPE
    elif a.query_heads < 1 or a.value_heads % a.query_heads != 0:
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
    for batch_idx in range(0, a.batch):
        valid_seq_len = a.storage_length
        if a.has_cu == 1:
            valid_seq_len = a.cu_seqlens[batch_idx + 1] - a.cu_seqlens[batch_idx]
        if valid_seq_len <= 0:
            status = STATUS_BAD_LENGTH
        elif a.is_packed == 0 and valid_seq_len > a.storage_length:
            status = STATUS_BAD_PADDED_LENGTH
    if status == STATUS_OK and a.is_packed == 1:
        if a.cu_seqlens[a.batch] != a.storage_length:
            status = STATUS_BAD_PACKED_END
    if status != STATUS_OK:
        a.metadata[HEADER_STATUS] = status
        return STATUS_OK
    valid_seq_len_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    token_start_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    chunk_num_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    tail_row_num_by_batch = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    active_local_batch_idx = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    chunk_num_per_group = zeros(I64, MAX_ACTIVE_BATCHES)  # noqa: F821 - AICPU compiler intrinsic.
    stage1_task_costs = zeros(I64, MAX_STAGE1_TASKS)  # noqa: F821 - AICPU compiler intrinsic.
    stage1_core_ranges = zeros(I64, MAX_AIC_CORES * 2)  # noqa: F821 - AICPU compiler intrinsic.
    stage1_core_costs = zeros(I64, MAX_AIC_CORES)  # noqa: F821 - AICPU compiler intrinsic.
    stage2_task_costs = zeros(I64, MAX_STAGE2_TASKS)  # noqa: F821 - AICPU compiler intrinsic.
    candidate_stage2_core_ranges = zeros(I64, MAX_AIC_CORES * 2)  # noqa: F821 - AICPU compiler intrinsic.
    candidate_stage2_core_costs = zeros(I64, MAX_AIC_CORES)  # noqa: F821 - AICPU compiler intrinsic.
    selected_stage2_core_ranges = zeros(I64, MAX_AIC_CORES * 2)  # noqa: F821 - AICPU compiler intrinsic.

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
                chunk_num_by_batch[local_batch_idx] = (
                    valid_seq_len + CHUNK_SIZE - 1
                ) // CHUNK_SIZE
                tail_row_num_by_batch[local_batch_idx] = (
                    (valid_seq_len - 1) % CHUNK_SIZE
                ) + 1

        chunk_start = 0
        while True:
            active_batch_num = 0
            for local_batch_idx in range(0, batch_num_in_set):
                if chunk_num_by_batch[local_batch_idx] > chunk_start:
                    active_local_batch_idx[active_batch_num] = local_batch_idx
                    remaining_chunk_num[active_batch_num] = (
                        chunk_num_by_batch[local_batch_idx] - chunk_start
                    )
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
    used_words = (
        record_begin
        + ROUND_FIXED_WORDS * stage12_round_num
        + ROUND_WORDS_PER_BATCH * total_active_batch_entries
    )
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
            chunk_num_by_batch[local_batch_idx] = (
                valid_seq_len + CHUNK_SIZE - 1
            ) // CHUNK_SIZE
            tail_row_num_by_batch[local_batch_idx] = (
                (valid_seq_len - 1) % CHUNK_SIZE
            ) + 1

        chunk_start = 0
        while True:
            active_batch_num = 0
            for local_batch_idx in range(0, batch_num_in_set):
                if chunk_num_by_batch[local_batch_idx] > chunk_start:
                    active_local_batch_idx[active_batch_num] = local_batch_idx
                    remaining_chunk_num[active_batch_num] = (
                        chunk_num_by_batch[local_batch_idx] - chunk_start
                    )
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
                a.metadata[cursor + active_idx] = (
                    batch_start + active_local_batch_idx[active_idx]
                )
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
                    a.metadata[cursor + active_idx] = token_start_by_batch[
                        local_batch_idx
                    ]
                else:
                    a.metadata[cursor + active_idx] = 0
            cursor += active_batch_num
            for active_idx in range(0, active_batch_num):
                local_batch_idx = active_local_batch_idx[active_idx]
                a.metadata[cursor + active_idx] = valid_seq_len_by_batch[
                    local_batch_idx
                ]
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
                        if (
                            global_chunk_idx + 1 == chunk_num_by_batch[local_batch_idx]
                            and tail_row_num_by_batch[local_batch_idx] < CHUNK_SIZE
                        ):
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
                _partition_costs(
                    stage2_task_costs, candidate_task_num, a.core_num, candidate_stage2_core_ranges,
                    candidate_stage2_core_costs,
                )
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
                        selected_stage2_core_ranges[range_idx] = (
                            candidate_stage2_core_ranges[range_idx]
                        )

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

_AICPU_COMPILED = None
_AICPU_LOCK = threading.RLock()
_AICPU_STREAMS = {}

def _device_block_num(ref: Optional[torch.Tensor] = None) -> int:
    """Return a grid-barrier-safe launch size for the current NPU stream."""
    if ref is not None and ref.device.type not in {"npu", "privateuseone"}:
        return MAX_AIC_CORES
    npu = getattr(torch, "npu", None)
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
        raise RuntimeError(f"NPU {device_index} does not expose a valid cube_core_num") from exc
    if cube_core_num <= 0:
        raise RuntimeError(f"NPU {device_index} reports invalid cube_core_num={cube_core_num}")
    return min(cube_core_num, MAX_AIC_CORES)

def _get_aicpu_kernel():
    global _AICPU_COMPILED
    with _AICPU_LOCK:
        if _AICPU_COMPILED is None:
            _AICPU_COMPILED = compile_aicpu_kernel(
                chunk_flash_kda_metadata_kernel, workdir=tempfile.mkdtemp(prefix="chunk_flash_kda_metadata_"),
                launch_mode="interface", npu_arch="dav-3510",
            )
        return _AICPU_COMPILED

def chunk_flash_kda_metadata(
    q: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    layout_qkv: str,
    cu_seqlens: Optional[torch.Tensor] = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Produce the staged schedule for C32/C64 gate prefixes without host readback."""
    assert type(chunk_size) is int and chunk_size in (32, 64), "chunk_size must be 32 or 64"
    assert layout_qkv in ("TND", "BNSD", "BSND"), (
        f"layout_qkv must be TND, BNSD, or BSND, got {layout_qkv!r}"
    )
    assert initial_state.dim() == 4, "initial_state must be rank-4"
    batch, n_v, state_dv, state_dk = initial_state.shape
    assert state_dv == state_dk == SUPPORTED_HEAD_DIM, (
        f"ChunkFlashKDA only supports D={SUPPORTED_HEAD_DIM}"
    )
    if layout_qkv == "TND":
        assert cu_seqlens is not None, "cu_seqlens is required for TND"
    if cu_seqlens is not None:
        assert cu_seqlens.dtype == torch.int32, "cu_seqlens must be int32"
        assert cu_seqlens.dim() == 1, "cu_seqlens must be rank-1"
        assert cu_seqlens.shape == (batch + 1,), (
            f"cu_seqlens shape must be ({batch + 1},)"
        )
        assert cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous"

    if layout_qkv == "TND":
        assert q.dim() == v.dim() == 3, "TND q/v must be rank-3"
        storage_length, n_qk, dim = q.shape
        assert v.shape == (storage_length, n_v, dim), (
            "v shape does not match TND layout"
        )
        physical_batches = 1
        is_packed = True
    elif layout_qkv == "BNSD":
        assert q.dim() == v.dim() == 4, "BNSD q/v must be rank-4"
        physical_batches, n_qk, storage_length, dim = q.shape
        assert v.shape == (physical_batches, n_v, storage_length, dim), (
            "v shape does not match BNSD layout"
        )
        is_packed = False
    else:
        assert q.dim() == v.dim() == 4, "BSND q/v must be rank-4"
        physical_batches, storage_length, n_qk, dim = q.shape
        assert v.shape == (physical_batches, storage_length, n_v, dim), (
            "v shape does not match BSND layout"
        )
        is_packed = False

    if layout_qkv != "TND":
        assert physical_batches == batch, (
            "padded storage batch must match initial_state"
        )
    assert dim == SUPPORTED_HEAD_DIM, f"ChunkFlashKDA only supports D={SUPPORTED_HEAD_DIM}"
    assert n_v % n_qk == 0, f"GQA requires Nv % Nqk == 0, got Nv={n_v}, Nqk={n_qk}"
    assert storage_length > 0, "storage sequence length must be positive"
    assert q.dtype == v.dtype == torch.bfloat16, "q/v must be bf16"
    assert initial_state.dtype == torch.float32, "initial_state must be fp32"
    assert q.device == v.device == initial_state.device, (
        "all inputs must be on the same device"
    )
    assert q.is_contiguous() and v.is_contiguous() and initial_state.is_contiguous(), (
        "all public inputs must be contiguous"
    )
    if cu_seqlens is not None:
        assert cu_seqlens.device == q.device, "all inputs must be on the same device"

    core_num = _device_block_num(q)
    metadata_capacity = metadata_capacity_upper_bound(batch, storage_length, is_packed=is_packed, value_heads=n_v)
    # AICPU initializes every consumed word; capacity beyond its schedule is undefined.
    metadata = torch.empty(metadata_capacity, dtype=torch.int32, device=q.device)
    device_id = q.get_device()
    with torch.npu.device(device_id), _AICPU_LOCK:
        stream = torch.npu.current_stream(device_id)
        for tensor in (cu_seqlens, metadata):
            if tensor is not None:
                tensor.record_stream(stream)
        _AICPU_STREAMS[(device_id, stream.npu_stream)] = stream
        try:
            aicpu = _get_aicpu_kernel()
            aicpu.launch(
                current_raw_stream(device_id),
                cu_seqlens=0 if cu_seqlens is None else cu_seqlens.data_ptr(), metadata=metadata.data_ptr(),
                metadata_word_capacity=metadata.numel(), batch=batch, physical_batches=physical_batches,
                storage_length=storage_length, value_heads=n_v, query_heads=n_qk, has_cu=int(cu_seqlens is not None), is_packed=int(is_packed),
                core_num=core_num, workspace_slots=WORKSPACE_SLOTS, gate_chunk_size=chunk_size,
            )
        except Exception:
            # Retire any raw-pointer work submitted before the launch failed.
            stream.synchronize()
            raise
    return metadata

def clear_metadata_caches():
    """Wait for used streams before releasing the metadata executable."""
    global _AICPU_COMPILED
    with _AICPU_LOCK:
        for (device_id, _), stream in _AICPU_STREAMS.items():
            with torch.npu.device(device_id):
                stream.synchronize()
        _AICPU_STREAMS.clear()
        if _AICPU_COMPILED is not None:
            close = getattr(_AICPU_COMPILED, "close", None)
            if callable(close):
                close()
        _AICPU_COMPILED = None
