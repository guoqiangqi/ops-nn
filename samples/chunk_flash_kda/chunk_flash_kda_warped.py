# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Warped producer/consumer scheduling using shared staged arithmetic and resources."""

from cannbotdsl import (
    make_layout,
    PIPE,
    MemLoc,
    Tensor,
    dtypes,
)
from cannbotdsl.lang import (
    vf,
)
from cannbotdsl.lang.constexpr import (
    const_expr,
)
from cannbotdsl.lang.jit import (
    jit,
)
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_id,
    get_system_cycle,
    is_aiv,
)
from cannbotdsl.ops.scalar import (
    cube_store_bypass,
)
from cannbotdsl.ops.memcpy import (
    copy_options,
    mem_copy,
)
from cannbotdsl.ops.reg import (
    update_mask,
    vdups,
    vstore,
)
from cannbotdsl.ops.sync import (
    cube_sync_block_wait,
    cube_sync_block_arrive,
    vec_sync_block_wait,
    onchip_rewind,
    vec_sync_block_arrive,
)
from cannbotdsl.ring_buffer import (
    RingBuffer,
)
from .chunk_flash_kda_metadata import (
    ABI_VERSION,
    HEADER_ABI_VERSION,
    HEADER_BATCH,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STAGE12_ROUND_NUM,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    MAGIC,
    MAX_AIC_CORES,
    STATUS_OK,
    TEMPLATE_WARPED,
    WARPED_GROUP_CHUNKS,
    WARPED_SEQUENCE_LENGTH,
    WARPED_WORDS,
    WARPED_PRODUCER_CORES,
    WARPED_VALUE_SPLITS,
    WORKSPACE_SLOTS,
)
from .chunk_flash_kda_staged import (
    PAIR_SIZE,
    CHUNK_SIZE,
    StageTwoMatmul,
    _StageTwoSeedResources,
    _run_stage2_seed_shared_body,
    STAGE2_BOUNDARY_FLAG_ID,
    StageOneVector,
    StageOneVectorRow32Pipeline1,
    VL,
    _StageTwoResources,
    _rewind_buffers,
    _run_stage1_body,
    _run_stage1_body_pipeline1_fast,
    _run_stage2_body,
    _run_stage2_seed_body,
    _stage_boundary_reset,
    _warped_pair_finish,
)

WARPED_FLAG_WORDS = MAX_AIC_CORES * 2

@jit
def _warped_clear_flags(flags):
    zeros = RingBuffer(MemLoc.UB, dtypes.int32, make_layout((WARPED_FLAG_WORDS,)), depth=1).next_write()
    with vf(mode="simd"):
        mask, _ = update_mask(VL, elem_bits=32)
        value = vdups(0, dtypes.int32, mask=mask)
        for offset in range(0, WARPED_FLAG_WORDS, VL):
            vstore(zeros, offset, value, mask)
    if get_subblock_id() == 0:
        mem_copy(flags, zeros)

@jit
def _warped_wait_all(flags, start, count, generation, allow_newer: bool = False):
    # One aligned flag line for the normal case; two only if the interval crosses it.
    poll = RingBuffer(MemLoc.UB, dtypes.int32, make_layout((WARPED_FLAG_WORDS,)), depth=1)
    first_word = start // VL * VL
    local_start = start - first_word
    matched = 0
    while matched != count:
        slot = poll.next_write()
        mem_copy(slot[0:VL,], flags[first_word:first_word + VL,], options=copy_options(l2_cache_ctl=0))
        if local_start + count > VL:
            mem_copy(slot[VL:2 * VL,], flags[first_word + VL:first_word + 2 * VL,], options=copy_options(l2_cache_ctl=0))
        current = poll.next_read()
        matched = 0
        for offset in range(0, count):
            if const_expr(allow_newer):
                if current[local_start + offset] >= dtypes.int32(generation):
                    matched = matched + 1
            else:
                if current[local_start + offset] == dtypes.int32(generation):
                    matched = matched + 1
        if is_aiv():
            if matched != count:
                pause_start = get_system_cycle()
                while get_system_cycle() - pause_start < 1024:
                    pass
    vec_sync_block_arrive(PIPE.MTE2, 4, mode=2)
    cube_sync_block_wait(PIPE.S, 4, mode=2)

@jit
def _warped_consumer_inputs_consumed():
    # The AIC and both AIVs finish every old-window GM read before release.
    # State, output and on-chip operands remain owned by the retained rings.
    cube_sync_block_arrive(PIPE.MTE2, 3, mode=2)
    vec_sync_block_wait(PIPE.S, 3, mode=2)
    vec_sync_block_arrive(PIPE.MTE2, 2, mode=2)
    cube_sync_block_wait(PIPE.S, 2, mode=2)

@jit
def _run_warped_groups(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
    pipeline1: bool = False,
):
    block_idx = get_block_idx()
    block_num = get_block_num()
    seq_len = gm_V.shape[2]
    chunks_total = (seq_len + PAIR_SIZE - 1) // PAIR_SIZE
    batch_count = gm_V.shape[0]
    head_total = batch_count * gm_V.shape[1]
    group_chunks = dtypes.int64(gm_metadata[WARPED_GROUP_CHUNKS])
    groups_total = dtypes.int64(gm_metadata[HEADER_STAGE12_ROUND_NUM])
    slot_stride = head_total * group_chunks
    producer_core_num = dtypes.int64(gm_metadata[WARPED_PRODUCER_CORES])
    consumer_core_num = block_num - producer_core_num
    dv_splits = dtypes.int64(gm_metadata[WARPED_VALUE_SPLITS])
    consumer_items = head_total * dv_splits
    # Consumer blocks do not use Q/K exchange; reserve only that unused suffix.
    flags = gm_qk_exchange[producer_core_num, 0, None, None].flatten().view(dtype=dtypes.int32)
    if block_idx == 0:
        _warped_clear_flags(flags)
    # Exactly one all-core initialization barrier before the teams diverge.
    _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
    if block_idx < producer_core_num:
        onchip_rewind(reset_sync_id=False)
        for group_idx in range(0, groups_total):
            slot = group_idx % 2
            if group_idx >= 2:
                release_first = 0
                release_end = consumer_core_num
                # A shortened final group repacks head slots. Release the whole old window:
                # it protects both old ready-flag generations and every overwritten byte.
                if consumer_items >= consumer_core_num and head_total * group_chunks >= producer_core_num and (group_idx + 1) * group_chunks <= chunks_total:
                    old_first_task = block_idx * (head_total * group_chunks) // producer_core_num
                    old_end_task = (block_idx + 1) * (head_total * group_chunks) // producer_core_num
                    first_item = (old_first_task // group_chunks) * dv_splits
                    end_item = ((old_end_task - 1) // group_chunks + 1) * dv_splits
                    release_first = ((first_item + 1) * consumer_core_num - 1) // consumer_items
                    release_end = (end_item * consumer_core_num + consumer_items - 1) // consumer_items
                _warped_wait_all(flags, 2 * producer_core_num + slot * consumer_core_num + release_first, release_end - release_first, group_idx - 1, True)
            group_start = group_idx * group_chunks
            group_count = group_chunks
            if group_start + group_count > chunks_total:
                group_count = chunks_total - group_start
            workspace_base = slot * slot_stride
            task_count = head_total * group_count
            task_start = block_idx * task_count // producer_core_num
            task_end = (block_idx + 1) * task_count // producer_core_num
            tail_group = group_start + group_count == chunks_total
            tail_rows = seq_len - (chunks_total - 1) * PAIR_SIZE
            if const_expr(pipeline1):
                _run_stage1_body_pipeline1_fast(
                    tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange,
                    gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma,
                    gm_U, gm_w, gm_identity16, workspace_base, batch_count,
                    head_total, chunks_total, seq_len, 0, group_start, group_count,
                    group_count, producer_core_num, task_start, task_end, scale_value, lower_bound,
                    vector_type=StageOneVectorRow32Pipeline1,
                )
            else:
                _run_stage1_body(
                    tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange,
                    gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma,
                    gm_U, gm_w, gm_identity16, workspace_base, batch_count,
                    head_total, chunks_total, seq_len, 0, group_start, group_count,
                    group_count, producer_core_num, task_start, task_end, scale_value, lower_bound, vector_type=vector_type,
                )
            _warped_pair_finish()
            cube_store_bypass(flags.ptr(slot * producer_core_num + block_idx), dtypes.int32(group_idx + 1))
            _rewind_buffers()
    else:
        if dv_splits == 1 and consumer_items == consumer_core_num and seq_len % CHUNK_SIZE == 0:
            onchip_rewind(reset_sync_id=True)
            consumer = block_idx - producer_core_num
            resources = _StageTwoResources()
            seed_resources = _StageTwoSeedResources(dv_base=128)
            seed_resources.produce_seed_identity(resources.u_l1, get_subblock_id())
            identity_seed = resources.u_l1.next_read()[0:CHUNK_SIZE, 0:CHUNK_SIZE]
            resident_matmul = StageTwoMatmul(dv_base=128, shared=resources.matmul)
            resident_matmul.load_seed_identity(identity_seed)
            for group_idx in range(0, groups_total):
                slot = group_idx % 2
                group_start = group_idx * group_chunks
                group_count = min(group_chunks, chunks_total - group_start)
                ready_first = 0
                ready_end = producer_core_num
                if head_total * group_count >= producer_core_num:
                    first_task = consumer * group_count
                    end_task = (consumer + 1) * group_count
                    ready_first = ((first_task + 1) * producer_core_num - 1) // (head_total * group_count)
                    ready_end = (end_task * producer_core_num + head_total * group_count - 1) // (head_total * group_count)
                _warped_wait_all(flags, slot * producer_core_num + ready_first, ready_end - ready_first, group_idx + 1)
                _run_stage2_seed_shared_body(
                    gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                    gm_state_in, gm_state_out, gm_Mqk,
                    workspace_task_base=slot * slot_stride * 2, dv_base=128, head_base=0,
                    head_count=head_total, chunks_total=(seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE, seq_len=seq_len,
                    group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE - group_start * 2), eff_group=group_count * 2,
                    logical_core_num=block_num, item_start=consumer, item_end=consumer + 1,
                    resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                    seed_resources=seed_resources, retain_state=True, final_group=group_idx + 1 == groups_total,
                )
                if group_idx + 1 < groups_total:
                    _warped_consumer_inputs_consumed()
                else:
                    _warped_pair_finish()
                release_index = 2 * producer_core_num + slot * consumer_core_num + consumer
                cube_store_bypass(flags.ptr(release_index), dtypes.int32(group_idx + 1))
        else:
            onchip_rewind(reset_sync_id=False)
            consumer = block_idx - producer_core_num
            for group_idx in range(0, groups_total):
                slot = group_idx % 2
                group_start = group_idx * group_chunks
                group_count = group_chunks
                if group_start + group_count > chunks_total:
                    group_count = chunks_total - group_start
                ready_first = 0
                ready_end = producer_core_num
                if consumer_items >= consumer_core_num and head_total * group_count >= producer_core_num:
                    item_first = consumer * consumer_items // consumer_core_num
                    item_end = (consumer + 1) * consumer_items // consumer_core_num
                    first_task = (item_first // dv_splits) * group_count
                    end_task = ((item_end - 1) // dv_splits + 1) * group_count
                    ready_first = ((first_task + 1) * producer_core_num - 1) // (head_total * group_count)
                    ready_end = (end_task * producer_core_num + head_total * group_count - 1) // (head_total * group_count)
                _warped_wait_all(flags, slot * producer_core_num + ready_first, ready_end - ready_first, group_idx + 1)
                resources = _StageTwoResources()
                if dv_splits == 4:
                    _run_stage2_body(
                        gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                        gm_state_in, gm_state_out, gm_Mqk,
                        workspace_task_base=slot * slot_stride * 2, dv_base=32, head_base=0,
                        head_count=head_total, chunks_total=(seq_len + 31) // 32, seq_len=seq_len,
                        group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + 31) // 32 - group_start * 2), eff_group=group_count * 2,
                        logical_core_num=block_num, item_start=consumer * (head_total * 4) // consumer_core_num, item_end=(consumer + 1) * (head_total * 4) // consumer_core_num,
                        resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                    )
                elif dv_splits == 2:
                    if seq_len % PAIR_SIZE == 0:
                        _run_stage2_seed_body(
                            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                            gm_state_in, gm_state_out, gm_Mqk,
                            workspace_task_base=slot * slot_stride * 2, dv_base=64, head_base=0,
                            head_count=head_total, chunks_total=(seq_len + 31) // 32, seq_len=seq_len,
                            group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + 31) // 32 - group_start * 2), eff_group=group_count * 2,
                            logical_core_num=block_num, item_start=consumer * (head_total * 2) // consumer_core_num, item_end=(consumer + 1) * (head_total * 2) // consumer_core_num,
                            resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                        )
                    else:
                        _run_stage2_body(
                            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                            gm_state_in, gm_state_out, gm_Mqk,
                            workspace_task_base=slot * slot_stride * 2, dv_base=64, head_base=0,
                            head_count=head_total, chunks_total=(seq_len + 31) // 32, seq_len=seq_len,
                            group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + 31) // 32 - group_start * 2), eff_group=group_count * 2,
                            logical_core_num=block_num, item_start=consumer * (head_total * 2) // consumer_core_num, item_end=(consumer + 1) * (head_total * 2) // consumer_core_num,
                            resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                        )
                else:
                    if seq_len % PAIR_SIZE == 0:
                        _run_stage2_seed_body(
                            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                            gm_state_in, gm_state_out, gm_Mqk,
                            workspace_task_base=slot * slot_stride * 2, dv_base=128, head_base=0,
                            head_count=head_total, chunks_total=(seq_len + 31) // 32, seq_len=seq_len,
                            group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + 31) // 32 - group_start * 2), eff_group=group_count * 2,
                            logical_core_num=block_num, item_start=consumer * head_total // consumer_core_num, item_end=(consumer + 1) * head_total // consumer_core_num,
                            resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                        )
                    else:
                        _run_stage2_body(
                            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O,
                            gm_state_in, gm_state_out, gm_Mqk,
                            workspace_task_base=slot * slot_stride * 2, dv_base=128, head_base=0,
                            head_count=head_total, chunks_total=(seq_len + 31) // 32, seq_len=seq_len,
                            group_start=group_start * 2, group_count=min(group_count * 2, (seq_len + 31) // 32 - group_start * 2), eff_group=group_count * 2,
                            logical_core_num=block_num, item_start=consumer * head_total // consumer_core_num, item_end=(consumer + 1) * head_total // consumer_core_num,
                            resources=resources, state_batch=-1, direct_u_nz=True, early_u_delta=True,
                        )
                _warped_pair_finish()
                release_index = 2 * producer_core_num + slot * consumer_core_num + consumer
                cube_store_bypass(flags.ptr(release_index), dtypes.int32(group_idx + 1))
                _rewind_buffers()

@jit
def _warped_required_workspace(gm_V, gm_metadata):
    heads = gm_V.shape[0] * gm_V.shape[1]
    required = dtypes.int64(862)
    if heads >= 1 and heads <= 384:
        group = dtypes.int64(gm_metadata[WARPED_GROUP_CHUNKS])
        chunks = (gm_V.shape[2] + PAIR_SIZE - 1) // PAIR_SIZE
        first = chunks
        if first > group:
            first = group
        required = heads * first
        if chunks > group:
            second = chunks - group
            if second > group:
                second = group
            required = heads * (group + second)
    return required

@jit
def run_warped_flash_kda(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
    pipeline1: bool = False,
):
    head_count = gm_V.shape[0] * gm_V.shape[1]
    chunks_total = (gm_V.shape[2] + PAIR_SIZE - 1) // PAIR_SIZE
    if (
        get_block_num() >= 2 and get_block_num() <= MAX_AIC_CORES
        and head_count >= 1 and head_count <= 384
        and gm_state_in.shape[0] == gm_V.shape[0] and gm_state_in.shape[1] == gm_V.shape[1]
        and gm_Q.shape[1] == gm_K.shape[1] and gm_K.shape[1] > 0 and gm_V.shape[1] % gm_K.shape[1] == 0
        and gm_metadata.shape[0] >= WARPED_WORDS
        and gm_metadata[HEADER_MAGIC] == MAGIC
        and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
        and gm_metadata[HEADER_STATUS] == STATUS_OK
        and gm_metadata[HEADER_CORE_NUM] == get_block_num()
        and gm_metadata[HEADER_BATCH] == gm_V.shape[0]
        and gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED
        and gm_metadata[WARPED_SEQUENCE_LENGTH] == gm_V.shape[2]
        and gm_metadata[WARPED_PRODUCER_CORES] >= 1
        and gm_metadata[WARPED_PRODUCER_CORES] < get_block_num()
        and (gm_metadata[WARPED_VALUE_SPLITS] == 1 or gm_metadata[WARPED_VALUE_SPLITS] == 2 or gm_metadata[WARPED_VALUE_SPLITS] == 4)
        and gm_metadata[WARPED_GROUP_CHUNKS] >= 1
        and gm_metadata[WARPED_GROUP_CHUNKS] <= (WORKSPACE_SLOTS // (2 * gm_metadata[WARPED_PRODUCER_CORES]) * gm_metadata[WARPED_PRODUCER_CORES]) // head_count
        and gm_metadata[HEADER_STAGE12_ROUND_NUM] == (chunks_total - 1) // gm_metadata[WARPED_GROUP_CHUNKS] + 1
        and gm_w.shape[0] >= _warped_required_workspace(gm_V, gm_metadata) * PAIR_SIZE
    ):
        onchip_rewind(reset_sync_id=True)
        _run_warped_groups(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type, pipeline1=pipeline1)
