"""Separate tail provider; original staged and Warp globals stay frozen."""

from .flash_kda_staged import (
    ABI_VERSION,
    CHUNK_SIZE,
    D_HALF,
    HEADER_ABI_VERSION,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STAGE12_ROUND_NUM,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    HEADER_WORDS,
    MAGIC,
    MAX_AIC_CORES,
    STAGE1_BOUNDARY_FLAG_ID,
    STAGE2_BOUNDARY_FLAG_ID,
    STATUS_OK,
    SUPPORTED_HEAD_DIM,
    StageOneVector,
    StageTwoMatmul,
    StageTwoVector,
    TEMPLATE_STAGED,
    TEMPLATE_WARPED,
    Tensor,
    _StageTwoResources,
    _StageTwoSeedResources,
    _o_head_chunk_tile,
    _run_stage1_body,
    _run_stage2_body,
    _run_warped_groups,
    _stage_boundary_reset,
    _warped_pair_finish,
    cannbotdsl,
    const_expr,
    cube_sync_all,
    dtypes,
    get_block_idx,
    get_block_num,
    get_subblock_id,
    idx2crd,
    jit,
    kernel,
    onchip_rewind,
    run_warped_flash_kda,
    tile_slice,
    vec_sync_all,
)

from .flash_kda_metadata import (
    HEADER_HAS_CU,
    TEMPLATE_PERSISTENT,
)

from .flash_kda_persistent import (
    run_persistent_flash_kda,
)

@jit
def _full_stage2_chunks(seq_len, group_start, group_count):
    full_count = group_count
    if seq_len % CHUNK_SIZE != 0:
        if group_start + group_count == (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE:
            full_count = full_count - 1
    return full_count


@jit
def _run_stage2_prefill_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, *, workspace_task_base: int, dv_base: int, head_base: int, head_count: int, chunks_total: int, seq_len: int, group_start: int, group_count: int, eff_group: int, logical_core_num: int, item_start: int, item_end: int, resources, state_batch, direct_u_nz: bool=False, early_u_delta: bool=False, seed_resources):
    full_count = _full_stage2_chunks(seq_len, group_start, group_count)
    if full_count > 0:
        _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, workspace_task_base=workspace_task_base, dv_base=dv_base, head_base=head_base, head_count=head_count, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=full_count, eff_group=eff_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=state_batch, direct_u_nz=direct_u_nz, early_u_delta=early_u_delta, seed_resources=seed_resources)
    if full_count < group_count:
        if full_count > 0:
            _warped_pair_finish()
        _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, workspace_task_base=workspace_task_base + full_count, dv_base=dv_base, head_base=head_base, head_count=head_count, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start + full_count, group_count=group_count - full_count, eff_group=eff_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=state_batch, direct_u_nz=direct_u_nz, early_u_delta=early_u_delta)


@jit
def _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, *, workspace_task_base: int, dv_base: int, head_base: int, head_count: int, chunks_total: int, seq_len: int, group_start: int, group_count: int, eff_group: int, logical_core_num: int, item_start: int, item_end: int, resources, state_batch, direct_u_nz: bool=False, early_u_delta: bool=False, seed_resources):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    num_dv_base = SUPPORTED_HEAD_DIM // dv_base
    half_dk = D_HALF
    u_row_block = CHUNK_SIZE // 2
    q_l1 = resources.q_l1
    w_l1 = resources.w_l1
    k_restored_l1 = resources.k_restored_l1
    mqk_l1 = resources.mqk_l1
    state_l1 = resources.state_l1
    u_l1 = seed_resources.u_seed_l1
    s2_matmul = StageTwoMatmul(dv_base=dv_base, shared=resources.matmul)
    gamma_ub = resources.gamma_ub
    tmp_delta = resources.tmp_delta.flatten()[0:dv_base * half_dk,].reshape((dv_base, half_dk))
    s2_vector = StageTwoVector(u_row_block=u_row_block, dv_base=dv_base, shared=resources.vector)
    if block_idx < logical_core_num and item_start < item_end:
        seed_resources.produce_seed_identity(resources.u_l1, subblock_idx)
        identity_seed = resources.u_l1.next_read()[0:CHUNK_SIZE, 0:CHUNK_SIZE]
        for item in range(item_start, item_end):
            head_id, dv_idx = idx2crd(item, [head_count, num_dv_base])
            seq_idx = head_base + head_id
            state_head_idx = seq_idx
            actual_state_batch = dtypes.int64(state_batch)
            if state_batch < 0:
                state_heads = gm_state_out.shape[1]
                actual_state_batch = seq_idx // state_heads
                state_head_idx = seq_idx - actual_state_batch * state_heads
            write_state_ref = gm_state_out[actual_state_batch, state_head_idx, None, None]
            first_linear = workspace_task_base + seq_idx * eff_group
            first_w_chunk = tile_slice(gm_w, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_q_chunk = tile_slice(gm_q_decayed, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (first_linear, 0))
            first_gamma_col_full = tile_slice(gm_gamma, (SUPPORTED_HEAD_DIM, 1), (first_linear, 0))
            first_gamma_col = tile_slice(first_gamma_col_full, (half_dk, 1), (subblock_idx, 0))
            first_u_tile_full = tile_slice(gm_U, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_u_tile = tile_slice(first_u_tile_full, (CHUNK_SIZE, dv_base), (0, dv_idx))
            s2_matmul.load_k_cumdecay(w_l1, first_w_chunk)
            s2_matmul.load_q_decayed(q_l1, first_q_chunk)
            s2_matmul.load_k_restored(k_restored_l1, first_k_restored_chunk)
            s2_matmul.load_mqk(mqk_l1, first_mqk_tile)
            if group_start == 0:
                in_state_ref = gm_state_in[actual_state_batch, state_head_idx, None, None]
                first_state_rows = tile_slice(in_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                s2_vector.load_initial_state_and_write_l1(first_state_rows, state_l1, subblock_idx)
            else:
                first_state_rows = tile_slice(write_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                s2_vector.load_initial_state_and_write_l1(first_state_rows, state_l1, subblock_idx)
            s2_vector.load_gamma_col(gamma_ub, first_gamma_col)
            seed_resources.load_u_pre(first_u_tile)
            for chunk_id in range(0, group_count):
                k = group_start + chunk_id
                linear = workspace_task_base + seq_idx * eff_group + chunk_id
                valid_rows = CHUNK_SIZE
                if k + 1 == chunks_total:
                    valid_rows = seq_len - k * CHUNK_SIZE
                o_chunk = _o_head_chunk_tile(gm_O, seq_idx, k, dv_base, dv_idx, valid_rows)
                if chunk_id + 1 < group_count:
                    next_linear = linear + 1
                    next_q_chunk = tile_slice(gm_q_decayed, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_w_chunk = tile_slice(gm_w, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_gamma_col_full = tile_slice(gm_gamma, (SUPPORTED_HEAD_DIM, 1), (next_linear, 0))
                    next_gamma_col = tile_slice(next_gamma_col_full, (half_dk, 1), (subblock_idx, 0))
                    s2_matmul.load_q_decayed(q_l1, next_q_chunk)
                    s2_matmul.load_k_cumdecay(w_l1, next_w_chunk)
                    s2_vector.load_gamma_col(gamma_ub, next_gamma_col)
                    next_u_tile_full = tile_slice(gm_U, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_u_tile = tile_slice(next_u_tile_full, (CHUNK_SIZE, dv_base), (0, dv_idx))
                    seed_resources.load_u_pre(next_u_tile)
                    next_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (next_linear, 0))
                    s2_matmul.load_k_restored(k_restored_l1, next_k_restored_chunk)
                    s2_matmul.load_mqk(mqk_l1, next_mqk_tile)
                s2_matmul.load_state(state_l1)
                s2_matmul.seed_u_pre_fp32(seed_resources.u_pre_l1, identity_seed)
                s2_matmul.accumulate_w_state_seed(w_l1)
                s2_matmul.publish_seeded_u(u_l1)
                s2_matmul.compute_q_state(q_l1)
                s2_matmul.load_k_restored_operand(k_restored_l1, valid_rows)
                s2_matmul.load_mqk_operand(mqk_l1, valid_rows)
                u_slot = u_l1.next_read()
                s2_matmul.update_state(u_slot, valid_rows)
                s2_matmul.store_state_delta(tmp_delta)
                s2_matmul.accumulate_mqk_u(u_slot, valid_rows)
                s2_matmul.store_output(o_chunk)
                if chunk_id + 1 < group_count:
                    s2_vector.update_and_publish_state(tmp_delta, gamma_ub, state_l1, subblock_idx)
                else:
                    s2_vector.scale_and_add_delta(tmp_delta, gamma_ub)
                    state_rows = tile_slice(write_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                    s2_vector.store_state_to_gm(state_rows)


@jit
def _run_stage2_round(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata, *, dv_base: int, value_heads, active_batch_num, batch_idx_base, storage_batch_idx_base, token_start_base, valid_seq_len_base, chunk_start_base, chunk_num_base, stage1_task_prefix_base, stage2_task_prefix_base, stage2_core_start, stage2_core_end, logical_core_num, resources):
    for active_batch_idx in range(0, active_batch_num):
        prefix_start = gm_metadata[stage2_task_prefix_base + active_batch_idx]
        prefix_end = gm_metadata[stage2_task_prefix_base + active_batch_idx + 1]
        intersection_start = stage2_core_start
        if intersection_start < prefix_start:
            intersection_start = prefix_start
        intersection_end = stage2_core_end
        if intersection_end > prefix_end:
            intersection_end = prefix_end
        item_start = 0
        item_end = 0
        if intersection_start < intersection_end:
            item_start = intersection_start - prefix_start
            item_end = intersection_end - prefix_start
        logical_batch = gm_metadata[batch_idx_base + active_batch_idx]
        storage_batch = gm_metadata[storage_batch_idx_base + active_batch_idx]
        token_start = gm_metadata[token_start_base + active_batch_idx]
        seq_len = dtypes.int64(gm_metadata[valid_seq_len_base + active_batch_idx])
        group_start = gm_metadata[chunk_start_base + active_batch_idx]
        chunk_num_per_group = gm_metadata[chunk_num_base + active_batch_idx]
        chunks_total = (seq_len + (CHUNK_SIZE - 1)) // CHUNK_SIZE
        token_stop = token_start + seq_len
        o = gm_o[storage_batch, None, token_start:token_stop, None]
        workspace_slot_start = gm_metadata[stage1_task_prefix_base + active_batch_idx]
        if const_expr(dv_base >= 64):
            seed_resources = _StageTwoSeedResources(dv_base=dv_base)
            if seq_len % CHUNK_SIZE == 0:
                _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch, seed_resources=seed_resources)
            elif seq_len >= 2048:
                _run_stage2_prefill_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch, seed_resources=seed_resources)
            else:
                _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch)
        else:
            _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch)


@jit
def _run_stage2_dynamic(
    gm_k_restored,
    gm_gamma,
    gm_q_decayed,
    gm_w,
    gm_u,
    gm_o,
    gm_state_in,
    gm_state_out,
    gm_mqk,
    gm_metadata,
    *,
    dv_splits_num,
    value_heads,
    active_batch_num,
    batch_idx_base,
    storage_batch_idx_base,
    token_start_base,
    valid_seq_len_base,
    chunk_start_base,
    chunk_num_base,
    stage1_task_prefix_base,
    stage2_task_prefix_base,
    stage2_core_start,
    stage2_core_end,
    logical_core_num,
):
    resources = _StageTwoResources()
    if dv_splits_num == 1:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=128, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 2:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=64, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 4:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=32, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    else:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=16, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )


@jit
def _run_staged_serial(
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
):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if (
        gm_metadata[HEADER_MAGIC] == MAGIC
        and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
        and (metadata_status == STATUS_OK)
        and (metadata_core_num == block_num)
        and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED)
    ):
        stage12_round_num = gm_metadata[HEADER_STAGE12_ROUND_NUM]
        for global_round_idx in range(0, stage12_round_num):
            record = gm_metadata[HEADER_WORDS + global_round_idx]
            active_batch_num = gm_metadata[record + 1]
            batch_idx_base = record + 2
            storage_batch_idx_base = batch_idx_base + active_batch_num
            token_start_base = storage_batch_idx_base + active_batch_num
            valid_seq_len_base = token_start_base + active_batch_num
            group_num_index = valid_seq_len_base + active_batch_num
            chunk_start_base = group_num_index + 1
            chunk_num_base = chunk_start_base + active_batch_num
            stage1_task_prefix_base = chunk_num_base + active_batch_num
            stage1_core_ranges_base = stage1_task_prefix_base + active_batch_num + 1
            dv_splits_num_base = stage1_core_ranges_base + MAX_AIC_CORES * 2
            stage2_task_prefix_base = dv_splits_num_base + active_batch_num
            stage2_core_ranges_base = stage2_task_prefix_base + active_batch_num + 1
            stage1_core_range_word = stage1_core_ranges_base + block_idx * 2
            stage1_core_start = gm_metadata[stage1_core_range_word]
            stage1_core_end = gm_metadata[stage1_core_range_word + 1]
            for active_batch_idx in range(0, active_batch_num):
                prefix_start = gm_metadata[stage1_task_prefix_base + active_batch_idx]
                prefix_end = gm_metadata[stage1_task_prefix_base + active_batch_idx + 1]
                intersection_start = stage1_core_start
                if intersection_start < prefix_start:
                    intersection_start = prefix_start
                intersection_end = stage1_core_end
                if intersection_end > prefix_end:
                    intersection_end = prefix_end
                task_start = 0
                task_end = 0
                if intersection_start < intersection_end:
                    task_start = intersection_start - prefix_start
                    task_end = intersection_end - prefix_start
                storage_batch = gm_metadata[storage_batch_idx_base + active_batch_idx]
                token_start = gm_metadata[token_start_base + active_batch_idx]
                seq_len = dtypes.int64(gm_metadata[valid_seq_len_base + active_batch_idx])
                group_start = gm_metadata[chunk_start_base + active_batch_idx]
                chunk_num_per_group = gm_metadata[chunk_num_base + active_batch_idx]
                chunks_total = (seq_len + (CHUNK_SIZE - 1)) // CHUNK_SIZE
                tail_rows = seq_len - (chunks_total - 1) * CHUNK_SIZE
                tail_group = group_start + chunk_num_per_group == chunks_total
                token_stop = token_start + seq_len
                k = gm_K[storage_batch, None, token_start:token_stop, None]
                v = gm_V[storage_batch, None, token_start:token_stop, None]
                q = gm_Q[storage_batch, None, token_start:token_stop, None]
                beta = gm_beta[storage_batch, None, token_start:token_stop, None]
                gate = gm_g[storage_batch, None, token_start:token_stop, None]
                value_heads = v.shape[1]
                _run_stage1_body(
                    tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed,
                    gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads,
                    chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num,
                    task_start, task_end, scale_value, lower_bound, vector_type=vector_type,
                )
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic(
                gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata,
                dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num,
                batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base,
                token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base,
                chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
                stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
                stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num,
            )
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()


@jit
def run_staged_flash_kda(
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
):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)


@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="flash_kda", op_type="FlashKDA",
        inputs=("gm_K", "gm_V", "gm_Q", "gm_beta", "gm_g", "gm_A_log", "gm_dt_bias", "gm_state_in", "gm_metadata",),
        outputs=("gm_O",), inouts=("gm_state_out",),
    ),
)
class flash_kda_tail_kernel:
    def __init__(self, vector_type=StageOneVector, guard_padded=False):
        self.vector_type = vector_type
        self.guard_padded = guard_padded

    def __call__(
        self,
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
    ):
        block_num = get_block_num()
        if (
            gm_metadata[HEADER_MAGIC] == MAGIC
            and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
            and (gm_metadata[HEADER_STATUS] == STATUS_OK)
            and (gm_metadata[HEADER_CORE_NUM] == block_num)
            and (
                gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED
                or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT
                or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED
            )
        ):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                if const_expr(self.guard_padded):
                    if gm_metadata[HEADER_HAS_CU] == 1:
                        onchip_rewind(reset_sync_id=True)
                        run_staged_flash_kda(
                            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                            scale_value, lower_bound, vector_type=StageOneVector,
                        )
                    else:
                        onchip_rewind(reset_sync_id=True)
                        run_staged_flash_kda(
                            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                            scale_value, lower_bound, vector_type=self.vector_type,
                        )
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_staged_flash_kda(
                        gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                        gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                        scale_value, lower_bound, vector_type=self.vector_type,
                    )
            elif selected_template == TEMPLATE_WARPED:
                if const_expr(self.guard_padded):
                    if gm_metadata[HEADER_HAS_CU] == 1:
                        onchip_rewind(reset_sync_id=True)
                        run_warped_flash_kda(
                            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                            scale_value, lower_bound, vector_type=StageOneVector,
                        )
                    else:
                        onchip_rewind(reset_sync_id=True)
                        run_warped_flash_kda(
                            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                            scale_value, lower_bound, vector_type=self.vector_type,
                        )
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(
                        gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
                        gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata,
                        scale_value, lower_bound, vector_type=self.vector_type,
                    )
            else:
                onchip_rewind(reset_sync_id=True)
                run_persistent_flash_kda(
                    gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias, gm_identity16, gm_qk_exchange,
                    gm_O, gm_state_out, gm_metadata, scale_value, lower_bound,
                )
