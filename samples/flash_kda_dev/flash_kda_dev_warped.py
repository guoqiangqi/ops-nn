"""Warped producer/consumer scheduling using the shared C64 resources."""
from cannbotdsl.lang.constexpr import const_expr
__all__ = ['run_warped_flash_kda']
from cannbotdsl import PIPE, Tensor, dtypes
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.scalar import cube_store_bypass
from cannbotdsl.ops.sync import cube_sync_block_wait, cube_sync_pipe, onchip_rewind, vec_sync_block_arrive
from cannbotdsl.tensor import tile_slice
from .flash_kda_dev_metadata import ABI_VERSION, FOCUS_HEADS, HEADER_ABI_VERSION, HEADER_BATCH, HEADER_CHUNK_TASK_NUM, HEADER_CORE_NUM, HEADER_MAGIC, HEADER_STAGE12_ROUND_NUM, HEADER_STATUS, HEADER_TEMPLATE, MAGIC, MAX_AIC_CORES, MAX_LAUNCH_CORES, PIPELINED_GROUP_CHUNKS, PIPELINED_PRODUCER_CORES, PIPELINED_WINDOW_CHUNKS, STATUS_OK, TEMPLATE_WARPED, WARPED_GROUP_CHUNKS, WARPED_PRODUCER_CORES, WARPED_SEQUENCE_LENGTH, WARPED_VALUE_SPLITS, WARPED_WORDS, WARPED_STREAM_WORDS, WORKSPACE_SLOTS
from .flash_kda_dev_staged import (
    Array,
    CHUNK_SIZE,
    D_HALF,
    MemLoc,
    RingBuffer,
    STAGE2_BOUNDARY_FLAG_ID,
    SUPPORTED_HEAD_DIM,
    StageOneMatmul,
    StageOneVector,
    StageTwoMatmul,
    StageTwoVector,
    VL,
    WARPED_FLAG_WORDS,
    _STAGE_BOUNDARY_AIC_AIV_FLAG_OFFSET,
    _STAGE_BOUNDARY_AIC_FLAG_OFFSET,
    _StageTwoResources,
    _o_head_chunk_tile,
    _rewind_buffers,
    _warped_clear_flags,
    _warped_pair_finish,
    _warped_publish_window,
    copy_options,
    cube_sync_all,
    cube_sync_block_arrive,
    get_system_cycle,
    idx2crd,
    is_aiv,
    make_layout,
    mem_copy,
    vec_sync_all,
    vec_sync_block_wait,
)

class _StageOneWindowResources:

    def __init__(self, *, scale_value, subblock_idx, unit_flags=True):
        self.stage1_matmul = StageOneMatmul(unit_flags=unit_flags)
        self.vector = StageOneVector(scale_value=scale_value, subblock_idx=subblock_idx)
        self.task_indices = Array(dtypes.int64, 2)
        self.task_valid_row_counts = Array(dtypes.int64, 2)

@jit
def _run_stage1_window_body(tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta_brc, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U_pre, gm_w, gm_identity16, workspace_task_base: int, batch: int, head_count: int, chunks_total: int, seq_len: int, head_base: int, group_start: int, group_count: int, eff_group: int, active_core_num: int, task_start: int, task_end: int, scale_value: float, lower_bound: float, progress_flags=None, progress_index=0, window_progress=False, continuous=False, sequence_groups=0, producer_index=0, stream_groups=False, release_splits=1, resources=None, initial_bank_seed=0, constants_initialized=False):
    """Chunk Kimi Delta Attention Stage1。

    Stage1 对每个 chunk 计算 K_inv、K_decayed、Q_decayed 和 beta 加权的 KKT 下三角矩阵，
    使用 Neumann 展开求解块内三角系统，生成 Mqk、U_pre、W、K_restored 和 gamma_C。

    计算 [head_base, head_base+head_count) 这些(平铺后)head 一组 chunk 的 StageOne workspace。
    输入保持原始 (B, N, S, D)；用 idx2crd 把平铺 head 反解回 (batch, head) 再 2D 索引（免 reshape）。"""
    subblock_idx = get_subblock_id()
    block_idx = get_block_idx()
    batch_count = gm_K.shape[0]
    value_head_count = gm_V.shape[1]
    key_head_count = gm_K.shape[1]
    heads_per_key_head = value_head_count // key_head_count
    launch_core_limit = get_block_num() if stream_groups else active_core_num
    bank_seed = initial_bank_seed
    if block_idx < launch_core_limit:
        if const_expr(resources is None):
            stage1_matmul = StageOneMatmul(unit_flags=stream_groups)
            vector = StageOneVector(scale_value=scale_value, subblock_idx=subblock_idx)
            task_indices = Array(dtypes.int64, 2)
            task_valid_row_counts = Array(dtypes.int64, 2)
        else:
            stage1_matmul = resources.stage1_matmul
            vector = resources.vector
            task_indices = resources.task_indices
            task_valid_row_counts = resources.task_valid_row_counts
        if const_expr(constants_initialized):
            identity = stage1_matmul.packed_identity_l1
        else:
            identity = stage1_matmul.prepare_packed64_identity_l1(gm_identity16)
            stage1_matmul.zero_half_l1(stage1_matmul.zero_l1)
        window_size = PIPELINED_WINDOW_CHUNKS if stream_groups else 8
        window_count = 1
        if const_expr(progress_flags is not None):
            if window_progress:
                window_count = (group_count + window_size - 1) // window_size
        first_task = task_start
        bank_seed = task_start
        if const_expr(resources is not None):
            first_task = initial_bank_seed
            bank_seed = initial_bank_seed
        pipeline_tick = 0
        issued_task_count = 0
        pending_window_end = 0
        pending_group = 0
        work_windows = window_count
        if const_expr(stream_groups):
            work_windows = window_count * sequence_groups
        loop_count = work_windows
        if const_expr(continuous):
            loop_count = work_windows + 1
        for iteration in range(0, loop_count):
            group = 0
            window_index = iteration
            if const_expr(stream_groups):
                group = iteration // window_count
                window_index = iteration % window_count
                tasks_per_group = head_count * group_count
                bias = group * (tasks_per_group % active_core_num) % active_core_num
                task_start = (producer_index * tasks_per_group + bias) // active_core_num
                task_end = ((producer_index + 1) * tasks_per_group + bias) // active_core_num
                if window_index == 0 and group >= 2 and (iteration < work_windows):
                    first_head = task_start // group_count
                    end_head = (task_end + group_count - 1) // group_count
                    _warped_wait_all(progress_flags, 2 * active_core_num + group % 2 * (head_count * release_splits) + first_head * release_splits, (end_head - first_head) * release_splits, group - 1, monotone=True)
            launch_first = task_start
            launch_second = task_end
            first_tasks = task_end - task_start
            window_tasks = first_tasks
            window_end = group_count
            if const_expr(progress_flags is not None):
                if window_progress:
                    window_start = window_index * window_size
                    window_end = min(window_start + window_size, group_count)
                    head_first = task_start // group_count * group_count
                    head_next = head_first + group_count
                    launch_first = max(task_start, head_first + window_start)
                    limit_first = min(task_end, head_first + window_end)
                    first_tasks = max(0, limit_first - launch_first)
                    launch_second = head_next + window_start
                    limit_second = min(task_end, head_next + window_end)
                    window_tasks = first_tasks + max(0, limit_second - launch_second)
            delayed_bank_seed = bank_seed
            if const_expr(continuous):
                delayed_bank_seed = first_task
                if iteration == work_windows:
                    window_tasks = 0
            else:
                pipeline_tick = 0
                issued_task_count = 0
            qk_halves_prefetched = False
            for issue_offset in range(0, window_tasks):
                local_task_index = launch_first + issue_offset
                if issue_offset >= first_tasks:
                    local_task_index = launch_second + issue_offset - first_tasks
                current_local_head_index = local_task_index // group_count
                current_group_chunk_index = local_task_index - current_local_head_index * group_count
                current_chunk_index = group_start + group * group_count + current_group_chunk_index
                current_global_head_index = head_base + current_local_head_index
                current_batch_index, current_value_head_index = idx2crd(current_global_head_index, [batch_count, value_head_count])
                current_query_key_head_index = current_value_head_index // heads_per_key_head
                current_valid_rows = CHUNK_SIZE
                if tail_group:
                    if current_group_chunk_index + 1 == group_count:
                        current_valid_rows = tail_rows
                buffer_parity = (bank_seed + issue_offset) % 2
                vector.issue_raw_gate(gm_g, gm_A_log, gm_dt_bias, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows, buffer_parity)
                if not qk_halves_prefetched:
                    vector.issue_qk_local_halves(gm_Q, gm_K, current_batch_index, current_query_key_head_index, current_chunk_index, current_valid_rows, buffer_parity)
                else:
                    vector.notify_qk_local_halves_ready()
                if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
                    delayed_task_slot = (pipeline_tick - 1) % 2
                    delayed_task_index = task_indices[delayed_task_slot]
                    local_head_index = delayed_task_index // group_count
                    group_chunk_index = delayed_task_index - local_head_index * group_count
                    chunk_index = group_start + group_chunk_index
                    global_head_index = head_base + local_head_index
                    batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
                    buffer_parity = (delayed_bank_seed + pipeline_tick - 1) % 2
                    delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
                    vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
                    vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
                    negative_lower_matrix, identity_matrix, neumann_scratch = stage1_matmul.load_packed64_diagonal_inputs_from_l1_handoff(stage1_matmul.neumann_power_handoff_l1, identity)
                    second_power, packed_inverse = stage1_matmul.neumann_diag_power2_update(negative_lower_matrix, identity_matrix, neumann_scratch)
                    fourth_power, packed_inverse = stage1_matmul.neumann_diag_power4_update(second_power, packed_inverse)
                    packed_inverse = stage1_matmul.neumann_diag_power8_update(fourth_power, packed_inverse)
                    packed_inverse = stage1_matmul.compose_diagonal32_for_compact_inverse(neumann_scratch, packed_inverse)
                    stage1_matmul.compose_compact_left_lower_inverse(neumann_scratch, packed_inverse)
                vector.issue_beta_weighted_v(gm_V, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows)
                task_write_slot = pipeline_tick % 2
                task_indices[task_write_slot] = dtypes.int64(local_task_index)
                task_valid_row_counts[task_write_slot] = dtypes.int64(current_valid_rows)
                local_head_index = current_local_head_index
                group_chunk_index = current_group_chunk_index
                chunk_index = current_chunk_index
                global_head_index = current_global_head_index
                batch_index = current_batch_index
                value_head_index = current_value_head_index
                workspace_task_index = workspace_task_base + (group % 2 * head_count + global_head_index) * eff_group + group_chunk_index
                buffer_parity = (bank_seed + issue_offset) % 2
                vector.finish_and_publish_qk_partials(gm_qk_exchange, block_idx, current_valid_rows, buffer_parity)
                vector.issue_peer_qk_partials(gm_qk_exchange, block_idx)
                gate_cumsum_dhalf = vector.activate_issued_gate(lower_bound, current_valid_rows, buffer_parity)
                normalized_k_dhalf, normalized_q_dhalf = vector.finish_qk_partial_exchange(buffer_parity)
                vector.issue_raw_beta(gm_beta_brc, batch_index, value_head_index, chunk_index, current_valid_rows)
                decayed_q_dhalf, gate_cumsum_dhalf, normalized_k_dhalf, normalized_q_dhalf = vector.prepare_normalized_chunk_inputs(normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity)
                vector.store_q_decayed_scratch(gm_q_decayed, workspace_task_index, decayed_q_dhalf)
                if issue_offset + 1 < window_tasks:
                    next_local_task_index = launch_first + issue_offset + 1
                    if issue_offset + 1 >= first_tasks:
                        next_local_task_index = launch_second + issue_offset + 1 - first_tasks
                    next_local_head_index = next_local_task_index // group_count
                    next_group_chunk_index = next_local_task_index - next_local_head_index * group_count
                    next_chunk_index = group_start + group * group_count + next_group_chunk_index
                    next_global_head_index = head_base + next_local_head_index
                    next_batch_index, next_value_head_index = idx2crd(next_global_head_index, [batch_count, value_head_count])
                    next_query_key_head_index = next_value_head_index // heads_per_key_head
                    next_valid_rows = CHUNK_SIZE
                    if tail_group:
                        if next_group_chunk_index + 1 == group_count:
                            next_valid_rows = tail_rows
                    next_buffer_parity = (bank_seed + issue_offset + 1) % 2
                    vector.prefetch_qk_local_halves(gm_Q, gm_K, next_batch_index, next_query_key_head_index, next_chunk_index, next_valid_rows, next_buffer_parity)
                    qk_halves_prefetched = True
                else:
                    qk_halves_prefetched = False
                if scale_value >= -0.125 and scale_value <= 0.125 and (lower_bound >= -5.0):
                    stage1_matmul.compute_shared_per_d_scores(vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf)
                else:
                    vector.build_per_d_left_k_and_decay(normalized_k_dhalf, gate_cumsum_dhalf, 0, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_k(vector.l1_per_d_operand)
                    vector.build_per_d_left_q_from_decay(normalized_q_dhalf, 0, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_q(vector.l1_per_d_operand)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 0, 0, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(0, 0, right)
                    stage1_matmul.mm_per_d_mqk(0, 0, right)
                    vector.build_per_d_left_k_and_decay(normalized_k_dhalf, gate_cumsum_dhalf, 1, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_k(vector.l1_per_d_operand)
                    vector.build_per_d_left_q_from_decay(normalized_q_dhalf, 1, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_q(vector.l1_per_d_operand)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 1, 0, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(1, 0, right)
                    stage1_matmul.mm_per_d_mqk(1, 0, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 1, 1, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(1, 1, right)
                    stage1_matmul.mm_per_d_mqk(1, 1, right)
                    vector.build_per_d_left_k_and_decay(normalized_k_dhalf, gate_cumsum_dhalf, 2, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_k(vector.l1_per_d_operand)
                    vector.build_per_d_left_q_from_decay(normalized_q_dhalf, 2, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_q(vector.l1_per_d_operand)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 2, 0, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(2, 0, right)
                    stage1_matmul.mm_per_d_mqk(2, 0, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 2, 1, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(2, 1, right)
                    stage1_matmul.mm_per_d_mqk(2, 1, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 2, 2, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(2, 2, right)
                    stage1_matmul.mm_per_d_mqk(2, 2, right)
                    vector.build_per_d_left_k_and_decay(normalized_k_dhalf, gate_cumsum_dhalf, 3, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_k(vector.l1_per_d_operand)
                    vector.build_per_d_left_q_from_decay(normalized_q_dhalf, 3, vector.l1_per_d_operand)
                    stage1_matmul.load_per_d_left_q(vector.l1_per_d_operand)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 3, 0, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(3, 0, right)
                    stage1_matmul.mm_per_d_mqk(3, 0, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 3, 1, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(3, 1, right)
                    stage1_matmul.mm_per_d_mqk(3, 1, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 3, 2, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(3, 2, right)
                    stage1_matmul.mm_per_d_mqk(3, 2, right)
                    vector.build_per_d_right(normalized_k_dhalf, gate_cumsum_dhalf, 3, 3, vector.l1_per_d_operand)
                    right = stage1_matmul.load_per_d_right_k(vector.l1_per_d_operand)
                    stage1_matmul.mm_per_d_kkt(3, 3, right)
                    stage1_matmul.mm_per_d_mqk(3, 3, right)
                stage1_matmul.finish_per_d_kkt(vector.ub_kkt)
                vector.activate_issued_beta(current_valid_rows)
                stage1_matmul.finish_per_d_mqk(vector.ub_mqk)
                issued_task_count = issued_task_count + 1
                if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
                    delayed_task_slot = (pipeline_tick - 1) % 2
                    delayed_task_index = task_indices[delayed_task_slot]
                    local_head_index = delayed_task_index // group_count
                    group_chunk_index = delayed_task_index - local_head_index * group_count
                    workspace_task_index = (head_base + local_head_index + pending_group % 2 * head_count) * eff_group + group_chunk_index + workspace_task_base
                    buffer_parity = (delayed_bank_seed + pipeline_tick - 1) % 2
                    log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
                    vector.store_restored_state_inputs(gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity)
                    stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)
                if const_expr(continuous and progress_flags is not None):
                    if window_progress and pipeline_tick >= 1 and (pending_window_end != window_end or pending_group != group):
                        _warped_publish_window(progress_flags, progress_index + pending_group % 2 * active_core_num, group_start + pending_group * group_count + pending_window_end)
                    pending_window_end = window_end
                    pending_group = group
                pipeline_tick = pipeline_tick + 1
            drain_here = True
            if const_expr(continuous):
                drain_here = iteration == work_windows
            if drain_here and pipeline_tick >= 1 and (pipeline_tick - 1 < issued_task_count):
                delayed_task_slot = (pipeline_tick - 1) % 2
                delayed_task_index = task_indices[delayed_task_slot]
                local_head_index = delayed_task_index // group_count
                group_chunk_index = delayed_task_index - local_head_index * group_count
                chunk_index = group_start + group_chunk_index
                global_head_index = head_base + local_head_index
                batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
                workspace_task_index = workspace_task_base + (pending_group % 2 * head_count + global_head_index) * eff_group + group_chunk_index
                buffer_parity = (delayed_bank_seed + pipeline_tick - 1) % 2
                delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
                vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
                vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
                negative_lower_matrix, identity_matrix, neumann_scratch = stage1_matmul.load_packed64_diagonal_inputs_from_l1_handoff(stage1_matmul.neumann_power_handoff_l1, identity)
                second_power, packed_inverse = stage1_matmul.neumann_diag_power2_update(negative_lower_matrix, identity_matrix, neumann_scratch)
                fourth_power, packed_inverse = stage1_matmul.neumann_diag_power4_update(second_power, packed_inverse)
                packed_inverse = stage1_matmul.neumann_diag_power8_update(fourth_power, packed_inverse)
                packed_inverse = stage1_matmul.compose_diagonal32_for_compact_inverse(neumann_scratch, packed_inverse)
                stage1_matmul.compose_compact_left_lower_inverse(neumann_scratch, packed_inverse)
                log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
                vector.store_restored_state_inputs(gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity)
                stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)
            if const_expr(progress_flags is not None):
                if const_expr(continuous):
                    if window_progress and drain_here and (pipeline_tick > 0):
                        _warped_publish_window(progress_flags, progress_index + pending_group % 2 * active_core_num, group_start + pending_group * group_count + pending_window_end)
                elif window_progress:
                    _warped_publish_window(progress_flags, progress_index, group_start + window_end)
            bank_seed = bank_seed + window_tasks
    return bank_seed

@jit
def _stage2_prefetch_chunk(s2_matmul, s2_vector, q_l1, w_l1, k_restored_l1, mqk_l1, gamma_ub, gm_q_decayed, gm_w, gm_k_restored, gm_Mqk, gm_U, gm_gamma, next_linear, dv_base, dv_idx, subblock_idx):
    half_dk = D_HALF
    next_q_chunk = tile_slice(gm_q_decayed, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
    next_w_chunk = tile_slice(gm_w, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
    next_gamma_col_full = tile_slice(gm_gamma, (SUPPORTED_HEAD_DIM, 1), (next_linear, 0))
    next_gamma_col = tile_slice(next_gamma_col_full, (half_dk, 1), (subblock_idx, 0))
    s2_matmul.load_q_decayed(q_l1, next_q_chunk)
    s2_matmul.load_k_cumdecay(w_l1, next_w_chunk)
    s2_vector.load_gamma_col(gamma_ub, next_gamma_col)
    next_u_tile_full = tile_slice(gm_U, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
    next_u_tile = tile_slice(next_u_tile_full, (CHUNK_SIZE, dv_base), (0, dv_idx))
    s2_vector.issue_u_rows(next_u_tile, subblock_idx)
    next_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
    next_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (next_linear, 0))
    s2_matmul.load_k_restored(k_restored_l1, next_k_restored_chunk)
    s2_matmul.load_mqk(mqk_l1, next_mqk_tile)

def _stage_boundary_reset(flag_id: int, *, rewind_allocations: bool = True):
    cube_sync_all()
    vec_sync_all()
    aiv_ready_flag_id = flag_id
    aic_ready_flag_id = flag_id + _STAGE_BOUNDARY_AIC_FLAG_OFFSET
    aic_aiv_ready_flag_id = flag_id + _STAGE_BOUNDARY_AIC_AIV_FLAG_OFFSET
    vec_sync_block_arrive(PIPE.MTE3, aiv_ready_flag_id, mode=2)
    cube_sync_block_wait(PIPE.S, aiv_ready_flag_id, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, aic_ready_flag_id, mode=0)
    cube_sync_block_wait(PIPE.S, aic_ready_flag_id, mode=0)
    cube_sync_block_arrive(PIPE.MTE3, aic_aiv_ready_flag_id, mode=2)
    vec_sync_block_wait(PIPE.S, aic_aiv_ready_flag_id, mode=2)
    if const_expr(rewind_allocations):
        _rewind_buffers()

@jit
def _warped_wait_all(flags, start, count, generation, *, monotone=False):
    if is_aiv():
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
                value = current[local_start + offset]
                if const_expr(monotone):
                    if value >= dtypes.int32(generation):
                        matched = matched + 1
                elif value == dtypes.int32(generation):
                    matched = matched + 1
            if matched != count:
                pause_start = get_system_cycle()
                while get_system_cycle() - pause_start < 1024:
                    pass
    vec_sync_block_arrive(PIPE.MTE2, 4, mode=2)
    cube_sync_block_wait(PIPE.S, 4, mode=2)

@jit
def _warped_wait_task_window(flags, base, producers, heads, head, group_start, group_count, chunk, *, window_size=8, balance_load=False):
    end = min(chunk + window_size, group_count)
    total = heads * group_count
    first_task = head * group_count + chunk
    end_task = head * group_count + end
    bias = 0
    if balance_load:
        bias = group_start // group_count * (total % producers) % producers
    first = ((first_task + 1) * producers - 1 - bias) // total
    last = (end_task * producers + total - 1 - bias) // total
    _warped_wait_all(flags, base + first, last - first, group_start + end, monotone=True)


@jit
def _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, flags, consumer, seq_len, *, dv_base: int, resources, release_consumer_base=0, workspace_task_base=0, producer_cores: int=PIPELINED_PRODUCER_CORES, initial_window_ready=False):
    subblock = get_subblock_id()
    chunks = (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
    group_chunks = PIPELINED_GROUP_CHUNKS
    heads = gm_state_in.shape[1]
    producers = producer_cores
    splits = SUPPORTED_HEAD_DIM // dv_base
    head = consumer // splits
    dv_idx = consumer % splits
    slot_stride = heads * group_chunks
    window = PIPELINED_WINDOW_CHUNKS
    prefix_groups = seq_len // (CHUNK_SIZE * group_chunks)
    if const_expr(dv_base == SUPPORTED_HEAD_DIM):
        s2_matmul = StageTwoMatmul(dv_base=SUPPORTED_HEAD_DIM, shared=resources.matmul, unit_flags=True)
        s2_vector = resources.vector
        tmp_delta = resources.tmp_delta
        tmp_u_delta = resources.tmp_u_delta
    else:
        half_dk = D_HALF
        u_row_block = CHUNK_SIZE // 2
        s2_matmul = StageTwoMatmul(dv_base=dv_base, shared=resources.matmul, unit_flags=True)
        tmp_delta = resources.tmp_delta.flatten()[0:dv_base * half_dk,].reshape((dv_base, half_dk))
        tmp_u_delta = resources.tmp_u_delta.flatten()[0:u_row_block * dv_base,].reshape((u_row_block, dv_base))
        s2_vector = StageTwoVector(u_row_block=u_row_block, dv_base=dv_base, shared=resources.vector)
    state_l1 = resources.state_l1
    q_l1 = resources.q_l1
    w_l1 = resources.w_l1
    k_l1 = resources.k_restored_l1
    mqk_l1 = resources.mqk_l1
    gamma_ub = resources.gamma_ub
    u_l1 = resources.u_l1
    state_in = gm_state_in[0, head, None, None]
    state_out = gm_state_out[0, head, None, None]
    first_group_count = min(group_chunks, chunks)
    if const_expr(not initial_window_ready):
        _warped_wait_task_window(flags, 0, producers, heads, head, 0, first_group_count, 0, window_size=window, balance_load=prefix_groups > 0)
    _stage2_prefetch_chunk(s2_matmul, s2_vector, q_l1, w_l1, k_l1, mqk_l1, gamma_ub, gm_q_decayed, gm_w, gm_k_restored, gm_Mqk, gm_U, gm_gamma, workspace_task_base + head * group_chunks, dv_base, dv_idx, subblock)
    initial_rows = tile_slice(state_in, (dv_base, D_HALF), (dv_idx, subblock))
    s2_vector.load_initial_state_and_write_l1(initial_rows, state_l1, subblock)
    for k in range(0, chunks):
        group = k // group_chunks
        slot = group % 2
        chunk = k % group_chunks
        group_count = min(group_chunks, chunks - group * group_chunks)
        valid_rows = CHUNK_SIZE
        if k + 1 == chunks:
            valid_rows = seq_len - k * CHUNK_SIZE
        linear = workspace_task_base + slot * slot_stride + head * group_chunks + chunk
        next_window = (chunk + 1) % window == 0
        if k + 1 < chunks and (not next_window):
            _stage2_prefetch_chunk(s2_matmul, s2_vector, q_l1, w_l1, k_l1, mqk_l1, gamma_ub, gm_q_decayed, gm_w, gm_k_restored, gm_Mqk, gm_U, gm_gamma, linear + 1, dv_base, dv_idx, subblock)
        s2_matmul.load_w_operand(w_l1)
        s2_matmul.preload_q_operand(q_l1)
        s2_matmul.load_k_restored_operand(k_l1, CHUNK_SIZE)
        s2_matmul.load_mqk_operand(mqk_l1, CHUNK_SIZE)
        s2_matmul.load_state(state_l1)
        s2_matmul.compute_w_state()
        s2_matmul.store_u_delta(tmp_u_delta)
        s2_matmul.compute_q_state(q_l1, preloaded=True)
        s2_vector.finish_u_delta_direct_nz(u_l1, tmp_u_delta, subblock)
        u_slot = u_l1.next_read()
        s2_matmul.update_state(u_slot, CHUNK_SIZE)
        s2_matmul.store_state_delta(tmp_delta)
        if k + 1 < chunks:
            s2_vector.update_and_publish_state(tmp_delta, gamma_ub, state_l1, subblock)
        else:
            s2_vector.scale_and_add_delta(tmp_delta, gamma_ub)
            state_rows = tile_slice(state_out, (dv_base, D_HALF), (dv_idx, subblock))
            s2_vector.store_state_to_gm(state_rows)
        s2_matmul.accumulate_mqk_u(u_slot, CHUNK_SIZE)
        if const_expr(dv_base == SUPPORTED_HEAD_DIM):
            output_tile = tile_slice(gm_O[0, head, None, None], (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (k, 0))
            if valid_rows < CHUNK_SIZE:
                output_tile = output_tile[:valid_rows, :SUPPORTED_HEAD_DIM]
        else:
            output_tile = _o_head_chunk_tile(gm_O, head, k, dv_base, dv_idx, valid_rows)
        s2_matmul.store_output(output_tile)
        if chunk + 1 == group_count:
            vec_sync_block_arrive(PIPE.MTE2, 2, mode=2)
            cube_sync_block_wait(PIPE.S, 2, mode=2)
            cube_sync_pipe(PIPE.MTE2)
            release = 2 * producers + slot * (heads * splits) + consumer + release_consumer_base
            cube_store_bypass(flags.ptr(release), dtypes.int32(group + 1))
        if k + 1 < chunks and next_window:
            next_group = (k + 1) // group_chunks
            next_slot = next_group % 2
            next_chunk = (k + 1) % group_chunks
            next_group_count = min(group_chunks, chunks - next_group * group_chunks)
            _warped_wait_task_window(flags, next_slot * producers, producers, heads, head, next_group * group_chunks, next_group_count, next_chunk, window_size=window, balance_load=next_group < prefix_groups)
            next_linear = workspace_task_base + next_slot * slot_stride + head * group_chunks + next_chunk
            _stage2_prefetch_chunk(s2_matmul, s2_vector, q_l1, w_l1, k_l1, mqk_l1, gamma_ub, gm_q_decayed, gm_w, gm_k_restored, gm_Mqk, gm_U, gm_gamma, next_linear, dv_base, dv_idx, subblock)
    _warped_pair_finish()

@jit
def _finish_warped_sequence_phase(resources):
    # Selection advances cursors without accessing storage. An odd number of
    # chunks leaves these eight read/write pairs on bank one. Skip that unused
    # bank after the local completion handshake, so the next sequence starts
    # at bank zero. No DMA, FP operation, lock or notification is added.
    resources.q_l1.next_write()
    resources.q_l1.next_read()
    resources.w_l1.next_write()
    resources.w_l1.next_read()
    resources.k_restored_l1.next_write()
    resources.k_restored_l1.next_read()
    resources.mqk_l1.next_write()
    resources.mqk_l1.next_read()
    resources.state_l1.next_write()
    resources.state_l1.next_read()
    resources.u_l1.next_write()
    resources.u_l1.next_read()
    resources.gamma_ub.next_write()
    resources.gamma_ub.next_read()
    resources.vector.u_in.next_write()
    resources.vector.u_in.next_read()


@jit
def _short_warped_wave(gm_metadata, first, count, *, capacity: int=FOCUS_HEADS):
    end = first + 1
    heads = 0
    tasks = 0
    eligible = True
    for record_index in range(first, count):
        record = WARPED_WORDS + record_index * WARPED_STREAM_WORDS
        length = dtypes.int64(gm_metadata[record + 3])
        head_count = dtypes.int64(gm_metadata[record + 5])
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        if eligible and chunks <= PIPELINED_WINDOW_CHUNKS and heads + head_count <= capacity:
            heads = heads + head_count
            tasks = tasks + head_count * chunks
            end = record_index + 1
        else:
            eligible = False
    return end, heads, tasks

@jit
def _run_short_warped_producers(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_identity16, gm_metadata, flags, first, end, tasks, producer_index, scale_value, lower_bound, resources, bank_seed, *, producer_cores: int=PIPELINED_PRODUCER_CORES):
    first_task = producer_index * tasks // producer_cores
    end_task = (producer_index + 1) * tasks // producer_cores
    had_work = False
    head_prefix = 0
    task_prefix = 0
    for stream in range(first, end):
        record = WARPED_WORDS + stream * WARPED_STREAM_WORDS
        storage_batch = dtypes.int64(gm_metadata[record + 1])
        token_start = dtypes.int64(gm_metadata[record + 2])
        seq_len = dtypes.int64(gm_metadata[record + 3])
        head_start = dtypes.int64(gm_metadata[record + 4])
        head_total = dtypes.int64(gm_metadata[record + 5])
        chunks = (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
        local_tasks = head_total * chunks
        task_start = max(0, first_task - task_prefix)
        task_end = min(local_tasks, end_task - task_prefix)
        if task_start < task_end:
            token_stop = token_start + seq_len
            head_stop = head_start + head_total
            per_key = gm_V.shape[1] // gm_K.shape[1]
            key_start = head_start // per_key
            key_stop = (head_stop - 1) // per_key + 1
            k_input = gm_K[storage_batch, key_start:key_stop, token_start:token_stop, None]
            q_input = gm_Q[storage_batch, key_start:key_stop, token_start:token_stop, None]
            v_input = gm_V[storage_batch, head_start:head_stop, token_start:token_stop, None]
            beta_input = gm_beta[storage_batch, head_start:head_stop, token_start:token_stop, None]
            gate_input = gm_g[storage_batch, head_start:head_stop, token_start:token_stop, None]
            tail_rows = seq_len - (chunks - 1) * CHUNK_SIZE
            bank_seed = _run_stage1_window_body(True, tail_rows, k_input, v_input, q_input, beta_input, gate_input, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, head_prefix * PIPELINED_GROUP_CHUNKS, 1, head_total, chunks, seq_len, 0, 0, chunks, PIPELINED_GROUP_CHUNKS, get_block_num(), task_start, task_end, scale_value, lower_bound, continuous=True, resources=resources, initial_bank_seed=bank_seed, constants_initialized=True)
            _warped_pair_finish()
            had_work = True
        head_prefix = head_prefix + head_total
        task_prefix = task_prefix + local_tasks
    if not had_work:
        _warped_pair_finish()
    cube_store_bypass(flags.ptr(producer_index), dtypes.int32(PIPELINED_WINDOW_CHUNKS))
    return bank_seed

@jit
def _run_short_warped_consumers(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, flags, consumer, first, end, total_heads, total_tasks, resources, more_waves, *, producer_cores: int=PIPELINED_PRODUCER_CORES, consumer_capacity: int=FOCUS_HEADS):
    splits = 1
    if total_heads <= consumer_capacity // 4:
        splits = 4
    elif total_heads <= consumer_capacity // 2:
        splits = 2
    head_prefix = 0
    selected = False
    task_prefix = 0
    for stream in range(first, end):
        record = WARPED_WORDS + stream * WARPED_STREAM_WORDS
        logical_batch = dtypes.int64(gm_metadata[record])
        storage_batch = dtypes.int64(gm_metadata[record + 1])
        token_start = dtypes.int64(gm_metadata[record + 2])
        seq_len = dtypes.int64(gm_metadata[record + 3])
        head_start = dtypes.int64(gm_metadata[record + 4])
        head_total = dtypes.int64(gm_metadata[record + 5])
        chunks = (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
        if consumer >= head_prefix * splits and consumer < (head_prefix + head_total) * splits:
            token_stop = token_start + seq_len
            head_stop = head_start + head_total
            output = gm_O[storage_batch, head_start:head_stop, token_start:token_stop, None]
            state_input = gm_state_in[logical_batch, head_start:head_stop, None, None]
            state_output = gm_state_out[logical_batch, head_start:head_stop, None, None]
            base = head_prefix * PIPELINED_GROUP_CHUNKS
            local_consumer = consumer - head_prefix * splits
            # The producer divides the complete wave's contiguous task list.
            # Wait only for the shards covering this head's chunks.
            head_task = task_prefix + (local_consumer // splits) * chunks
            head_end = head_task + chunks
            first_owner = ((head_task + 1) * producer_cores - 1) // total_tasks
            end_owner = (head_end * producer_cores + total_tasks - 1) // total_tasks
            _warped_wait_all(flags, first_owner, end_owner - first_owner,
                             PIPELINED_WINDOW_CHUNKS, monotone=True)
            if splits == 4:
                _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, flags, local_consumer, seq_len, dv_base=32, resources=resources, release_consumer_base=head_prefix * splits, workspace_task_base=base, producer_cores=producer_cores, initial_window_ready=True)
            elif splits == 2:
                _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, flags, local_consumer, seq_len, dv_base=64, resources=resources, release_consumer_base=head_prefix * splits, workspace_task_base=base, producer_cores=producer_cores, initial_window_ready=True)
            else:
                _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, flags, local_consumer, seq_len, dv_base=128, resources=resources, release_consumer_base=head_prefix * splits, workspace_task_base=base, producer_cores=producer_cores, initial_window_ready=True)
            if more_waves and chunks % 2 != 0:
                _finish_warped_sequence_phase(resources)
            selected = True
        head_prefix = head_prefix + head_total
        task_prefix = task_prefix + head_total * chunks
    if not selected:
        _warped_pair_finish()

@jit
def _clear_warped_flag_banks(flags, phase_words):
    _warped_clear_flags(flags[0:128,])
    if phase_words == 128:
        _warped_clear_flags(flags[128:256,])


@jit
def _run_warped_groups(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
    block_idx = get_block_idx()
    producer_core_num = dtypes.int64(gm_metadata[WARPED_PRODUCER_CORES])
    core_count = get_block_num()
    consumer_capacity = core_count - producer_core_num
    flag_phase_words = (2 * core_count + 63) // 64 * 64
    record_count = dtypes.int64(gm_metadata[HEADER_CHUNK_TASK_NUM])
    stream_count = 1
    if record_count > 0:
        stream_count = record_count
    cross_prefetch = False
    if record_count > 0 and core_count == MAX_LAUNCH_CORES and producer_core_num == PIPELINED_PRODUCER_CORES:
        first_end, first_heads, first_tasks = _short_warped_wave(gm_metadata, 0, stream_count, capacity=consumer_capacity)
        if first_end > 1 and first_end + 1 == stream_count:
            last_record = WARPED_WORDS + first_end * WARPED_STREAM_WORDS
            last_length = dtypes.int64(gm_metadata[last_record + 3])
            last_heads = dtypes.int64(gm_metadata[last_record + 5])
            if last_heads <= FOCUS_HEADS // 2 and last_length > CHUNK_SIZE * PIPELINED_WINDOW_CHUNKS:
                cross_prefetch = True
    flags = gm_qk_exchange[producer_core_num, None, None, None].flatten().view(dtype=dtypes.int32)
    is_producer = block_idx < producer_core_num
    producer_index = block_idx
    consumer = block_idx - producer_core_num
    if core_count == MAX_LAUNCH_CORES and (producer_core_num == 16 or producer_core_num == 20):
        producers_per_group = producer_core_num // 4
        lane = block_idx % 8
        is_producer = lane < producers_per_group
        producer_index = block_idx // 8 * producers_per_group + lane
        consumer = block_idx // 8 * (8 - producers_per_group) + lane - producers_per_group
    if is_producer:
        onchip_rewind(reset_sync_id=True)
        stage1_resources = _StageOneWindowResources(scale_value=scale_value, subblock_idx=get_subblock_id(), unit_flags=True)
        stage1_resources.stage1_matmul.prepare_packed64_identity_l1(gm_identity16)
        stage1_resources.stage1_matmul.zero_half_l1(stage1_resources.stage1_matmul.zero_l1)
        bank_seed = 0
        stream = 0
        while stream < stream_count:
            wave_end = stream + 1
            wave_heads = 0
            wave_tasks = 0
            workspace_base = 0
            flag_base = 0
            prefetched_wave = cross_prefetch and stream > 0
            if prefetched_wave:
                workspace_base = FOCUS_HEADS * PIPELINED_GROUP_CHUNKS
                flag_base = flag_phase_words
            active_flags = flags[flag_base:flag_base + flag_phase_words,]
            if record_count > 0:
                wave_end, wave_heads, wave_tasks = _short_warped_wave(gm_metadata, stream, stream_count, capacity=consumer_capacity)
            if wave_end > stream + 1:
                if not prefetched_wave:
                    if stream > 0:
                        _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                    if block_idx == 0:
                        _clear_warped_flag_banks(flags, flag_phase_words)
                    _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                bank_seed = _run_short_warped_producers(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_identity16, gm_metadata, active_flags, stream, wave_end, wave_tasks, producer_index, scale_value, lower_bound, stage1_resources, bank_seed, producer_cores=producer_core_num)
                stream = wave_end
            else:
                logical_batch = 0
                storage_batch = 0
                token_start = 0
                seq_len = gm_V.shape[2]
                head_start = 0
                head_total = gm_V.shape[1]
                if record_count > 0:
                    record = WARPED_WORDS + stream * WARPED_STREAM_WORDS
                    logical_batch = dtypes.int64(gm_metadata[record])
                    storage_batch = dtypes.int64(gm_metadata[record + 1])
                    token_start = dtypes.int64(gm_metadata[record + 2])
                    seq_len = dtypes.int64(gm_metadata[record + 3])
                    head_start = dtypes.int64(gm_metadata[record + 4])
                    head_total = dtypes.int64(gm_metadata[record + 5])
                token_stop = token_start + seq_len
                head_stop = head_start + head_total
                per_key = gm_V.shape[1] // gm_K.shape[1]
                key_start = head_start // per_key
                key_stop = (head_stop - 1) // per_key + 1
                k_input = gm_K[storage_batch, key_start:key_stop, token_start:token_stop, None]
                q_input = gm_Q[storage_batch, key_start:key_stop, token_start:token_stop, None]
                v_input = gm_V[storage_batch, head_start:head_stop, token_start:token_stop, None]
                beta_input = gm_beta[storage_batch, head_start:head_stop, token_start:token_stop, None]
                gate_input = gm_g[storage_batch, head_start:head_stop, token_start:token_stop, None]
                state_input = gm_state_in[logical_batch, head_start:head_stop, None, None]
                state_output = gm_state_out[logical_batch, head_start:head_stop, None, None]
                output = gm_O[storage_batch, head_start:head_stop, token_start:token_stop, None]
                chunks_total = (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
                groups_total = seq_len // (CHUNK_SIZE * PIPELINED_GROUP_CHUNKS)
                group_chunks = PIPELINED_GROUP_CHUNKS
                slot_stride = head_total * group_chunks
                batch_count = 1
                value_splits = 1
                if 4 * head_total <= consumer_capacity:
                    value_splits = 4
                elif 2 * head_total <= consumer_capacity:
                    value_splits = 2
                consumer_core_num = head_total * value_splits
                if not prefetched_wave:
                    if stream > 0:
                        _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                    if block_idx == 0:
                        _clear_warped_flag_banks(flags, flag_phase_words)
                    _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                if stream == 0 and groups_total > 0:
                    bank_seed = producer_index * slot_stride // producer_core_num
                if groups_total > 0:
                    task_start = producer_index * slot_stride // producer_core_num
                    task_end = (producer_index + 1) * slot_stride // producer_core_num
                    bank_seed = _run_stage1_window_body(False, CHUNK_SIZE, k_input, v_input, q_input, beta_input, gate_input, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, workspace_base, batch_count, head_total, chunks_total, seq_len, 0, 0, group_chunks, group_chunks, producer_core_num, task_start, task_end, scale_value, lower_bound, progress_flags=active_flags, progress_index=producer_index, window_progress=True, continuous=True, sequence_groups=groups_total, producer_index=producer_index, stream_groups=True, release_splits=value_splits, resources=stage1_resources, initial_bank_seed=bank_seed, constants_initialized=True)
                    _warped_pair_finish()
                if seq_len % (CHUNK_SIZE * group_chunks) != 0:
                    tail_group = groups_total
                    tail_slot = tail_group % 2
                    tail_start = tail_group * group_chunks
                    tail_count = chunks_total - tail_start
                    if tail_group >= 2:
                        _warped_wait_all(active_flags, 2 * producer_core_num + tail_slot * consumer_core_num, consumer_core_num, tail_group - 1, monotone=True)
                    tail_tasks = head_total * tail_count
                    task_start = producer_index * tail_tasks // producer_core_num
                    task_end = (producer_index + 1) * tail_tasks // producer_core_num
                    tail_rows = seq_len - (chunks_total - 1) * CHUNK_SIZE
                    bank_seed = _run_stage1_window_body(True, tail_rows, k_input, v_input, q_input, beta_input, gate_input, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, workspace_base + tail_slot * slot_stride, batch_count, head_total, chunks_total, seq_len, 0, tail_start, tail_count, group_chunks, producer_core_num, task_start, task_end, scale_value, lower_bound, progress_flags=active_flags, progress_index=tail_slot * producer_core_num + producer_index, window_progress=True, continuous=True, sequence_groups=1, producer_index=producer_index, stream_groups=True, release_splits=value_splits, resources=stage1_resources, initial_bank_seed=bank_seed, constants_initialized=True)
                    _warped_pair_finish()
                    cube_store_bypass(active_flags.ptr(tail_slot * producer_core_num + producer_index), dtypes.int32(chunks_total))
                stream = stream + 1
    else:
        onchip_rewind(reset_sync_id=True)
        resources = _StageTwoResources()
        stream = 0
        while stream < stream_count:
            wave_end = stream + 1
            wave_heads = 0
            wave_tasks = 0
            workspace_base = 0
            flag_base = 0
            prefetched_wave = cross_prefetch and stream > 0
            if prefetched_wave:
                workspace_base = FOCUS_HEADS * PIPELINED_GROUP_CHUNKS
                flag_base = flag_phase_words
            active_flags = flags[flag_base:flag_base + flag_phase_words,]
            if record_count > 0:
                wave_end, wave_heads, wave_tasks = _short_warped_wave(gm_metadata, stream, stream_count, capacity=consumer_capacity)
            if wave_end > stream + 1:
                if not prefetched_wave:
                    if stream > 0:
                        _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                    if block_idx == 0:
                        _clear_warped_flag_banks(flags, flag_phase_words)
                    _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                _run_short_warped_consumers(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, active_flags, consumer, stream, wave_end, wave_heads, wave_tasks, resources, wave_end < stream_count, producer_cores=producer_core_num, consumer_capacity=consumer_capacity)
                stream = wave_end
            else:
                logical_batch = 0
                storage_batch = 0
                token_start = 0
                seq_len = gm_V.shape[2]
                head_start = 0
                head_total = gm_V.shape[1]
                if record_count > 0:
                    record = WARPED_WORDS + stream * WARPED_STREAM_WORDS
                    logical_batch = dtypes.int64(gm_metadata[record])
                    storage_batch = dtypes.int64(gm_metadata[record + 1])
                    token_start = dtypes.int64(gm_metadata[record + 2])
                    seq_len = dtypes.int64(gm_metadata[record + 3])
                    head_start = dtypes.int64(gm_metadata[record + 4])
                    head_total = dtypes.int64(gm_metadata[record + 5])
                token_stop = token_start + seq_len
                head_stop = head_start + head_total
                per_key = gm_V.shape[1] // gm_K.shape[1]
                key_start = head_start // per_key
                key_stop = (head_stop - 1) // per_key + 1
                k_input = gm_K[storage_batch, key_start:key_stop, token_start:token_stop, None]
                q_input = gm_Q[storage_batch, key_start:key_stop, token_start:token_stop, None]
                v_input = gm_V[storage_batch, head_start:head_stop, token_start:token_stop, None]
                beta_input = gm_beta[storage_batch, head_start:head_stop, token_start:token_stop, None]
                gate_input = gm_g[storage_batch, head_start:head_stop, token_start:token_stop, None]
                state_input = gm_state_in[logical_batch, head_start:head_stop, None, None]
                state_output = gm_state_out[logical_batch, head_start:head_stop, None, None]
                output = gm_O[storage_batch, head_start:head_stop, token_start:token_stop, None]
                chunks_total = (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE
                groups_total = seq_len // (CHUNK_SIZE * PIPELINED_GROUP_CHUNKS)
                group_chunks = PIPELINED_GROUP_CHUNKS
                slot_stride = head_total * group_chunks
                batch_count = 1
                value_splits = 1
                if 4 * head_total <= consumer_capacity:
                    value_splits = 4
                elif 2 * head_total <= consumer_capacity:
                    value_splits = 2
                consumer_core_num = head_total * value_splits
                if not prefetched_wave:
                    if stream > 0:
                        _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                    if block_idx == 0:
                        _clear_warped_flag_banks(flags, flag_phase_words)
                    _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID, rewind_allocations=False)
                active_consumers = head_total * value_splits
                if consumer < active_consumers:
                    if value_splits == 4:
                        _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, active_flags, consumer, seq_len, dv_base=32, resources=resources, workspace_task_base=workspace_base, producer_cores=producer_core_num)
                    elif value_splits == 2:
                        _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, active_flags, consumer, seq_len, dv_base=64, resources=resources, workspace_task_base=workspace_base, producer_cores=producer_core_num)
                    else:
                        _run_warped_consumer_stream(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, output, state_input, state_output, gm_Mqk, active_flags, consumer, seq_len, dv_base=128, resources=resources, workspace_task_base=workspace_base, producer_cores=producer_core_num)
                    if stream + 1 < stream_count and chunks_total % 2 != 0:
                        _finish_warped_sequence_phase(resources)
                else:
                    _warped_pair_finish()
                stream = stream + 1




@jit
def _warped_required_workspace(gm_V, gm_metadata):
    return 2 * gm_V.shape[1] * PIPELINED_GROUP_CHUNKS


@jit
def run_warped_flash_kda(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
    core_count = get_block_num()
    if (core_count >= 2 and core_count <= MAX_AIC_CORES
            and gm_metadata.shape[0] >= WARPED_WORDS
            and gm_metadata[HEADER_MAGIC] == MAGIC
            and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
            and gm_metadata[HEADER_STATUS] == STATUS_OK
            and gm_metadata[HEADER_CORE_NUM] == get_block_num()
            and gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED
            and gm_metadata[HEADER_BATCH] == gm_state_in.shape[0]
            and gm_metadata[WARPED_GROUP_CHUNKS] == PIPELINED_GROUP_CHUNKS
            and gm_metadata[WARPED_PRODUCER_CORES] > 0
            and gm_metadata[WARPED_PRODUCER_CORES] < core_count
            and gm_metadata[WARPED_SEQUENCE_LENGTH] == gm_V.shape[2]
            and gm_Q.shape[1] == gm_K.shape[1] and gm_K.shape[1] > 0
            and gm_V.shape[1] % gm_K.shape[1] == 0
            and gm_state_in.shape[1] == gm_V.shape[1]
            and gm_state_out.shape[0] == gm_state_in.shape[0]
            and gm_state_out.shape[1] == gm_state_in.shape[1]
            and gm_w.shape[0] >= 2 * min(gm_V.shape[1], min(core_count - gm_metadata[WARPED_PRODUCER_CORES],
                                            WORKSPACE_SLOTS // (2 * PIPELINED_GROUP_CHUNKS))) * PIPELINED_GROUP_CHUNKS * CHUNK_SIZE):
        records = gm_metadata[HEADER_CHUNK_TASK_NUM]
        if ((records > 0 and gm_metadata[WARPED_VALUE_SPLITS] == 0
             and gm_metadata.shape[0] >= WARPED_WORDS + records * WARPED_STREAM_WORDS)
                or (records == 0 and gm_state_in.shape[0] == 1 and gm_V.shape[0] == 1
                    and (gm_V.shape[1] == 3 or gm_V.shape[1] == 6 or gm_V.shape[1] == 12)
                    and gm_metadata[WARPED_VALUE_SPLITS] == FOCUS_HEADS // gm_V.shape[1])):
            onchip_rewind(reset_sync_id=True)
            _run_warped_groups(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
