from __future__ import annotations
'Four-stage backward; fused recompute adds a preceding global forward phase.'
from cannbotdsl import Buffer, Constexpr, MemLoc, const_expr, dtypes
from cannbotdsl import make_layout, permute
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import create_mask, vadd, vexp, vload, vmem_bar, vmul, vmuls, vstore, vsub
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.tensor import tile_slice
try:
    from . import flash_kda_grad_metadata as _metadata
except ImportError:
    import flash_kda_grad_metadata as _metadata
if __package__:
    from . import flash_kda_grad as common
    from .flash_kda_grad import ABI_VERSION, BF16_ELEMENT_BYTES, BackwardCastVector, BetaCombineVector, CHUNK_SIZE, CUBE_TILE_ROWS, D_HALF, FP32_ELEMENT_BYTES, FusedBaseNorm, GATE_SCALAR_TRANSFER_WIDTH, HEADER_ABI_VERSION, HEADER_MAGIC, HEADER_STATUS, KEY_DIM, LANES, MAGIC, PIPE, PackMode, STATUS_OK, SUPPORTED_HEAD_DIM, StageOneCausalOperandVector, StageOneCausalResultVector, StageOneInverseMaskVector, StageOneMatmul, StageOneWyOperandVector, StageOneWyResultVector, StageTwoMatmulResources, StageTwoOutputVector, StageTwoPipelineMatmul, StageTwoReversePreVector, StageTwoVector, UnpackMode, VALUE_DIM, ValueBetaEpilogueVector, _FixedScratchSlot, _StageOneScratchScope, _cube_ring, _full_token_tile, _gate_parameter_row, _gradient_slot, _load_valid_half, _load_zero_padded, _run_single_chunk_gate_sensitivity, _stage_one_scratch, _sync_cube_vector_handoff, _tnd_chunk_index, _token_rows_tile, _zero_parameter_tile, copy_options, cube_sync_all, cube_sync_block_arrive, cube_sync_block_wait, get_block_num, load_bypass, reinterpret, update_mask, vadds, vcast, vdiv, vdups, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vload_unpack, vlog, vlts, vmaxs, vmins, vreduce_sum, vselect, vstore_first, vstore_pack
else:
    import flash_kda_grad as common
    from flash_kda_grad import ABI_VERSION, BF16_ELEMENT_BYTES, BackwardCastVector, BetaCombineVector, CHUNK_SIZE, CUBE_TILE_ROWS, D_HALF, FP32_ELEMENT_BYTES, FusedBaseNorm, GATE_SCALAR_TRANSFER_WIDTH, HEADER_ABI_VERSION, HEADER_MAGIC, HEADER_STATUS, KEY_DIM, LANES, MAGIC, PIPE, PackMode, STATUS_OK, SUPPORTED_HEAD_DIM, StageOneCausalOperandVector, StageOneCausalResultVector, StageOneInverseMaskVector, StageOneMatmul, StageOneWyOperandVector, StageOneWyResultVector, StageTwoMatmulResources, StageTwoOutputVector, StageTwoPipelineMatmul, StageTwoReversePreVector, StageTwoVector, UnpackMode, VALUE_DIM, ValueBetaEpilogueVector, _FixedScratchSlot, _StageOneScratchScope, _cube_ring, _full_token_tile, _gate_parameter_row, _gradient_slot, _load_valid_half, _load_zero_padded, _run_single_chunk_gate_sensitivity, _stage_one_scratch, _sync_cube_vector_handoff, _tnd_chunk_index, _token_rows_tile, _zero_parameter_tile, copy_options, cube_sync_all, cube_sync_block_arrive, cube_sync_block_wait, get_block_num, load_bypass, reinterpret, update_mask, vadds, vcast, vdiv, vdups, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vload_unpack, vlog, vlts, vmaxs, vmins, vreduce_sum, vselect, vstore_first, vstore_pack

class StagedReverseState:
    """Keep a value shard of FP32 dH resident throughout the reverse scan."""

    def __init__(self, scale, value_shard_rows):
        self.scale = scale
        self.value_parts = VALUE_DIM // value_shard_rows
        self.live_rows = value_shard_rows // 2
        self.cube_rows = max(CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows // 2
        self.value_rows = value_shard_rows
        resources = StageTwoMatmulResources(value_shard_rows)
        self.d_v_new_state_matmul = StageTwoPipelineMatmul(value_shard_rows, True, resources)
        self.d_state_value_matmul = StageTwoPipelineMatmul(value_shard_rows, False, resources)
        self.state_gradient = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM)))
        self.output_state_gradient = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM)))
        self.gate_last = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM)))

    @jit
    def prepare_state_update(self):
        """Decay and output-state addition need no dR.T @ W result."""
        with vf(mode='simd'):
            mask = create_mask(pattern='all')
            for key in range(0, KEY_DIM, D_HALF):
                decay = vexp(vload(self.gate_last, key), mask=mask)
                for value in drange(self.live_rows):
                    offset = value * self.state_gradient.physical_layout.stride[0] + key
                    state = vmul(vload(self.state_gradient, offset), decay, mask=mask)
                    output = vmuls(vload(self.output_state_gradient, offset), self.scale, mask=mask)
                    vstore(self.state_gradient, offset, vadd(state, output, mask=mask), mask)
            vmem_bar('vst_vld')

    @jit
    def finish_state_update(self, contribution):
        packed_destination = self.d_v_new_state_matmul.operand_nz
        with vf(mode='simd'):
            mask = create_mask(pattern='all')
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            nz_stride = packed_destination.physical_layout.stride[0]
            for row in drange(self.live_rows, unroll=1):
                for half in (0, 1):
                    offset = row * KEY_DIM + half * D_HALF
                    value = vsub(vload(self.state_gradient, offset), vload(contribution, offset), mask=mask)
                    vstore(self.state_gradient, offset, value, mask)
                    high = vcast(value, dtypes.bfloat16, mask=mask)
                    packed = common.vreinterpret(common.vpack(common.vreinterpret_lanes(high, dtypes.uint32), dtypes.uint16), dtypes.bfloat16)
                    common.vstore_strided(packed_destination, row * 16 + half * 4 * nz_stride, packed, packed_mask, block_stride=nz_stride // 16, repeat_stride=0)
            vmem_bar('vst_vld')

    @jit
    def run(self, gm_kg, gm_w, gm_g_cumsum, gm_d_v_new, gm_final_state_gradient, gm_task_metadata, gm_sequence_lengths, gm_state_gradients, gm_dh0, gm_Aqk, gm_output_gradient, gm_qg, gm_masked_aqk, gm_masked_output_gradient, gm_masked_kg, gm_masked_w, gm_value_scratch, padded_layout: dtypes.int64, task_count: dtypes.int64):
        vector = StageTwoVector()
        aqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1)
        do_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, self.value_rows)), depth=1)
        aqk_l0a = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM + CHUNK_SIZE)), depth=1)
        do_l0b = _cube_ring(MemLoc.L0B, dtypes.bfloat16, make_layout((self.value_rows, KEY_DIM + CHUNK_SIZE)), depth=1)
        value_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, self.value_rows)), depth=1)
        begin, end, step = _metadata._state_loop_bounds(gm_task_metadata)
        for owner in range(begin, end, step):
            task, value_part = _metadata._staged_reverse_owner(owner, self.value_parts)
            value_tile = value_part * 2 + get_subblock_id()
            seq_idx, compact_token_start, first_chunk, chunks, seq_len, value_head, flat_chunk_start = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
            mem_copy(tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)), tile_slice(gm_final_state_gradient[seq_idx, value_head, None, None], (self.live_rows, KEY_DIM), (value_tile, 0)))
            storage_batch = seq_idx
            source_token_start = 0
            if not padded_layout:
                storage_batch = 0
                source_token_start = compact_token_start
            kg_source = gm_kg[storage_batch, value_head, None, None]
            w_source = gm_w[storage_batch, value_head, None, None]
            gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
            d_v_new_destination = gm_d_v_new[0, 0, None, None]
            initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
            output_state_gradient_rows = tile_slice(self.output_state_gradient, (self.live_rows, KEY_DIM), (0, 0))
            for reverse_index in range(chunks):
                chunk = chunks - reverse_index - 1
                gradient_slot = flat_chunk_start + task + chunk
                valid_rows = seq_len - chunk * CHUNK_SIZE
                if valid_rows > CHUNK_SIZE:
                    valid_rows = CHUNK_SIZE
                source_row_start = source_token_start + chunk * CHUNK_SIZE
                compact_row_start = gradient_slot * CHUNK_SIZE
                current_state_tile = tile_slice(gm_state_gradients, (self.live_rows, KEY_DIM), ((2 * gradient_slot + 1) * (VALUE_DIM // self.live_rows) + value_tile, 0))
                mem_copy(current_state_tile, tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)))
                matrix_batch = dtypes.int64(storage_batch)
                matrix_row = source_row_start
                if not padded_layout:
                    matrix_batch = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
                    matrix_row = 0
                matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
                output_source = gm_output_gradient[storage_batch, value_head, None, None]
                direct = 0
                if valid_rows == CHUNK_SIZE and kg_source.physical_layout.stride[-1] == 1 and (w_source.physical_layout.stride[-1] == 1) and (matrix_source.physical_layout.stride[-1] == 1) and (output_source.physical_layout.stride[-1] == 1):
                    direct = 1
                kg_tile = tile_slice(gm_masked_kg, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0))
                w_tile = tile_slice(gm_masked_w, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0))
                aqk_tile = tile_slice(gm_masked_aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0))
                do_tile = tile_slice(gm_masked_output_gradient, (CHUNK_SIZE, VALUE_DIM), (get_block_idx(), 0))
                if direct == 0:
                    row = get_subblock_id() * (CHUNK_SIZE // 2)
                    valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
                    vector.copy_window(kg_source, source_row_start + row, kg_tile, row, valid, KEY_DIM, False)
                    vector.copy_window(w_source, source_row_start + row, w_tile, row, valid, KEY_DIM, False)
                    vector.copy_window(matrix_source, matrix_row + row, aqk_tile, row, valid, CHUNK_SIZE, False, column_limit=valid_rows)
                    vector.copy_window(output_source, source_row_start + row, do_tile, row, valid, KEY_DIM, False)
                    _sync_cube_vector_handoff(0)
                output_state_gradient_tile = tile_slice(gm_state_gradients, (self.live_rows, KEY_DIM), (2 * gradient_slot * (VALUE_DIM // self.live_rows) + value_tile, 0))
                mem_copy(self.gate_last, tile_slice(gate_source, (1, KEY_DIM), (source_row_start + valid_rows - 1, 0)))
                if reverse_index == 0:
                    self.d_v_new_state_matmul._publish_left(self.state_gradient)
                else:
                    product_rows = self.d_v_new_state_matmul.operand_shape[0]
                    mem_copy(self.d_v_new_state_matmul.operand_l1.next_write()[:product_rows, :KEY_DIM].partition(dim=0, part_id=get_subblock_id()), tile_slice(self.d_v_new_state_matmul.operand_nz, (self.live_rows, KEY_DIM), (0, 0)))
                product = self.d_v_new_state_matmul
                if direct == 1:
                    mem_copy(product.token_gm_l1.next_write(), _full_token_tile(kg_source, source_row_start, KEY_DIM))
                else:
                    mem_copy(product.token_gm_l1.next_write(), kg_tile)
                total = product.result_l0c.next_write()
                if direct == 1:
                    mem_copy(aqk_l1.next_write(), _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE))
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if direct == 1:
                    mem_copy(do_l1.next_write(), _token_rows_tile(output_source, source_row_start, CHUNK_SIZE, self.value_rows, value_part))
                else:
                    mem_copy(do_l1.next_write(), tile_slice(do_tile, (CHUNK_SIZE, self.value_rows), (0, value_part)))
                left = aqk_l0a.next_write()
                right = do_l0b.next_write()
                mem_copy(left[None, :KEY_DIM], product.token_gm_l1.next_read())
                mem_copy(left[None, KEY_DIM:KEY_DIM + CHUNK_SIZE], permute(aqk_l1.next_read(), (1, 0)))
                mem_copy(right[None, :KEY_DIM], tile_slice(product.operand_l1.next_read(), product.operand_shape, (0, 0)))
                mem_copy(right[None, KEY_DIM:KEY_DIM + CHUNK_SIZE], permute(do_l1.next_read(), (1, 0)))
                matmul(total, aqk_l0a.next_read(), do_l0b.next_read(), init=True)
                summed = product.result_l0c.next_read()
                mem_copy(value_l1.next_write(), summed)
                if direct == 1:
                    mem_copy(_token_rows_tile(d_v_new_destination, compact_row_start, CHUNK_SIZE, self.value_rows, value_part), summed)
                else:
                    mem_copy(tile_slice(gm_value_scratch, (CHUNK_SIZE, self.value_rows), (get_block_idx(), 0)), summed)
                state_product = self.d_state_value_matmul
                if direct == 1:
                    mem_copy(state_product.token_gm_l1.next_write(), _full_token_tile(gm_qg[storage_batch, value_head, None, None], source_row_start, KEY_DIM))
                else:
                    _sync_cube_vector_handoff(2)
                    row = get_subblock_id() * (CHUNK_SIZE // 2)
                    valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
                    vector.copy_window(gm_qg[storage_batch, value_head, None, None], source_row_start + row, kg_tile, row, valid, KEY_DIM, False)
                    _sync_cube_vector_handoff(0)
                    mem_copy(state_product.token_gm_l1.next_write(), kg_tile)
                state_product._compute(do_l1.next_read(), state_product.token_gm_l1.next_read())
                mem_copy(output_state_gradient_rows, state_product.next_read())
                if direct == 1:
                    mem_copy(state_product.token_gm_l1.next_write(), _full_token_tile(w_source, source_row_start, KEY_DIM))
                else:
                    mem_copy(state_product.token_gm_l1.next_write(), w_tile)
                state_product._compute(value_l1.next_read(), state_product.token_gm_l1.next_read())
                if direct == 0:
                    _sync_cube_vector_handoff(1)
                    for row in range(get_subblock_id(), valid_rows, get_subblock_dim()):
                        mem_copy(tile_slice(vector.state_row.next_write(), (1, self.value_rows), (0, 0)), tile_slice(gm_value_scratch, (1, self.value_rows), (get_block_idx() * CHUNK_SIZE + row, 0)))
                        mem_copy(tile_slice(d_v_new_destination, (1, self.value_rows), (compact_row_start + row, value_part)), tile_slice(vector.state_row.next_read(), (1, self.value_rows), (0, 0)))
                    _sync_cube_vector_handoff(3)
                self.prepare_state_update()
                self.finish_state_update(self.d_state_value_matmul.next_read())
            mem_copy(tile_slice(initial_state_gradient, (self.live_rows, KEY_DIM), (value_tile, 0)), tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)))
            _sync_cube_vector_handoff(3)

@jit
def run_staged_flash_kda_grad(stage_two_gm_Aqk, stage_two_gm_qg, stage_two_gm_kg, stage_two_gm_w, stage_two_gm_v_new, stage_two_gm_g_cumsum, stage_two_gm_chunk_states, stage_two_gm_output_gradient, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_d_v_new, stage_two_gm_d_Aqk, stage_two_gm_d_qg, stage_two_gm_d_kg, stage_two_gm_d_w, stage_two_gm_d_gate_last, stage_two_gm_dh0, stage_two_gm_state_gradients, stage_two_gm_masked_aqk, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_masked_output_gradient, stage_two_gm_d_v_new_output, stage_two_gm_d_kg_scratch, stage_two_gm_d_v_new_scratch, stage_two_gm_d_v_new_low, stage_two_gm_d_qg_scratch, stage_two_gm_d_w_scratch, stage_two_gm_state_high, stage_two_gm_state_residual, stage_two_gm_saved_state_high, stage_one_gm_effective_query, stage_one_gm_effective_key, stage_one_gm_value, stage_one_gm_activated_beta, stage_one_gm_Akk, stage_one_gm_saved_qg, stage_one_gm_saved_kg, stage_one_gm_g_cumsum, stage_one_gm_stage_two_d_v_new, stage_one_gm_stage_two_d_w, stage_one_gm_stage_two_d_qg, stage_one_gm_stage_two_d_kg, stage_one_gm_stage_two_d_Aqk, stage_one_gm_stage_two_d_gate_last, stage_one_gm_task_metadata, stage_one_gm_sequence_lengths, stage_one_gm_public_d_value, stage_one_gm_public_d_beta, stage_one_gm_raw_gate, stage_one_gm_A_log, stage_one_gm_dt_bias, stage_one_gm_q_rstd, stage_one_gm_k_rstd, stage_one_gm_public_d_query, stage_one_gm_public_d_key, stage_one_gm_public_d_gate, stage_one_gm_public_dA, stage_one_gm_public_dBias, stage_one_gm_inverse, stage_one_gm_values, stage_one_gm_keys, stage_one_gm_gamma, stage_one_gm_beta, stage_one_gm_d_v_new_low, stage_one_gm_d_w_low, stage_one_gm_weighted_v, stage_one_gm_weighted_k, stage_one_gm_d_beta_v, stage_one_gm_d_beta_k, stage_one_gm_d_beta_wy, stage_one_gm_d_lower_unmasked, stage_one_gm_qg, stage_one_gm_kg, stage_one_gm_d_qg, stage_one_gm_d_kg, stage_one_gm_d_gate_last, stage_one_gm_d_query_base, stage_one_gm_d_key_base, stage_one_gm_d_gate_base, stage_one_gm_query, stage_one_gm_d_Aqk, stage_one_gm_d_beta_matrix, stage_one_gm_d_query_pair, stage_one_gm_d_key_pair, stage_one_gm_d_gate_pair, stage_one_gm_d_beta_pair, stage_one_gm_d_value, stage_one_gm_d_beta, gm_owner_schedule, stage_one_fused_beta: dtypes.int64, stage_one_heads_per_key_head: dtypes.int64, stage_one_fused_gate: dtypes.int64, stage_one_has_bias: dtypes.int64, stage_one_use_l2norm: dtypes.int64, stage_one_softplus: dtypes.int64, stage_one_beta_fp32: Constexpr[bool], padded_layout: dtypes.int64, use_full_chunks: Constexpr[bool], needs_masked_chunks: Constexpr[bool], cube_causal: Constexpr[bool], stage_two_scale: dtypes.float32, stage_one_scale: dtypes.float32, stage_one_inverse_factor: dtypes.float32, stage_one_lower_bound: dtypes.float32, recomputed: Constexpr[bool], plan_parts: Constexpr[int]=0):
    if const_expr(not recomputed):
        _initialize_backward_gradients(stage_one_gm_public_dA, stage_one_gm_public_dBias, stage_one_fused_gate)
    task_count = dtypes.int64(stage_two_gm_task_metadata[_metadata.HEADER_BATCH]) * dtypes.int64(stage_two_gm_task_metadata[_metadata.HEADER_VALUE_HEADS])
    if stage_two_gm_task_metadata[HEADER_STATUS] != STATUS_OK or stage_two_gm_task_metadata[HEADER_MAGIC] != MAGIC or stage_two_gm_task_metadata[HEADER_ABI_VERSION] != ABI_VERSION:
        task_count = 0
    first_task, end_task = _metadata._chunk_task_loop_bounds(stage_two_gm_task_metadata, stage_one_heads_per_key_head)
    if const_expr(plan_parts == 1):
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_FULL_VALUE_ROWS)
        reverse.run(stage_two_gm_kg, stage_two_gm_w, stage_two_gm_g_cumsum, stage_two_gm_d_v_new, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_state_gradients, stage_two_gm_dh0, stage_two_gm_Aqk, stage_two_gm_output_gradient, stage_two_gm_qg, stage_two_gm_masked_aqk, stage_two_gm_masked_output_gradient, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_d_v_new_output, padded_layout, task_count)
    elif const_expr(plan_parts == 2):
        onchip_rewind(reset_sync_id=True)
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_SPLIT_VALUE_ROWS)
        reverse.run(stage_two_gm_kg, stage_two_gm_w, stage_two_gm_g_cumsum, stage_two_gm_d_v_new, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_state_gradients, stage_two_gm_dh0, stage_two_gm_Aqk, stage_two_gm_output_gradient, stage_two_gm_qg, stage_two_gm_masked_aqk, stage_two_gm_masked_output_gradient, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_d_v_new_output, padded_layout, task_count)
    elif const_expr(plan_parts == 4):
        onchip_rewind(reset_sync_id=True)
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_NARROW_VALUE_ROWS)
        reverse.run(stage_two_gm_kg, stage_two_gm_w, stage_two_gm_g_cumsum, stage_two_gm_d_v_new, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_state_gradients, stage_two_gm_dh0, stage_two_gm_Aqk, stage_two_gm_output_gradient, stage_two_gm_qg, stage_two_gm_masked_aqk, stage_two_gm_masked_output_gradient, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_d_v_new_output, padded_layout, task_count)
    # plan_parts=0 retains the legacy 1/2-part entry. The launcher and
    # AOT exports select the dedicated variant for every 4-part schedule.
    elif stage_two_gm_task_metadata[_metadata.HEADER_STATE_PARTS] == 1:
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_FULL_VALUE_ROWS)
        reverse.run(stage_two_gm_kg, stage_two_gm_w, stage_two_gm_g_cumsum, stage_two_gm_d_v_new, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_state_gradients, stage_two_gm_dh0, stage_two_gm_Aqk, stage_two_gm_output_gradient, stage_two_gm_qg, stage_two_gm_masked_aqk, stage_two_gm_masked_output_gradient, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_d_v_new_output, padded_layout, task_count)
    else:
        onchip_rewind(reset_sync_id=True)
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_SPLIT_VALUE_ROWS)
        reverse.run(stage_two_gm_kg, stage_two_gm_w, stage_two_gm_g_cumsum, stage_two_gm_d_v_new, stage_two_gm_final_state_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_state_gradients, stage_two_gm_dh0, stage_two_gm_Aqk, stage_two_gm_output_gradient, stage_two_gm_qg, stage_two_gm_masked_aqk, stage_two_gm_masked_output_gradient, stage_two_gm_masked_qg, stage_two_gm_masked_v_new, stage_two_gm_d_v_new_output, padded_layout, task_count)
    _sync_cube_vector_handoff(1, grid=True)
    _sync_cube_vector_handoff(2, reset_sync_id=True)
    for group in range(first_task // stage_one_heads_per_key_head, end_task // stage_one_heads_per_key_head):
        group_task = group * stage_one_heads_per_key_head
        first_chunk, end_chunk = _metadata._staged_chunk_bounds(stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, group_task, stage_one_heads_per_key_head)
        group_sequence, group_token, group_first, group_chunks, group_length, group_head, group_flat = _metadata._task_info(stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, group_task)
        for chunk in range(first_chunk, end_chunk):
            for local_head in range(stage_one_heads_per_key_head):
                task_context = (group_sequence, group_token, group_first, group_chunks, group_length, group_head + local_head, group_flat + local_head * group_chunks)
                resident_dqg = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM)))
                resident_dr = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM)))
                resident_dw = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM)))
                resident_dkg = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM)))
                resident_aqk = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)))
                task = group_task + local_head
                _finish_track_chunk(stage_two_gm_v_new, stage_two_gm_chunk_states, stage_two_gm_output_gradient, stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, stage_two_gm_d_v_new, stage_two_gm_d_qg, stage_two_gm_d_kg, stage_two_gm_d_w, stage_two_gm_d_gate_last, stage_two_gm_state_gradients, stage_two_gm_masked_v_new, stage_two_gm_masked_output_gradient, stage_two_gm_d_v_new_scratch, stage_two_gm_d_v_new_low, stage_two_gm_d_kg_scratch, stage_two_gm_d_qg_scratch, stage_two_gm_d_w_scratch, stage_two_gm_state_high, stage_two_gm_state_residual, stage_two_gm_saved_state_high, stage_two_gm_d_Aqk, stage_two_scale, padded_layout, task, chunk, staged=True, resident_dr=resident_dr, resident_dw=resident_dw, resident_dqg=resident_dqg, task_context=task_context, resident_dkg=resident_dkg, resident_aqk=resident_aqk)
                common._begin_cube_vector_handoff(2)
                onchip_rewind(reset_sync_id=False)
                with _StageOneScratchScope(resident_dr=resident_dr, resident_dw=resident_dw, panel_results=True, resident_dqg=resident_dqg, resident_dkg=resident_dkg, compact_stage=True, resident_aqk=resident_aqk, skew_bytes=64) as scratch:
                    _finish_masked_track_chunk(stage_one_gm_effective_query, stage_one_gm_effective_key, stage_one_gm_value, stage_one_gm_activated_beta, stage_one_gm_Akk, stage_one_gm_saved_qg, stage_one_gm_saved_kg, stage_one_gm_g_cumsum, stage_one_gm_stage_two_d_v_new, stage_one_gm_stage_two_d_w, stage_one_gm_stage_two_d_qg, stage_one_gm_stage_two_d_kg, stage_one_gm_stage_two_d_Aqk, stage_one_gm_stage_two_d_gate_last, stage_one_gm_task_metadata, stage_one_gm_sequence_lengths, stage_one_gm_public_d_value, stage_one_gm_public_d_beta, stage_one_gm_raw_gate, stage_one_gm_A_log, stage_one_gm_dt_bias, stage_one_gm_q_rstd, stage_one_gm_k_rstd, stage_one_gm_public_d_query, stage_one_gm_public_d_key, stage_one_gm_public_d_gate, stage_one_gm_public_dA, stage_one_gm_public_dBias, stage_one_gm_inverse, stage_one_gm_values, stage_one_gm_keys, stage_one_gm_gamma, stage_one_gm_beta, stage_one_gm_d_v_new_low, stage_one_gm_d_w_low, stage_one_gm_weighted_v, stage_one_gm_weighted_k, stage_one_gm_d_beta_v, stage_one_gm_d_beta_k, stage_one_gm_d_beta_wy, stage_one_gm_d_lower_unmasked, stage_one_gm_qg, stage_one_gm_kg, stage_one_gm_d_qg, stage_one_gm_d_kg, stage_one_gm_d_gate_last, stage_one_gm_d_query_base, stage_one_gm_d_key_base, stage_one_gm_d_gate_base, stage_one_gm_query, stage_one_gm_d_Aqk, stage_one_gm_d_beta_matrix, stage_one_gm_d_query_pair, stage_one_gm_d_key_pair, stage_one_gm_d_gate_pair, stage_one_gm_d_beta_pair, stage_one_gm_d_value, stage_one_gm_d_beta, stage_one_scale, stage_one_fused_beta, stage_one_inverse_factor, stage_one_heads_per_key_head, stage_one_fused_gate, stage_one_has_bias, stage_one_use_l2norm, stage_one_softplus, stage_one_lower_bound, stage_one_beta_fp32, padded_layout, stage_one_fused_gate and stage_one_softplus and (stage_one_gm_effective_query.shape[2] > 0) and (stage_one_gm_g_cumsum.shape[2] > 0) and (stage_two_gm_chunk_states.shape[2] > 0), task, chunk, staged=True, resident_dr=scratch.resident_dr, resident_dw=scratch.resident_dw, resident_dqg=scratch.resident_dqg, task_context=task_context, cached_dr_low=stage_two_gm_d_v_new_low, phase_handoff=True)
    _sync_cube_vector_handoff(3, reset_sync_id=True)
    if stage_one_fused_gate and stage_one_softplus:
        _run_single_chunk_gate_sensitivity(stage_one_gm_effective_query, stage_one_gm_effective_key, stage_one_gm_value, stage_one_gm_g_cumsum, stage_one_gm_activated_beta, stage_two_gm_chunk_states, stage_two_gm_output_gradient, stage_two_gm_final_state_gradient, stage_one_gm_task_metadata, stage_one_gm_sequence_lengths, stage_one_gm_public_dA, stage_one_gm_public_d_beta, stage_one_scale, stage_one_heads_per_key_head, stage_one_beta_fp32, padded_layout, stage_one_fused_beta, stage_one_inverse_factor, recomputed, gm_owner_schedule, stage_one_gm_d_beta_matrix)

class DirectCausalDeltaVector(common.DirectCausalDeltaVector):

    def __init__(self, shared, adjacent_decay=False, panel_causal=False, resident_row_output=False, prepared_inputs=False):
        super().__init__(shared, adjacent_decay=False, panel_causal=True, resident_row_output=resident_row_output, prepared_inputs=prepared_inputs, panel_factory=StageCoalescedCausalMatmul)

    @jit
    def process_chunk(self, gm_q, gm_k, gm_g, gm_b, gm_a, gm_l, gm_dq, gm_dk, gm_dg, gm_db, gm_partial, scale, chunk, valid, gm_dkb=None, gm_dkg=None, gm_gamma=None):
        feature = get_subblock_id()
        q = reinterpret(self.query, layout=make_layout((CHUNK_SIZE, D_HALF)))
        k = reinterpret(self.key, layout=make_layout((CHUNK_SIZE, D_HALF)))
        g = reinterpret(self.gamma, layout=make_layout((CHUNK_SIZE, D_HALF)))
        if const_expr(self.panel_causal):
            load_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            load_index = (chunk * 2 + feature, 0)
        else:
            load_shape = (CHUNK_SIZE, D_HALF)
            load_index = (chunk, feature)
        if const_expr(not self.prepared_inputs):
            if const_expr(gm_q.dtype == dtypes.float32):
                mem_copy(reinterpret(q, layout=make_layout(load_shape)), tile_slice(gm_q, load_shape, load_index))
                mem_copy(reinterpret(k, layout=make_layout(load_shape)), tile_slice(gm_k, load_shape, load_index))
            else:
                raw_q = self.shared.batch_bf16[0].reinterpret(dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF)))
                raw_k = self.shared.batch_bf16[1].reinterpret(dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF)))
                mem_copy(reinterpret(raw_q, layout=make_layout(load_shape)), tile_slice(gm_q, load_shape, load_index))
                mem_copy(reinterpret(raw_k, layout=make_layout(load_shape)), tile_slice(gm_k, load_shape, load_index))
                self._convert_qk(raw_q, raw_k, q, k)
            mem_copy(reinterpret(g, layout=make_layout(load_shape)), tile_slice(gm_g, load_shape, load_index))
            if const_expr(gm_b.dtype == dtypes.float32):
                mem_copy(self.beta, tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)))
            else:
                mem_copy(self.shared.bf16_scalars.next_write(), tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)))
                self._convert_beta(self.shared.bf16_scalars.next_read())
        work = reinterpret(self.shared.value_gradient.next_write(), layout=make_layout((2 * CHUNK_SIZE, D_HALF)))
        lower = tile_slice(work, (CHUNK_SIZE, D_HALF), (0, 0))
        dg = tile_slice(work, (CHUNK_SIZE, D_HALF), (1, 0))
        coefficients = self.shared.resident_aqk if self.shared.resident_aqk is not None else self.shared.value_output.next_write().reinterpret(dtype=dtypes.float32, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)))
        if const_expr(self.shared.resident_aqk is None):
            mem_copy(coefficients, tile_slice(gm_a, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        mem_copy(lower, tile_slice(gm_l, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        coefficients = self.shared.resident_aqk if self.shared.resident_aqk is not None else self.shared.value_output.next_read().reinterpret(dtype=dtypes.float32, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)))
        row_ready = dtypes.int32(0)
        if const_expr(not self.panel_causal):
            self._prepare_coefficients(coefficients, lower, scale, valid)
        if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
            if self.uniform_eligible:
                if valid <= 8:
                    row_ready = self.column_panel.run_short(coefficients, lower, gm_g, gm_dkb, gm_dkg, scale, chunk, valid)
                else:
                    row_ready = self.column_panel.run(coefficients, lower, gm_g, gm_dkb, gm_dkg, scale, chunk, valid)
            elif const_expr(self.panel_causal):
                if const_expr(not self.prepared_inputs):
                    self.panel.prepare_and_check_range(coefficients, lower, gm_partial, chunk, valid, gm_g, scale, self.prepared_inputs)
                flags = self.flag_base
                safe_first = load_bypass(flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 1), 0)))
                safe_second = load_bypass(flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 2), 0)))
                if safe_first == 1065353216 and safe_second == 1065353216:
                    if const_expr(self.prepared_inputs):
                        self.panel.prepare_and_check_range(coefficients, lower, gm_partial, chunk, valid, gm_g, scale, True)
                    row_ready = self.panel.compute(coefficients, lower, valid, gm_partial, chunk, gm_dkb, gm_dkg, gm_gamma)
                else:
                    if const_expr(self.prepared_inputs):
                        self._prepare_coefficients(coefficients, lower, scale, valid)
                    if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
                        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                        mem_copy(tile_slice(gm_dkb, shape, (chunk * 2 + get_subblock_id(), 0)), self.query)
                        vec_sync_all()
                    self._reload_features(gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid)
                    self._compute(q, k, g, coefficients, lower, dg, self.partial_beta, valid, self.adjacent_decay)
            else:
                self._compute(q, k, g, coefficients, lower, dg, self.partial_beta, valid, self.adjacent_decay)
        elif const_expr(self.panel_causal):
            if const_expr(not self.prepared_inputs):
                self.panel.prepare_and_check_range(coefficients, lower, gm_partial, chunk, valid, gm_g, scale, self.prepared_inputs)
            flags = self.flag_base
            safe_first = load_bypass(flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 1), 0)))
            safe_second = load_bypass(flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 2), 0)))
            if safe_first == 1065353216 and safe_second == 1065353216:
                if const_expr(self.prepared_inputs):
                    self.panel.prepare_and_check_range(coefficients, lower, gm_partial, chunk, valid, gm_g, scale, True)
                row_ready = self.panel.compute(coefficients, lower, valid, gm_partial, chunk, gm_dkb, gm_dkg, gm_gamma)
            else:
                if const_expr(self.prepared_inputs):
                    self._prepare_coefficients(coefficients, lower, scale, valid)
                if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
                    shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                    mem_copy(tile_slice(gm_dkb, shape, (chunk * 2 + get_subblock_id(), 0)), self.query)
                    vec_sync_all()
                self._reload_features(gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid)
                self._compute(q, k, g, coefficients, lower, dg, self.partial_beta, valid, self.adjacent_decay)
        else:
            self._compute(q, k, g, coefficients, lower, dg, self.partial_beta, valid, self.adjacent_decay)
        if row_ready >= 1:
            if const_expr(not self.resident_row_output):
                row_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                row_tile = (chunk * 2 + feature, 0)
                mem_copy(tile_slice(gm_dq, row_shape, row_tile), self.shared.batch_fp32[0])
                mem_copy(tile_slice(gm_dk, row_shape, row_tile), self.shared.batch_fp32[1])
                mem_copy(tile_slice(gm_dg, row_shape, row_tile), self.shared.batch_fp32[2])
        else:
            mem_copy(tile_slice(gm_dq, (CHUNK_SIZE, D_HALF), (chunk, feature)), reinterpret(self.dq, layout=make_layout((CHUNK_SIZE, D_HALF))))
            mem_copy(tile_slice(gm_dk, (CHUNK_SIZE, D_HALF), (chunk, feature)), reinterpret(self.dk, layout=make_layout((CHUNK_SIZE, D_HALF))))
            mem_copy(tile_slice(gm_dg, (CHUNK_SIZE, D_HALF), (chunk, feature)), tile_slice(reinterpret(self.shared.value_gradient.next_read(), layout=make_layout((2 * CHUNK_SIZE, D_HALF))), (CHUNK_SIZE, D_HALF), (1, 0)))
        combine_partial = dtypes.int32(1)
        if const_expr(self.resident_row_output and self.shared.fuse_base):
            if row_ready:
                combine_partial = 0
        if combine_partial:
            mem_copy(tile_slice(gm_partial, (1, CHUNK_SIZE), (chunk * CHUNK_SIZE, feature)), self.partial_beta)
            if const_expr(self.shared.fuse_base):
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=1)
                vec_sync_block_wait(PIPE.S, 1, mode=1)
                onchip_rewind(reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(1, reset_sync_id=True)
            if get_subblock_id() == 0:
                mem_copy(self.shared.fp32_rows[0], tile_slice(gm_partial, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE, 0)))
                self._sum_beta(self.shared.fp32_rows[0], self.shared.beta_gradient.next_write())
                mem_copy(tile_slice(gm_db, (CHUNK_SIZE,), (chunk,)), self.shared.beta_gradient.next_read())
        return row_ready

    @jit
    def _reload_features(self, gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid):
        if const_expr(gm_q.dtype == dtypes.float32):
            load_padded_rows(q, tile_slice(gm_q, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid)
            load_padded_rows(k, tile_slice(gm_k, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid)
        else:
            raw_q = self.shared.batch_bf16[0].reinterpret(dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF)))
            raw_k = self.shared.batch_bf16[1].reinterpret(dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF)))
            load_padded_rows(raw_q, tile_slice(gm_q, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid)
            load_padded_rows(raw_k, tile_slice(gm_k, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid)
            self._convert_qk(raw_q, raw_k, q, k)
        load_padded_rows(g, tile_slice(gm_g, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid)

@jit
def load_padded_rows(dst, src, valid):
    if valid == dst.shape[0]:
        mem_copy(dst, src)
    else:
        _load_zero_padded(dst, src[:valid, None])

class BaseGradientVector(common.BaseGradientVector):

    @jit
    def _process_chunk_batch(self, gm_key, gm_qg, gm_kg, gm_gamma, gm_dkbeta, gm_dqg, gm_dkg, gm_out_q, gm_out_k, gm_out_g, beta, last_gamma, dgamma, chunk, col, length):
        for group in range(CHUNK_SIZE // self.batch_rows):
            token_start = group * self.batch_rows
            row_tile = chunk * (CHUNK_SIZE // self.batch_rows) + group
            shape = (self.batch_rows, LANES)
            low_write = self.batch_low.next_write()
            load_padded_rows(self._batch_plane(low_write, 0, BF16_ELEMENT_BYTES), tile_slice(gm_key, shape, (row_tile, col)), max(0, min(self.batch_rows, length - token_start)))
            load_padded_rows(self._batch_plane(low_write, 1, BF16_ELEMENT_BYTES), tile_slice(gm_qg, shape, (row_tile, col)), max(0, min(self.batch_rows, length - token_start)))
            load_padded_rows(self._batch_plane(low_write, 2, BF16_ELEMENT_BYTES), tile_slice(gm_kg, shape, (row_tile, col)), max(0, min(self.batch_rows, length - token_start)))
            fp_write = self.batch_float.next_write()
            load_padded_rows(self._batch_plane(fp_write, 0, FP32_ELEMENT_BYTES), tile_slice(gm_gamma, shape, (row_tile, col)), max(0, min(self.batch_rows, length - token_start)))
            mem_copy(self._batch_plane(fp_write, 1, FP32_ELEMENT_BYTES), tile_slice(gm_dkbeta, shape, (row_tile, col)))
            mem_copy(self._batch_plane(fp_write, 2, FP32_ELEMENT_BYTES), tile_slice(gm_dqg, shape, (row_tile, col)))
            mem_copy(self._batch_plane(fp_write, 3, FP32_ELEMENT_BYTES), tile_slice(gm_dkg, shape, (row_tile, col)))
            low_read = self.batch_low.next_read()
            fp_read = self.batch_float.next_read()
            key = self._batch_plane(low_read, 0, BF16_ELEMENT_BYTES)
            qg = self._batch_plane(low_read, 1, BF16_ELEMENT_BYTES)
            kg = self._batch_plane(low_read, 2, BF16_ELEMENT_BYTES)
            gamma = self._batch_plane(fp_read, 0, FP32_ELEMENT_BYTES)
            dkbeta = self._batch_plane(fp_read, 1, FP32_ELEMENT_BYTES)
            dqg = self._batch_plane(fp_read, 2, FP32_ELEMENT_BYTES)
            dkg = self._batch_plane(fp_read, 3, FP32_ELEMENT_BYTES)
            out_q = self._batch_plane(fp_read, 4, FP32_ELEMENT_BYTES)
            out_k = self._batch_plane(fp_read, 5, FP32_ELEMENT_BYTES)
            out_g = self._batch_plane(fp_read, 6, FP32_ELEMENT_BYTES)
            self._compute_batch(key, qg, kg, gamma, dkbeta, dqg, dkg, beta, last_gamma, dgamma, token_start, length, out_q, out_k, out_g)
            mem_copy(tile_slice(gm_out_q, shape, (row_tile, col)), self._batch_plane(fp_read, 4, FP32_ELEMENT_BYTES))
            mem_copy(tile_slice(gm_out_k, shape, (row_tile, col)), self._batch_plane(fp_read, 5, FP32_ELEMENT_BYTES))
            mem_copy(tile_slice(gm_out_g, shape, (row_tile, col)), self._batch_plane(fp_read, 6, FP32_ELEMENT_BYTES))

class GenericRowGate(common.FusedBaseNorm):

    @jit
    def prepare_gate(self, gm_raw, gm_bias, gm_exchange, chunk, row_start, valid, head, has_bias, fused):
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        active = max(0, min(CHUNK_SIZE // 2, valid - first))
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        self.raw = reinterpret(self.s.value_gradient.next_write(), dtype=gm_raw.dtype, layout=make_layout(shape))
        self.bias = self.s.fp32_rows[2]
        if fused:
            raw_src = _token_rows_tile(gm_raw, row_start + first, CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            if active == CHUNK_SIZE // 2:
                mem_copy(self.raw, raw_src)
            else:
                _load_zero_padded(self.raw, raw_src[:active, None])
        if fused and has_bias:
            mem_copy(self.bias, tile_slice(gm_bias, (1, SUPPORTED_HEAD_DIM), (head, 0)))
        else:
            with vf(mode='simd'):
                mask = create_mask(pattern='all')
                zero = vdups(0.0, dtypes.float32, mask=mask)
                for half in range(2):
                    vstore(self.bias, half * D_HALF, zero, mask)
                vmem_bar('vst_vld')
        if const_expr(self.s.defer_terminal_prefix):
            if get_subblock_id() == 0:
                mem_copy(tile_slice(gm_exchange, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE + 4, 0)), self.s.fused_terminal)
        if get_subblock_id() == 1:
            self._gate_suffix()
            mem_copy(tile_slice(gm_exchange, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE + 3, 0)), self.s.fused_terminal)

    @jit
    def finish_gate(self, gm_raw, gm_bias, gm_exchange, gm_output, gm_dA, gm_dBias, chunk, row_start, valid, head, has_bias, alog: dtypes.float32, lower_bound: dtypes.float32, suffix_ready: Constexpr[bool], fused, softplus, store_alog):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        self.raw = reinterpret(self.s.value_gradient.next_read(), dtype=gm_raw.dtype, layout=make_layout(shape))
        self.bias = self.s.fp32_rows[2]
        if const_expr(not suffix_ready):
            self.prefetch_gate_suffix(gm_exchange, chunk)
        if get_subblock_id() == 0:
            self._gate_compute(alog, lower_bound, True, valid, fused, softplus)
        else:
            self._gate_compute(alog, lower_bound, False, valid, fused, softplus)
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        active = max(0, min(CHUNK_SIZE // 2, valid - first))
        if active > 0:
            mem_copy(_token_rows_tile(gm_output, row_start + first, CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)[:active, None], self.raw[:active, None], options=copy_options(l2_cache_ctl=4))
        if fused and has_bias:
            mem_copy(tile_slice(gm_dBias, (1, SUPPORTED_HEAD_DIM), (_gate_parameter_row(gm_dA, head), 0)), self.s.gate_task_bias_sum, options=copy_options(atomic_add=True))
        if fused and store_alog:
            mem_copy(tile_slice(gm_dA, (1, 8), (_gate_parameter_row(gm_dA, head), 0)), self.s.gate_task_alog_sum, options=copy_options(atomic_add=True))

    @jit
    def _gate_compute(self, alog, lower_bound, has_suffix: Constexpr[bool], valid, fused, softplus):
        if valid == CHUNK_SIZE:
            if fused:
                if softplus:
                    self.compute(alog, lower_bound, has_suffix, valid, True, True, full_tile=True)
                else:
                    self.compute(alog, lower_bound, has_suffix, valid, True, False, full_tile=True)
            else:
                self.compute(alog, lower_bound, has_suffix, valid, False, False, full_tile=True)
        elif fused:
            if softplus:
                self.compute(alog, lower_bound, has_suffix, valid, True, True)
            else:
                self.compute(alog, lower_bound, has_suffix, valid, True, False)
        else:
            self.compute(alog, lower_bound, has_suffix, valid, False, False)

    @jit
    def run(self, gm_base, gm_pair, gm_raw, gm_bias, gm_exchange, gm_output, gm_dA, gm_dBias, chunk, row_start, valid, head, has_bias, alog, lower_bound, fused, softplus, store_alog):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        index = (chunk * 2 + get_subblock_id(), 0)
        mem_copy(self.k, tile_slice(gm_base, shape, index))
        mem_copy(self.g, tile_slice(gm_pair, shape, index))
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                live = vlts(vdups(get_subblock_id() * (CHUNK_SIZE // 2) + row, dtypes.int32, mask=full), valid, mask=full)
                for half in drange(2, unroll_full=True):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    step = vadd(vload(self.k, offset), vload(self.g, offset), mask=full)
                    vstore(self.g, offset, vselect(step, zero, cond_mask=live), full)
            vmem_bar('vst_vld')
        self.prepare_gate(gm_raw, gm_bias, gm_exchange, chunk, row_start, valid, head, has_bias, fused)
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        self.finish_gate(gm_raw, gm_bias, gm_exchange, gm_output, gm_dA, gm_dBias, chunk, row_start, valid, head, has_bias, alog, lower_bound, False, fused, softplus, store_alog)

    @jit
    def _compute_original(self, alog, lower_bound, has_suffix: Constexpr[bool], valid, fused: Constexpr[bool], softplus: Constexpr[bool], full_tile: Constexpr[bool]=False):
        raw = self.raw
        bias = self.bias
        out = self.raw
        with vf(mode='simd'):
            mask = create_mask(pattern='all')
            scalar_mask, _ = update_mask(1, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            alog_sum = zero
            alpha = vexp(vdups(alog, dtypes.float32, mask=mask), mask=mask)
            for half in range(2):
                if const_expr(fused):
                    bias_half = vload(bias, half * D_HALF)
                running = zero
                if const_expr(self.s.defer_terminal_prefix):
                    running = vload(self.s.fp32_rows[0], half * D_HALF)
                    if const_expr(has_suffix):
                        running = vadd(running, vload(self.s.fused_terminal, half * D_HALF), mask=mask)
                else:
                    running = zero
                    if const_expr(has_suffix):
                        running = vload(self.s.fused_terminal, half * D_HALF)
                bias_sum = zero
                for reverse_row in drange(CHUNK_SIZE // 2, unroll=2 if full_tile else 1):
                    row = CHUNK_SIZE // 2 - 1 - reverse_row
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    running = vadd(running, vload(self.g, offset), mask=mask)
                    step = running
                    grad = step
                    if const_expr(fused):
                        if const_expr(raw.dtype == dtypes.float32):
                            raw32 = vload(raw, offset)
                        else:
                            raw32 = vcast(vload_unpack(raw, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        pre = vadd(raw32, bias_half, mask=mask)
                        x = vmul(alpha, pre, mask=mask)
                        if const_expr(softplus):
                            x = pre
                        negative = vmins(x, 0.0, mask=mask)
                        positive = vmaxs(x, 0.0, mask=mask)
                        tiny_exp = vexp(vsub(negative, positive, mask=mask), mask=mask)
                        sigmoid = vdiv(vselect(tiny_exp, vdups(1.0, dtypes.float32, mask=mask), cond_mask=vlts(x, 0.0, mask=mask)), vadds(tiny_exp, 1.0, mask=mask), mask=mask)
                        denominator = vadds(tiny_exp, 1.0, mask=mask)
                        derivative = vdiv(tiny_exp, vmul(denominator, denominator, mask=mask), mask=mask)
                        dz = vmuls(vmul(step, derivative, mask=mask), lower_bound, mask=mask)
                        grad = vmul(alpha, dz, mask=mask)
                        dA_channel = vmul(dz, x, mask=mask)
                        if const_expr(softplus):
                            grad = vmuls(vmul(step, vmul(alpha, sigmoid, mask=mask), mask=mask), -1.0, mask=mask)
                            tail_sum = vadds(tiny_exp, 1.0, mask=mask)
                            tail_error = vsub(tiny_exp, vadds(tail_sum, -1.0, mask=mask), mask=mask)
                            softplus_tail = vadd(vlog(tail_sum, mask=mask), vdiv(tail_error, tail_sum, mask=mask), mask=mask)
                            softplus_value = vadd(positive, softplus_tail, mask=mask)
                            dA_channel = vmuls(vmul(step, vmul(alpha, softplus_value, mask=mask), mask=mask), -1.0, mask=mask)
                        if const_expr(not full_tile):
                            live = vlts(vdups(get_subblock_id() * (CHUNK_SIZE // 2) + row, dtypes.int32, mask=mask), valid, mask=mask)
                            grad = vselect(grad, zero, cond_mask=live)
                            dA_channel = vselect(dA_channel, zero, cond_mask=live)
                        bias_sum = vadd(bias_sum, grad, mask=mask)
                        alog_sum = vadd(alog_sum, dA_channel, mask=mask)
                    if const_expr(out.dtype == dtypes.float32):
                        vstore(out, offset, grad, mask)
                    else:
                        vstore_pack(out, offset, vcast(grad, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                vstore(self.s.gate_task_bias_sum, half * D_HALF, bias_sum, mask)
            vstore_first(self.s.gate_task_alog_sum, 0, vreduce_sum(alog_sum, mask=mask))
            vmem_bar('vst_vld')

    @jit
    def run_resident(self, gm_raw, gm_bias, gm_exchange, gm_output, gm_dA, gm_dBias, chunk, row_start, valid, head, has_bias, alog, lower_bound, fused, softplus, store_alog):
        self.prepare_gate(gm_raw, gm_bias, gm_exchange, chunk, row_start, valid, head, has_bias, fused)
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 0, mode=1)
        vec_sync_block_wait(PIPE.S, 0, mode=1)
        onchip_rewind(reset_sync_id=True)
        self.finish_gate(gm_raw, gm_bias, gm_exchange, gm_output, gm_dA, gm_dBias, chunk, row_start, valid, head, has_bias, alog, lower_bound, False, fused, softplus, store_alog)

    @jit
    def compute(self, alog, lower_bound, has_suffix: Constexpr[bool], valid, fused: Constexpr[bool], softplus: Constexpr[bool], full_tile: Constexpr[bool]=False):
        if const_expr(fused and not softplus):
            common._cached_gate_derivative(self, alog, lower_bound, has_suffix, valid, full_tile, False)
        else:
            self._compute_original(alog, lower_bound, has_suffix, valid, fused, softplus, full_tile)

class StageOneVector(common.StageOneVector):

    @jit
    def prefetch_fused_base(self, gm_qg, gm_kg, gm_gamma, gm_dkbeta, gm_dkg, gm_dgamma, chunk, valid_rows=CHUNK_SIZE, base_ready=0, retained_dkb=None):
        self._reset_fused_terminal()
        if get_subblock_id() == 1 and (not self.defer_terminal_prefix):
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            load_padded_rows(reinterpret(self.value_output.next_write(), layout=make_layout(shape)), tile_slice(gm_kg, shape, (chunk * 2, 0)), min(valid_rows, CHUNK_SIZE // 2))
            load_padded_rows(reinterpret(self.value_gradient.next_write(), layout=make_layout(shape)), tile_slice(gm_dkg, shape, (chunk * 2, 0)), min(valid_rows, CHUNK_SIZE // 2))
            self._fused_terminal_prefix(reinterpret(self.value_output.next_read(), layout=make_layout(shape)), reinterpret(self.value_gradient.next_read(), layout=make_layout(shape)))
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        tile = chunk * 2 + get_subblock_id()
        mem_copy(self.fp32_rows[0], tile_slice(gm_gamma, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE + valid_rows - 1, 0)))
        mem_copy(self.fp32_rows[1], tile_slice(gm_dgamma, (1, SUPPORTED_HEAD_DIM), (chunk, 0)))
        fp = self.value_gradient.next_write()
        low = self.value_output.next_write()
        if const_expr(retained_dkb is None):
            mem_copy(tile_slice(fp, shape, (0, 0)), tile_slice(gm_dkbeta, shape, (tile, 0)))
        else:
            mem_copy(tile_slice(fp, shape, (0, 0)), retained_dkb)
        if base_ready == 0:
            if const_expr(self.resident_dkg is None):
                _load_valid_half(tile_slice(fp, shape, (1, 0)), tile_slice(gm_dkg, shape, (tile, 0)), valid_rows)
        _load_valid_half(tile_slice(low, shape, (0, 0)), tile_slice(gm_qg, shape, (tile, 0)), valid_rows)
        _load_valid_half(tile_slice(low, shape, (1, 0)), tile_slice(gm_kg, shape, (tile, 0)), valid_rows)

    @jit
    def add_head_row(self, gm_d_query_base, gm_d_query_pair, gm_d_key_base, gm_d_key_pair, flat_row):
        mem_copy(self.fp32_rows[1], tile_slice(gm_d_query_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)))
        mem_copy(self.fp32_rows[3], tile_slice(gm_d_key_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)))
        self._add_head_row(self.fp32_rows[0], self.fp32_rows[1], self.fp32_rows[2], self.fp32_rows[3])

    @jit
    def _add_head_row(self, query_base, query_pair, key_base, key_pair):
        with vf(mode='simd'):
            mask = create_mask(pattern='all')
            vmem_bar('vst_vld')
            for half in range(2):
                offset = half * D_HALF
                q = vadd(vload(self.head_query_sum, offset), vload(query_pair, offset), mask=mask)
                k = vadd(vload(self.head_key_sum, offset), vload(key_pair, offset), mask=mask)
                vstore(self.head_query_sum, offset, q, mask)
                vstore(self.head_key_sum, offset, k, mask)

class StageOneProcess:
    """Run the dependent WY inverse and local-gradient stages per chunk."""

    def __init__(self, fuse_base=False, resident_dr=None, resident_dw=None, adjacent_decay=False, cube_causal=False, panel_causal=False):
        fuse_base = True
        self.vector = StageOneVector(batch_rows=True, fuse_base=fuse_base, resident_dr=resident_dr, resident_dw=resident_dw, direct_results=cube_causal)
        self.vector.defer_terminal_prefix = fuse_base and (not cube_causal)
        self.cube_causal = cube_causal
        resident_wy = fuse_base and (not cube_causal) and self.vector.prefetch_tokens
        wy_results = None
        if resident_wy:
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            panel = _stage_one_scratch('panel_results', dtypes.float32, (3 * CHUNK_SIZE, D_HALF))
            wy_results = tuple((tile_slice(reinterpret(panel, layout=make_layout((3 * CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM))), shape, (i, 0)) for i in range(2)))
        self.matmul = StageOneMatmul(self.vector.causal_results, self.vector.causal_l1, self.vector.stacked_matrix, self.vector.stacked_matrix_residual, wy_results, weighted_resident=fuse_base and (adjacent_decay or panel_causal) and (not cube_causal), token_prefetch=self.vector.prefetch_tokens)
        self.associate = self.matmul.token_cache is not None and (not self.matmul.direct_results)
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.inverse_mask = StageOneInverseMaskVector(self.vector)
            self.causal_operands = StageOneCausalOperandVector(False, self.vector)
            self.causal_result = StageOneCausalResultVector(False, self.vector)
        reuse_causal = adjacent_decay and fuse_base and (not cube_causal)
        self.wy_result = StageOneWyResultVector(self.vector, reuse_causal, True, resident_wy)
        if resident_wy:
            self.wy_result.wy_fp32 = wy_results
        self.base_gradient = BaseGradientVector(self.vector)
        self.value_beta = ValueBetaEpilogueVector(self.vector)
        self.beta_combine = BetaCombineVector(self.vector)
        self.direct_delta = DirectCausalDeltaVector(self.vector, adjacent_decay and (not cube_causal), panel_causal, fuse_base, reuse_causal)
        if self.matmul.weighted_resident:
            self.matmul.weighted_l1 = (self.direct_delta.panel.features[0], self.direct_delta.panel.features[1])
        self.matmul.weighted_l1 = (self.direct_delta.panel.features[0], self.direct_delta.panel.features[1])
        self.wy_operands = StageOneWyOperandVector(self.vector, self.matmul.weighted_l1)
        self.vector.head_batch_rows = 32
        self.base_gradient.batch_rows = 16
        wy_results = (self.direct_delta.panel.query_result, self.direct_delta.panel.key_result)
        self.matmul.wy_results = wy_results
        self.wy_result.wy_fp32 = wy_results
        self.wy_result.resident_gradients = True
        self.wy_result.cache_causal = True
        self.direct_delta.prepared_inputs = True
        self.direct_delta.panel.cache_e_enabled = True
        self.vector.fused_terminal = _stage_one_scratch('terminal', dtypes.float32, (1, SUPPORTED_HEAD_DIM))

    @jit
    def process_chunk(self, gm_inverse, gm_values, gm_keys, gm_gamma, gm_beta, gm_d_v_new_low, gm_d_w_low, gm_weighted_v, gm_weighted_k, gm_d_beta_v, gm_d_beta_k, gm_d_beta_wy, gm_d_lower_unmasked, gm_qg, gm_kg, gm_d_qg, gm_d_kg, gm_d_gate_last, gm_d_query_base, gm_d_key_base, gm_d_gate_base, gm_query, gm_d_Aqk, gm_d_beta_matrix, gm_d_query_pair, gm_d_key_pair, gm_d_gate_pair, gm_d_beta_pair, gm_d_value, gm_d_beta, scale: dtypes.float32, fused_beta: dtypes.int64, inverse_factor: dtypes.float32, chunk, valid_rows, diagonal_ready=0):
        row_ready = dtypes.int32(0)
        inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
        inner_rows = dtypes.int64(CHUNK_SIZE)
        if const_expr(self.associate):
            if self.direct_delta.uniform_eligible:
                inner_rows = valid_rows
        self.matmul.compute_weighted_beta_gradient(inverse, tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), inner_rows=inner_rows)
        if const_expr(self.associate):
            self.matmul.compute_associated_key_gradient(tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)))
        else:
            self.matmul.compute_weighted_beta_gradient(inverse, tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), True)
        self.wy_operands.process_chunk(gm_values, gm_keys, gm_gamma, gm_beta, gm_weighted_v, gm_weighted_k, chunk, valid_rows, self.associate)
        if const_expr(self.matmul.weighted_l1 is None):
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        else:
            cube_sync_all()
            cube_sync_block_arrive(PIPE.MTE3, 8, mode=2)
            vec_sync_block_wait(PIPE.S, 8, mode=2)
        if const_expr(self.associate):
            self.matmul.compute_corrected_inverse_chain(tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        else:
            self.matmul.compute_inverse_chain(inverse, tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)), tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        if const_expr(self.associate):
            diagonal_ready = diagonal_ready * 2
        self.wy_result.process_chunk(gm_d_beta_v, gm_d_beta_k, gm_values, gm_keys, gm_gamma, gm_d_beta_wy, chunk, diagonal_ready, gm_query, gm_d_beta_matrix, gm_d_value, valid_rows)
        if const_expr(not self.vector.fuse_base):
            self.base_gradient.process_chunk(gm_keys, gm_qg, gm_kg, gm_gamma, gm_beta, gm_d_beta_k, gm_d_qg, gm_d_kg, gm_d_gate_last, gm_d_query_base, gm_d_key_base, gm_d_gate_base, chunk, valid_rows)
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        if const_expr(self.cube_causal):
            self.inverse_mask.process_chunk(gm_d_lower_unmasked, None, chunk, valid_rows)
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk)
            _sync_cube_vector_handoff(3, reset_sync_id=True)
            self.causal_operands.process_chunk_pair(gm_query, gm_keys, gm_gamma, gm_beta, gm_d_Aqk, None, None, None, None, None, None, None, None, None, None, scale, chunk, valid_rows, 0, CHUNK_SIZE, 0)
            _sync_cube_vector_handoff(1, reset_sync_id=True)
            self.matmul.compute_causal(None, None, None, None, None, None, None, None, None, None, None, None, None, None)
            _sync_cube_vector_handoff(2, reset_sync_id=True)
            if const_expr(not self.wy_result.cache_causal):
                self.value_beta.process_chunk(gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows)
            if const_expr(self.vector.fuse_base):
                self.vector.prefetch_fused_base(gm_qg, gm_kg, gm_gamma, gm_d_beta_k, gm_d_kg, gm_d_gate_last, chunk, valid_rows)
            self.causal_result.process_chunk(gm_query, gm_keys, gm_gamma, None, None, None, None, None, gm_d_query_pair, gm_d_key_pair, gm_d_gate_pair, gm_d_beta_pair, chunk, valid_rows, 0, CHUNK_SIZE, 0, True)
            _sync_cube_vector_handoff(3, reset_sync_id=True)
        else:
            row_ready = self.direct_delta.process_chunk(gm_query, gm_keys, gm_gamma, gm_beta, gm_d_Aqk, gm_d_lower_unmasked, gm_d_query_pair, gm_d_key_pair, gm_d_gate_pair, gm_d_beta_pair, gm_d_beta_matrix, scale, chunk, valid_rows, gm_d_beta_k, gm_d_kg, gm_gamma)
            if const_expr(not self.wy_result.cache_causal):
                self.value_beta.process_chunk(gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows)
            if const_expr(self.vector.fuse_base):
                if row_ready != 3:
                    self.vector.prefetch_fused_base(gm_qg, gm_kg, gm_gamma, gm_d_beta_k, gm_d_kg, gm_d_gate_last, chunk, valid_rows, row_ready)
            if const_expr(self.vector.fuse_base):
                vec_sync_all()
                onchip_rewind(reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(3, reset_sync_id=True)
        owned = dtypes.int32(0)
        if const_expr(self.vector.fuse_base):
            owned = row_ready
        if owned:
            self.beta_combine.process_owned_rows(gm_d_beta_wy, gm_d_beta, chunk, valid_rows, fused_beta, inverse_factor)
        elif get_subblock_id() == 0:
            self.beta_combine.process_chunk_single_pair(gm_beta, gm_d_beta_wy, gm_d_beta_pair, gm_d_beta, chunk, valid_rows, fused_beta, inverse_factor)
        if const_expr(not self.vector.fuse_base):
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        return row_ready

@jit
def _finish_masked_track_chunk(gm_effective_query, gm_effective_key, gm_value, gm_activated_beta, gm_Akk, gm_saved_qg, gm_saved_kg, gm_g_cumsum, gm_stage_two_d_v_new, gm_stage_two_d_w, gm_stage_two_d_qg, gm_stage_two_d_kg, gm_stage_two_d_Aqk, gm_stage_two_d_gate_last, gm_task_metadata, gm_sequence_lengths, gm_public_d_value, gm_public_d_beta, gm_raw_gate, gm_A_log, gm_dt_bias, gm_q_rstd, gm_k_rstd, gm_public_d_query, gm_public_d_key, gm_public_d_gate, gm_public_dA, gm_public_dBias, gm_inverse, gm_values, gm_keys, gm_gamma, gm_beta, gm_d_v_new_low, gm_d_w_low, gm_weighted_v, gm_weighted_k, gm_d_beta_v, gm_d_beta_k, gm_d_beta_wy, gm_d_lower_unmasked, gm_qg, gm_kg, gm_d_qg, gm_d_kg, gm_d_gate_last, gm_d_query_base, gm_d_key_base, gm_d_gate_base, gm_query, gm_d_Aqk, gm_d_beta_matrix, gm_d_query_pair, gm_d_key_pair, gm_d_gate_pair, gm_d_beta_pair, gm_d_value, gm_d_beta, scale: dtypes.float32, fused_beta: dtypes.int64, inverse_factor: dtypes.float32, heads_per_key_head: dtypes.int64, fused_gate: dtypes.int64, has_bias: dtypes.int64, use_l2norm: dtypes.int64, softplus: dtypes.int64, lower_bound: dtypes.float32, beta_fp32: Constexpr[bool], padded_layout: dtypes.int64, recompute_single_chunk_alog: dtypes.int64, selected_task: dtypes.int64, selected_chunk: dtypes.int64, staged: Constexpr[bool]=False, panel_causal: Constexpr[bool]=False, resident_dr=None, resident_dw=None, resident_dqg=None, task_context=None, cached_dr_low=None, phase_handoff: Constexpr[bool]=False):
    global_flags = gm_d_beta_matrix.view(dtype=dtypes.uint32)
    global_gm_d_query_base = gm_d_query_base
    global_gm_d_key_base = gm_d_key_base
    global_gm_d_query_pair = gm_d_query_pair
    global_gm_d_key_pair = gm_d_key_pair
    process = StageOneProcess(fuse_base=panel_causal, panel_causal=panel_causal, resident_dr=resident_dr, resident_dw=resident_dw)
    process.direct_delta.flag_base = global_flags
    vector = process.vector
    block_idx = get_block_idx()
    task = selected_task
    if const_expr(task_context is not None):
        gradient_slot = get_block_idx()
        if const_expr(staged):
            gradient_slot = task_context[6] + selected_task + selected_chunk
    else:
        gradient_slot = _gradient_slot(gm_task_metadata, gm_sequence_lengths, task, selected_chunk, staged)
    if const_expr(task_context is not None):
        seq_idx, compact_token_start, first_chunk, chunks, seq_len, value_head, flat_chunk_start = task_context
    else:
        seq_idx, compact_token_start, first_chunk, chunks, seq_len, value_head, flat_chunk_start = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head // heads_per_key_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    qg_source = gm_saved_qg[raw_batch, value_head, None, None]
    kg_source = gm_saved_kg[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    d_w_source = gm_stage_two_d_w[0, 0, None, None]
    d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_kg_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    chunk = selected_chunk
    if const_expr(phase_handoff):
        if chunk >= chunks:
            vec_sync_block_wait(PIPE.S, 10, mode=2)
    if fused_gate:
        if chunk < chunks:
            vector.begin_gate_task()
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            scratch_slot = block_idx * heads_per_key_head + value_head % heads_per_key_head
            valid_rows = seq_len - chunk * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
            raw_row_start = raw_token_start + chunk * CHUNK_SIZE
            compact_row_start = gradient_slot * CHUNK_SIZE
            inverse_batch = dtypes.int64(raw_batch)
            inverse_row_start = raw_row_start
            if not padded_layout:
                inverse_batch = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
                inverse_row_start = 0
            inverse_source = gm_Akk[inverse_batch, value_head, None, None]
            d_Aqk_source = gm_stage_two_d_Aqk[gradient_slot, 0, None, None]
            gm_inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0))
            gm_values = tile_slice(gm_values, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_keys = tile_slice(gm_keys, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_gamma = tile_slice(gm_gamma, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_v_new_low = tile_slice(cached_dr_low, (CHUNK_SIZE, KEY_DIM), (block_idx, 0))
            gm_d_w_low = tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_weighted_v = tile_slice(gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_weighted_k = tile_slice(gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_beta_v = tile_slice(gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_beta_k = tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_beta_wy = tile_slice(gm_d_beta_wy, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_lower_unmasked = tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0))
            gm_qg = tile_slice(gm_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_kg = tile_slice(gm_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_qg = tile_slice(gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_kg = tile_slice(gm_d_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_gate_last = tile_slice(gm_d_gate_last, (1, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_query_base = tile_slice(gm_d_query_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_key_base = tile_slice(gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_gate_base = tile_slice(gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_query = tile_slice(gm_query, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_Aqk = tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0))
            gm_d_beta_matrix = tile_slice(gm_d_beta_matrix, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_query_pair = tile_slice(gm_d_query_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_key_pair = tile_slice(gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_gate_pair = tile_slice(gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0))
            gm_d_beta_pair = tile_slice(gm_d_beta_pair, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_value = _full_token_tile(value_destination, raw_row_start, VALUE_DIM)
            gm_d_beta = tile_slice(gm_d_beta, (CHUNK_SIZE,), (scratch_slot,))
            scratch_chunk = 0
            process.direct_delta.flag_offset = scratch_slot * CHUNK_SIZE
            gm_query = _full_token_tile(query_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_keys = _full_token_tile(key_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_values = _full_token_tile(value_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_gamma = _full_token_tile(gamma_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_qg = _full_token_tile(qg_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_kg = _full_token_tile(kg_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_d_qg = _full_token_tile(d_qg_source, compact_row_start, SUPPORTED_HEAD_DIM)
            gm_d_kg = _full_token_tile(d_kg_source, compact_row_start, SUPPORTED_HEAD_DIM)
            gm_d_Aqk = _full_token_tile(d_Aqk_source, 0, CHUNK_SIZE)
            if const_expr(not phase_handoff):
                if get_subblock_id() == 0:
                    vector.load_fp32_row(d_gate_last_source, gradient_slot, gm_d_gate_last, scratch_chunk, True, SUPPORTED_HEAD_DIM, 6)
            diagonal_ready = 0
            half_start = get_subblock_id() * (CHUNK_SIZE // 2)
            destination_row = scratch_chunk * CHUNK_SIZE + half_start
            if valid_rows == CHUNK_SIZE:
                gm_inverse = _full_token_tile(inverse_source, inverse_row_start, CHUNK_SIZE)
            else:
                vector.load_full_chunk_rows(inverse_source, inverse_row_start + half_start, gm_inverse, destination_row, CHUNK_SIZE, valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)), column_limit=valid_rows)
            vector.load_full_chunk_rows(d_w_source, compact_row_start + half_start, gm_d_w_low, destination_row, SUPPORTED_HEAD_DIM, True, 1, valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)), resident=resident_dw)
            if const_expr(vector.correct_wy_diagonal):
                if valid_rows == CHUNK_SIZE:
                    diagonal_ready = 1
            if get_subblock_id() == 0:
                if valid_rows == CHUNK_SIZE:
                    if beta_source.physical_layout.stride[-2] == 1:
                        vector.load_contiguous_beta_chunk(beta_source, raw_row_start, gm_beta, scratch_chunk)
                    else:
                        vector.load_strided_beta_chunk(beta_source, raw_row_start, gm_beta, scratch_chunk)
                else:
                    vector.load_beta_window(beta_source, raw_row_start, gm_beta, scratch_chunk, valid_rows)
            if const_expr(phase_handoff):
                vec_sync_block_wait(PIPE.S, 10, mode=2)
                # AIV 0 consumes both key halves; AIV 1 must publish first.
                if get_subblock_id() == 0:
                    vector.load_fp32_row(d_gate_last_source, gradient_slot, gm_d_gate_last, scratch_chunk, True, SUPPORTED_HEAD_DIM, 6)
            _sync_cube_vector_handoff(0, reset_sync_id=True)
            process.direct_delta.panel.norm_context = (gm_q_rstd, gm_k_rstd, gm_public_d_query, gm_public_d_key, raw_batch, qk_head, raw_row_start, use_l2norm, gm_qg, gm_kg, gm_d_qg, gm_d_gate_last)
            row_ready = process.process_chunk(gm_inverse, gm_values, gm_keys, gm_gamma, gm_beta, gm_d_v_new_low, gm_d_w_low, gm_weighted_v, gm_weighted_k, gm_d_beta_v, gm_d_beta_k, gm_d_beta_wy, gm_d_lower_unmasked, gm_qg, gm_kg, gm_d_qg, gm_d_kg, gm_d_gate_last, gm_d_query_base, gm_d_key_base, gm_d_gate_base, gm_query, gm_d_Aqk, gm_d_beta_matrix, gm_d_query_pair, gm_d_key_pair, gm_d_gate_pair, gm_d_beta_pair, gm_d_value, gm_d_beta, scale, fused_beta, inverse_factor, scratch_chunk, valid_rows, diagonal_ready)
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            index = (scratch_chunk * 2 + get_subblock_id(), 0)
            if row_ready == 0:
                mem_copy(vector.batch_fp32[0], tile_slice(gm_d_query_pair, shape, index))
                mem_copy(vector.batch_fp32[1], tile_slice(gm_d_key_pair, shape, index))
                mem_copy(vector.batch_fp32[2], tile_slice(gm_d_gate_pair, shape, index))
            if row_ready == 0:
                _load_valid_half(vector.batch_bf16[0], tile_slice(gm_query, shape, index), valid_rows)
            if row_ready == 0:
                _load_valid_half(vector.batch_bf16[1], tile_slice(gm_keys, shape, index), valid_rows)
            norm = FusedBaseNorm(vector)
            if row_ready == 0:
                _load_valid_half(norm.gamma, tile_slice(gm_gamma, shape, index), valid_rows)
            norm.dqg = resident_dqg
            if row_ready >= 1:
                cached_norm = CachedStageBase(vector)
                cached_norm.dqg = resident_dqg
                cached_norm._base_without_norm(get_subblock_id() * (CHUNK_SIZE // 2), valid_rows)
            else:
                norm._base_without_norm(get_subblock_id() * (CHUNK_SIZE // 2), valid_rows)
            if heads_per_key_head == 1:
                _finish_stage_norm_rows(norm, gm_q_rstd, gm_k_rstd, gm_public_d_query, gm_public_d_key, raw_batch, qk_head, raw_row_start, use_l2norm, valid_rows)
            else:
                mem_copy(tile_slice(gm_d_query_pair, shape, index), vector.batch_fp32[0])
                mem_copy(tile_slice(gm_d_key_pair, shape, index), vector.batch_fp32[1])
            alog = 0.0
            if fused_gate:
                alog = gm_A_log[value_head]
            store_alog = 1
            if recompute_single_chunk_alog and chunks == 1:
                store_alog = 0
            GenericRowGate(vector).run_resident(raw_gate_source, gm_dt_bias, gm_d_beta_matrix, gate_destination, gm_public_dA, gm_public_dBias, scratch_chunk, raw_row_start, valid_rows, value_head, has_bias, alog, lower_bound, fused_gate, softplus, store_alog)
            half_start = get_subblock_id() * (CHUNK_SIZE // 2)
            if get_subblock_id() == 0:
                beta_output_rows = valid_rows
                if recompute_single_chunk_alog:
                    if chunks == 1:
                        beta_output_rows = 0
                if beta_output_rows == CHUNK_SIZE and beta_destination.physical_layout.stride[-2] == 1:
                    vector.store_contiguous_beta_chunk(gm_d_beta, scratch_chunk, beta_destination, raw_row_start)
                    beta_output_rows = 0
                if beta_output_rows > 0:
                    vector.store_beta_window(gm_d_beta, scratch_chunk, beta_destination, raw_row_start, beta_output_rows)
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
    cube_sync_block_wait(PIPE.S, 1, mode=2)
    onchip_rewind(reset_sync_id=True)
    gm_d_query_base = global_gm_d_query_base
    gm_d_key_base = global_gm_d_key_base
    gm_d_query_pair = global_gm_d_query_pair
    gm_d_key_pair = global_gm_d_key_pair
    if gm_effective_query.shape[2] > 0 and heads_per_key_head > 1 and (value_head % heads_per_key_head == heads_per_key_head - 1):
        chunk_start = selected_chunk * CHUNK_SIZE
        valid = min(CHUNK_SIZE, max(seq_len - chunk_start, 0))
        for row in range(get_subblock_id(), valid, get_subblock_dim()):
            vector.begin_head_row()
            for local_head in range(heads_per_key_head):
                scratch_row = (block_idx * heads_per_key_head + local_head) * CHUNK_SIZE + row
                vector.add_head_row(gm_d_query_base, gm_d_query_pair, gm_d_key_base, gm_d_key_pair, scratch_row)
            vector.finish_head_row(gm_effective_query, gm_effective_key, gm_q_rstd, gm_k_rstd, gm_public_d_query, gm_public_d_key, raw_batch, qk_head, raw_token_start + chunk_start + row, raw_batch, raw_token_start + chunk_start + row, use_l2norm)
    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(gm_public_d_value, gm_public_d_beta, gm_public_d_gate, gm_public_d_query, gm_public_d_key, seq_idx, value_head, heads_per_key_head, seq_len)
    # GQA merge/padding still uses UF after the preceding handoff.
    vec_sync_all()

@jit
def _initialize_backward_gradients(dA, dBias, fused_gate: dtypes.int64):
    if fused_gate:
        if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
            zeros = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 128)))
            _zero_parameter_tile(zeros)
            first = (2 * get_block_idx() + get_subblock_id()) * 16
            step = 2 * get_block_num() * 16
            for row in range(first, dA.shape[0], step):
                valid = min(16, dA.shape[0] - row)
                mem_copy(dBias[row:row + valid, None], zeros[:valid, None])
                mem_copy(dA[row:row + valid, :8], zeros[:valid, :8])
        else:
            zeros = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)))
            with vf(mode='simd'):
                mask, _ = update_mask(D_HALF, elem_bits=32)
                zero = vdups(0.0, dtypes.float32, mask=mask)
                vstore(zeros, 0, zero, mask)
                vstore(zeros, D_HALF, zero, mask)
            first = get_block_idx() * get_subblock_dim() + get_subblock_id()
            step = get_block_num() * get_subblock_dim()
            for value_head in range(first, dA.shape[0], step):
                mem_copy(tile_slice(dBias, (1, SUPPORTED_HEAD_DIM), (value_head, 0)), zeros)
                mem_copy(tile_slice(dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (value_head, 0)), tile_slice(zeros, (1, GATE_SCALAR_TRANSFER_WIDTH), (0, 0)))
    _sync_cube_vector_handoff(0)

class StageTwoMatmul(common.StageTwoMatmul):

    def compute_saved_state_cached(self, gm_token, gm_state_high, gm_result, transpose_state: bool, reuse_token, reuse_state, gm_state_residual=None):
        if not reuse_token:
            mem_copy(self.token_left_l1.next_write(), gm_token)
        if const_expr(gm_state_high.memloc == MemLoc.L1):
            high_source = gm_state_high
        else:
            if not reuse_state or gm_state_residual is not None:
                mem_copy(self.state_l1.next_write(), gm_state_high)
            high_source = self.state_l1.next_read()
        mem_copy(self.token_l0a.next_write(), self.token_left_l1.next_read())
        mem_copy(self.state_l0b.next_write(), permute(high_source, (1, 0)) if transpose_state else high_source)
        result = self.token_result_l0c.next_write()
        token = self.token_l0a.next_read()
        matmul(result, token, self.state_l0b.next_read(), init=True)
        if gm_state_residual is not None:
            if const_expr(gm_state_residual.memloc == MemLoc.L1):
                low_source = gm_state_residual
            else:
                mem_copy(self.state_l1.next_write(), gm_state_residual)
                low_source = self.state_l1.next_read()
            mem_copy(self.state_l0b.next_write(), permute(low_source, (1, 0)) if transpose_state else low_source)
            matmul(result, token, self.state_l0b.next_read(), init=False)
        mem_copy(gm_result, self.token_result_l0c.next_read().partition(dim=0))

    def compute_value_state_cached(self, gm_token, gm_state_high, gm_state_residual, gm_result):
        """Accumulate BF16 high and residual state products in FP32 L0C."""
        result = self.token_result_l0c.next_write()
        if const_expr(gm_state_high.memloc == MemLoc.L1):
            high_source = gm_state_high
        else:
            mem_copy(self.state_l1.next_write(), gm_state_high)
            high_source = self.state_l1.next_read()
        mem_copy(self.token_l0a.next_write(), self.token_right_l1.next_read())
        mem_copy(self.state_l0b.next_write(), permute(high_source, (1, 0)))
        token_left = self.token_l0a.next_read()
        matmul(result, token_left, self.state_l0b.next_read(), init=True)
        if const_expr(gm_state_residual.memloc == MemLoc.L1):
            low_source = gm_state_residual
        else:
            mem_copy(self.state_l1.next_write(), gm_state_residual)
            low_source = self.state_l1.next_read()
        mem_copy(self.state_l0b.next_write(), permute(low_source, (1, 0)))
        matmul(result, token_left, self.state_l0b.next_read(), init=False)
        if gm_result.memloc == MemLoc.UB:
            mem_copy(gm_result, self.token_result_l0c.next_read().partition(dim=0))
        else:
            mem_copy(gm_result, self.token_result_l0c.next_read())

    def compute_d_Aqk(self, gm_d_output, gm_v_new, gm_result):
        mem_copy(self.token_left_l1.next_write(), gm_d_output)
        mem_copy(self.token_right_l1.next_write(), gm_v_new)
        source = self.token_left_l1.next_read()
        left = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, KEY_DIM)), depth=1)
        left_frame = left.next_write()
        mem_copy(tile_slice(left_frame, (CHUNK_SIZE, KEY_DIM), (0, 0)), source)
        mem_copy(tile_slice(left_frame, (CHUNK_SIZE, KEY_DIM), (1, 0)), source)
        mem_copy(self.token_l0b.next_write(), self.token_right_l1.next_read())
        result = _cube_ring(MemLoc.L0C, dtypes.float32, make_layout((2 * CHUNK_SIZE, CHUNK_SIZE)), depth=1)
        matmul(result.next_write(), left.next_read(), self.token_l0b.next_read(), init=True)
        mem_copy(gm_result, result.next_read().partition(dim=0))

class StageTwoReversePostVector:

    def __init__(self, resident_dw, resident_dqg):
        self.dqg = resident_dqg
        self.dw = resident_dw
        self.result = _FixedScratchSlot(self.dqg)

    @jit
    def finish_token_gradient(self, gm_destination, scale: dtypes.float32, dw_result: Constexpr[bool]=False):
        result = self.dw if dw_result else self.dqg
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            for i in drange(CHUNK_SIZE * KEY_DIM // (2 * D_HALF), unroll=4):
                offset = i * D_HALF
                vstore(result, offset, vmuls(vload(result, offset), scale, mask=full), full)
            vmem_bar('vst_vld')

class ResidentBackwardCastVector(common.BackwardCastVector):

    def __init__(self, width: int, rows: int, resident_source):
        self.width = width
        self.rows = rows
        self.source = _FixedScratchSlot(resident_source)
        low_storage = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows, width)), depth=1).next_write()
        self.destination = _FixedScratchSlot(low_storage[:rows, None])
        self.residual_destination = None

    @jit
    def _cast(self, source, destination):
        with vf(mode='simd'):
            mask = create_mask(pattern='all')
            for row in range(source.shape[-2]):
                for half in range(self.width // D_HALF):
                    so = row * source.physical_layout.stride[0] + half * D_HALF
                    do = row * destination.physical_layout.stride[0] + half * D_HALF
                    value = vload(source, so)
                    low = vcast(value, dtypes.bfloat16, mask=mask)
                    vstore(source, so, vsub(value, vcast(low, dtypes.float32, mask=mask), mask=mask), mask)
                    vstore_pack(destination, do, low, mask, pack_mode=PackMode.B32_TO_B16)
            vmem_bar('vst_vld')

class ResidentStateL1:
    """Cast both states and retain their original 128-FMA gate contraction."""
    def __init__(self):
        self.current = Buffer(MemLoc.UB, dtypes.float32, make_layout((VALUE_DIM, D_HALF)))
        self.saved = Buffer(MemLoc.UB, dtypes.float32, make_layout((VALUE_DIM, D_HALF)))
        shape = make_layout((VALUE_DIM, D_HALF))
        physical = make_layout((D_HALF // 16, VALUE_DIM // 16, 16, 16), stride=(VALUE_DIM * 16 + 16, 256, 16, 1))
        packed_arena = Buffer(MemLoc.UB, dtypes.uint8, make_layout((4 * (VALUE_DIM * D_HALF + D_HALF) * 2,)))
        self.packed = tuple(reinterpret(packed_arena, offset=i * (VALUE_DIM * D_HALF + D_HALF) * 2, dtype=dtypes.bfloat16, layout=shape, physical_layout=physical, data_format='nz') for i in range(4))
        self.gate = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, D_HALF)))
        l1_arena = Buffer(MemLoc.L1, dtypes.uint8, make_layout((4 * VALUE_DIM * KEY_DIM * 2,)), data_format='nd')
        self.current_high_l1, self.current_low_l1, self.saved_high_l1, self.saved_low_l1 = tuple(reinterpret(l1_arena, offset=i * VALUE_DIM * KEY_DIM * 2, dtype=dtypes.bfloat16, layout=make_layout((VALUE_DIM, KEY_DIM)), physical_layout=make_layout((KEY_DIM // 16, VALUE_DIM // 16, 16, 16)), data_format='nz') for i in range(4))

    @jit
    def _store(self, destination, row, value):
        mask16, _ = update_mask(D_HALF, elem_bits=16)
        bits = common.vreinterpret(common.vpack(common.vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16), dtypes.bfloat16)
        common.vstore_strided(destination, row * 16, bits, mask16, block_stride=destination.physical_layout.stride[0] // 16, repeat_stride=0)

    @jit
    def _convert(self, split_saved: Constexpr[bool]):
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            total0 = zero
            total1 = zero
            total2 = zero
            total3 = zero
            for group in drange(VALUE_DIM // 4, unroll=1):
                for lane in (0, 1, 2, 3):
                    row = group * 4 + lane
                    value = vload(self.current, row * D_HALF)
                    saved = vload(self.saved, row * D_HALF)
                    if const_expr(lane == 0):
                        total0 = common.vmadd(value, saved, total0, mask=full)
                    elif const_expr(lane == 1):
                        total1 = common.vmadd(value, saved, total1, mask=full)
                    elif const_expr(lane == 2):
                        total2 = common.vmadd(value, saved, total2, mask=full)
                    elif const_expr(lane == 3):
                        total3 = common.vmadd(value, saved, total3, mask=full)
                    hi = vcast(value, dtypes.bfloat16, mask=full)
                    lo = vcast(common.vsub(value, vcast(hi, dtypes.float32, mask=full), mask=full), dtypes.bfloat16, mask=full)
                    saved_hi = vcast(saved, dtypes.bfloat16, mask=full)
                    self._store(self.packed[0], row, hi)
                    self._store(self.packed[1], row, lo)
                    self._store(self.packed[2], row, saved_hi)
                    if const_expr(split_saved):
                        saved_lo = vcast(common.vsub(saved, vcast(saved_hi, dtypes.float32, mask=full), mask=full), dtypes.bfloat16, mask=full)
                        self._store(self.packed[3], row, saved_lo)
            total = vadd(vadd(total0, total1, mask=full), vadd(total2, total3, mask=full), mask=full)
            common.vstore(self.gate, 0, total, full)
            common.vmem_bar('vst_vld')

    @jit
    def run(self, current, saved, gate, split_saved):
        mem_copy(self.current, tile_slice(current, (VALUE_DIM, D_HALF), (0, get_subblock_id())))
        mem_copy(self.saved, tile_slice(saved, (VALUE_DIM, D_HALF), (0, get_subblock_id())))
        if split_saved:
            self._convert(True)
        else:
            self._convert(False)
        for destination, source in zip((self.current_high_l1, self.current_low_l1, self.saved_high_l1), self.packed[:3]):
            mem_copy(destination.partition(dim=1, part_id=get_subblock_id()), source)
        if split_saved:
            mem_copy(self.saved_low_l1.partition(dim=1, part_id=get_subblock_id()), self.packed[3])
        mem_copy(tile_slice(gate, (1, D_HALF), (0, get_subblock_id())), self.gate)

class ResidentStateWindows(StageTwoVector):
    def __init__(self, states, dr):
        work = states.packed[2]
        self.low_window = _FixedScratchSlot(reinterpret(work, dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)), physical_layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)), data_format='nd'))
        self.fp_window = _FixedScratchSlot(dr)
        self.state_row = _FixedScratchSlot(reinterpret(work, offset=8192, dtype=dtypes.float32, layout=make_layout((1, KEY_DIM)), physical_layout=make_layout((1, KEY_DIM)), data_format='nd'))

@jit
def _finish_track_chunk(gm_v_new, gm_chunk_states, gm_output_gradient, gm_task_metadata, gm_sequence_lengths, gm_d_v_new, gm_d_qg, gm_d_kg, gm_d_w, gm_d_gate_last, gm_state_gradients, gm_masked_v_new, gm_masked_output_gradient, gm_d_v_new_scratch, gm_d_v_new_low, gm_d_kg_scratch, gm_d_qg_scratch, gm_d_w_scratch, gm_state_high, gm_state_residual, gm_saved_state_high, gm_d_Aqk, scale: dtypes.float32, padded_layout: dtypes.int64, selected_task: dtypes.int64, selected_chunk: dtypes.int64, staged: Constexpr[bool]=False, resident_dr=None, resident_dw=None, resident_dqg=None, task_context=None, resident_dkg=None, resident_aqk=None):
    """Finish the current chunk using the two live per-core state slots."""
    fused_state = ResidentStateL1()
    matmul = StageTwoMatmul()
    vector = ResidentStateWindows(fused_state, resident_dr)
    post_vector = StageTwoReversePostVector(resident_dw, resident_dqg)
    d_v_new_cast = ResidentBackwardCastVector(VALUE_DIM, rows=32, resident_source=resident_dr)
    block_idx = get_block_idx()
    saved_split = gm_task_metadata[_metadata.HEADER_VALUE_HEADS] != gm_task_metadata[_metadata.HEADER_QUERY_HEADS]
    task = selected_task
    if const_expr(task_context is not None):
        gradient_slot = get_block_idx()
        if const_expr(staged):
            gradient_slot = task_context[6] + selected_task + selected_chunk
    else:
        gradient_slot = _gradient_slot(gm_task_metadata, gm_sequence_lengths, task, selected_chunk, staged)
    if const_expr(task_context is not None):
        seq_idx, compact_token_start, first_chunk, chunks, seq_len, value_head, flat_chunk_start = task_context
    else:
        seq_idx, compact_token_start, first_chunk, chunks, seq_len, value_head, flat_chunk_start = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_source = gm_d_v_new[0, 0, None, None]
    d_qg_destination = gm_d_qg[0, 0, None, None]
    d_kg_destination = gm_d_kg[0, 0, None, None]
    d_w_destination = gm_d_w[0, 0, None, None]
    d_gate_destination = gm_d_gate_last[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * CHUNK_SIZE
        if valid_rows > CHUNK_SIZE:
            valid_rows = CHUNK_SIZE
        source_row_start = source_token_start + chunk * CHUNK_SIZE
        compact_row_start = gradient_slot * CHUNK_SIZE
        direct_gm = 0
        if v_new_source.shape[-2] >= CHUNK_SIZE and v_new_source.physical_layout.stride[-1] == 1 and (output_source.shape[-2] >= CHUNK_SIZE) and (output_source.physical_layout.stride[-1] == 1) and (d_v_new_source.shape[-2] >= CHUNK_SIZE) and (d_v_new_source.physical_layout.stride[-1] == 1) and (d_qg_destination.shape[-2] >= CHUNK_SIZE) and (d_qg_destination.physical_layout.stride[-1] == 1) and (d_kg_destination.shape[-2] >= CHUNK_SIZE) and (d_kg_destination.physical_layout.stride[-1] == 1) and (d_w_destination.shape[-2] >= CHUNK_SIZE) and (d_w_destination.physical_layout.stride[-1] == 1):
            if valid_rows == CHUNK_SIZE:
                direct_gm = 1
        if direct_gm == 1:
            value_tile = _full_token_tile(v_new_source, source_row_start, VALUE_DIM)
            output_tile = _full_token_tile(output_source, source_token_start + chunk * CHUNK_SIZE, VALUE_DIM)
            d_value_tile = _full_token_tile(d_v_new_source, compact_row_start, VALUE_DIM)
            d_qg_tile = _full_token_tile(d_qg_destination, compact_row_start, KEY_DIM)
            d_kg_tile = _full_token_tile(d_kg_destination, compact_row_start, KEY_DIM)
            d_w_tile = _full_token_tile(d_w_destination, compact_row_start, KEY_DIM)
            current_state = tile_slice(gm_state_gradients, (VALUE_DIM, KEY_DIM), (2 * gradient_slot + 1, 0))
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[state_batch, value_head, state_chunk, None, None]
            fused_state.run(current_state, saved_state, tile_slice(d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)), saved_split)
            d_v_new_cast.run(d_value_tile, tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)))
            d_gate_last = tile_slice(d_gate_destination, (1, KEY_DIM), (gradient_slot, 0))
            cube_sync_all()
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=2)
            cube_sync_block_wait(PIPE.S, 0, mode=2)
            onchip_rewind(reset_sync_id=False)
            matmul.compute_d_Aqk(output_tile, value_tile, resident_aqk)
            if saved_split:
                matmul.compute_saved_state_cached(output_tile, fused_state.saved_high_l1, post_vector.result.next_write(), True, True, False, fused_state.saved_low_l1)
            else:
                matmul.compute_saved_state_cached(output_tile, fused_state.saved_high_l1, post_vector.result.next_write(), True, True, False)
            post_vector.finish_token_gradient(d_qg_tile, scale)
            if saved_split:
                matmul.compute_saved_state_cached(tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, resident_dw, True, False, False)
            else:
                matmul.compute_saved_state_cached(tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, resident_dw, True, False, True)
            post_vector.finish_token_gradient(d_w_tile, -1.0, dw_result=True)
            if const_expr(resident_dkg is not None):
                matmul.compute_value_state_cached(value_tile, fused_state.current_high_l1, fused_state.current_low_l1, resident_dkg)
            else:
                matmul.compute_value_state_cached(value_tile, fused_state.current_high_l1, fused_state.current_low_l1, d_kg_tile)
            if const_expr(not staged):
                _sync_cube_vector_handoff(3)
        else:
            row = get_subblock_id() * (CHUNK_SIZE // 2)
            valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
            vector.copy_window(v_new_source, source_row_start + row, tile_slice(gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), row, valid, KEY_DIM, False)
            vector.copy_window(output_source, source_token_start + chunk * CHUNK_SIZE + row, tile_slice(gm_masked_output_gradient, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), row, valid, KEY_DIM, False)
            vector.copy_window(d_v_new_source, compact_row_start + row, tile_slice(gm_d_v_new_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), row, valid, KEY_DIM, True)
            current_state = tile_slice(gm_state_gradients, (VALUE_DIM, KEY_DIM), (2 * gradient_slot + 1, 0))
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[state_batch, value_head, state_chunk, None, None]
            fused_state.run(current_state, saved_state, tile_slice(d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)), saved_split)
            d_v_new_cast.run(tile_slice(gm_d_v_new_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), True)
            d_gate_last = tile_slice(d_gate_destination, (1, KEY_DIM), (gradient_slot, 0))
            cube_sync_all()
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=2)
            cube_sync_block_wait(PIPE.S, 0, mode=2)
            onchip_rewind(reset_sync_id=False)
            matmul.compute_d_Aqk(tile_slice(gm_masked_output_gradient, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), tile_slice(gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), resident_aqk)
            if saved_split:
                matmul.compute_saved_state_cached(tile_slice(gm_masked_output_gradient, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, post_vector.result.next_write(), True, True, False, fused_state.saved_low_l1)
            else:
                matmul.compute_saved_state_cached(tile_slice(gm_masked_output_gradient, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, post_vector.result.next_write(), True, True, False)
            post_vector.finish_token_gradient(tile_slice(gm_d_qg_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)), scale)
            if saved_split:
                matmul.compute_saved_state_cached(tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, resident_dw, True, False, False)
            else:
                matmul.compute_saved_state_cached(tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.saved_high_l1, resident_dw, True, False, True)
            post_vector.finish_token_gradient(tile_slice(gm_d_w_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)), -1.0, dw_result=True)
            if const_expr(resident_dkg is not None):
                matmul.compute_value_state_cached(tile_slice(gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.current_high_l1, fused_state.current_low_l1, resident_dkg)
            else:
                matmul.compute_value_state_cached(tile_slice(gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), fused_state.current_high_l1, fused_state.current_low_l1, tile_slice(gm_d_kg_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)))
            _sync_cube_vector_handoff(2)
            row = get_subblock_id() * (CHUNK_SIZE // 2)
            valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
            compact_row = compact_row_start + row
            if const_expr(resident_dkg is None):
                vector.copy_window(tile_slice(gm_d_kg_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)), row, d_kg_destination, compact_row, valid, KEY_DIM, True)
            if const_expr(not staged):
                _sync_cube_vector_handoff(3)

@jit
def _finish_stage_norm_rows(norm, gm_qstd, gm_kstd, gm_public_q, gm_public_k, batch, head, row_start, use_norm, valid):
    first = get_subblock_id() * (CHUNK_SIZE // 2)
    active = max(0, min(CHUNK_SIZE // 2, valid - first))
    if use_norm:
        q_dst = tile_slice(norm.qstd, (CHUNK_SIZE // 2, 1), (0, 0))
        k_dst = tile_slice(norm.kstd, (CHUNK_SIZE // 2, 1), (0, 0))
        q_src = _token_rows_tile(gm_qstd[batch, head, None, None], row_start + first, CHUNK_SIZE // 2, 1)
        k_src = _token_rows_tile(gm_kstd[batch, head, None, None], row_start + first, CHUNK_SIZE // 2, 1)
        _load_valid_half(q_dst, q_src, valid)
        _load_valid_half(k_dst, k_src, valid)
    norm.s._finish_single_head_batch(norm.q, norm.q, norm.k, norm.k, norm.qnorm, norm.knorm, norm.qout, norm.kout, norm.qstd, norm.kstd, use_norm)
    if active > 0:
        mem_copy(_token_rows_tile(gm_public_q[batch, head, None, None], row_start + first, CHUNK_SIZE // 2, KEY_DIM)[:active, None], norm.qout[:active, None], options=copy_options(l2_cache_ctl=4))
        mem_copy(_token_rows_tile(gm_public_k[batch, head, None, None], row_start + first, CHUNK_SIZE // 2, KEY_DIM)[:active, None], norm.kout[:active, None], options=copy_options(l2_cache_ctl=4))

class FusedBaseNorm(common.FusedBaseNorm):

    @jit
    def _half(self, row, half, first, valid, terminal, last_g, last_dg, beta, mask, norm: Constexpr[bool]):
        offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
        key = vcast(vload_unpack(self.knorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        query = vdups(0.0, dtypes.float32, mask=mask)
        if const_expr(norm):
            query = vcast(vload_unpack(self.qnorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        qg = vcast(vload_unpack(self.qg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        kg = vcast(vload_unpack(self.kg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        gamma = vload(self.gamma, offset)
        e = vexp(gamma, mask=mask)
        dkt = vmul(beta, vload(self.dkb, offset), mask=mask)
        dqg = vload(self.dqg, offset)
        dkg = vload(self.dkg, offset)
        kr = vmul(kg, dkg, mask=mask)
        rho = vexp(vsub(last_g, gamma, mask=mask), mask=mask)
        qgrad = vmul(e, dqg, mask=mask)
        kgrad = vadd(vmul(e, dkt, mask=mask), vmul(rho, dkg, mask=mask), mask=mask)
        ktilde = vmul(e, key, mask=mask)
        gbase = vsub(vadd(vmul(qg, dqg, mask=mask), vmul(ktilde, dkt, mask=mask), mask=mask), kr, mask=mask)
        terminal = vadd(terminal, kr, mask=mask)
        gtail = vadd(vadd(gbase, terminal, mask=mask), vmul(e, last_dg, mask=mask), mask=mask)
        if const_expr(self.s.defer_terminal_prefix):
            initial_half = veqs(vdups(first, dtypes.int32, mask=mask), 0, mask=mask)
            gtail = vselect(vsub(gtail, terminal, mask=mask), gtail, cond_mask=initial_half)
        is_last = veqs(vdups(first + row, dtypes.int32, mask=mask), valid - 1, mask=mask)
        gbase = vselect(gtail, gbase, cond_mask=is_last)
        ggrad = vadd(gbase, vload(self.g, offset), mask=mask)
        qgrad = vadd(qgrad, vload(self.q, offset), mask=mask)
        kgrad = vadd(kgrad, vload(self.k, offset), mask=mask)
        return (qgrad, kgrad, ggrad, terminal, query, key)
from cannbotdsl.ops.reg import veqs

class CachedStageBase(FusedBaseNorm):
    @jit
    def _half(self, row, half, first, valid, terminal, last_g, last_dg, beta, mask, norm: Constexpr[bool]):
        offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
        key = vcast(vload_unpack(self.knorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        query = vdups(0.0, dtypes.float32, mask=mask)
        if const_expr(norm):
            query = vcast(vload_unpack(self.qnorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        qg = vcast(vload_unpack(self.qg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        kg = vcast(vload_unpack(self.kg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        gamma = vload(self.gamma, offset)
        e = vload(self.s.wy_diagonal_residual[1], offset)
        dkt = vmul(beta, vload(self.dkb, offset), mask=mask)
        dqg = vload(self.dqg, offset)
        dkg = vload(self.dkg, offset)
        kr = vmul(kg, dkg, mask=mask)
        rho = vexp(vsub(last_g, gamma, mask=mask), mask=mask)
        qgrad = vmul(e, dqg, mask=mask)
        kgrad = vadd(vmul(e, dkt, mask=mask), vmul(rho, dkg, mask=mask), mask=mask)
        ktilde = vmul(e, key, mask=mask)
        gbase = vsub(vadd(vmul(qg, dqg, mask=mask), vmul(ktilde, dkt, mask=mask), mask=mask), kr, mask=mask)
        terminal = vadd(terminal, kr, mask=mask)
        gtail = vadd(vadd(gbase, terminal, mask=mask), vmul(e, last_dg, mask=mask), mask=mask)
        if const_expr(self.s.defer_terminal_prefix):
            initial_half = veqs(vdups(first, dtypes.int32, mask=mask), 0, mask=mask)
            gtail = vselect(vsub(gtail, terminal, mask=mask), gtail, cond_mask=initial_half)
        is_last = veqs(vdups(first + row, dtypes.int32, mask=mask), valid - 1, mask=mask)
        gbase = vselect(gtail, gbase, cond_mask=is_last)
        ggrad = vadd(gbase, vload(self.g, offset), mask=mask)
        qgrad = vadd(qgrad, vload(self.q, offset), mask=mask)
        kgrad = vadd(kgrad, vload(self.k, offset), mask=mask)
        return (qgrad, kgrad, ggrad, terminal, query, key)

    @jit
    def _half_interior(self, row, half, first, valid, terminal, last_g, last_dg, beta, mask, norm: Constexpr[bool]):
        offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
        key = vcast(vload_unpack(self.knorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        query = vdups(0.0, dtypes.float32, mask=mask)
        if const_expr(norm):
            query = vcast(vload_unpack(self.qnorm, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        qg = vcast(vload_unpack(self.qg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        kg = vcast(vload_unpack(self.kg, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
        gamma = vload(self.gamma, offset)
        e = vload(self.s.wy_diagonal_residual[1], offset)
        dkt = vmul(beta, vload(self.dkb, offset), mask=mask)
        dqg = vload(self.dqg, offset)
        dkg = vload(self.dkg, offset)
        kr = vmul(kg, dkg, mask=mask)
        rho = vexp(vsub(last_g, gamma, mask=mask), mask=mask)
        qgrad = vmul(e, dqg, mask=mask)
        kgrad = vadd(vmul(e, dkt, mask=mask), vmul(rho, dkg, mask=mask), mask=mask)
        ktilde = vmul(e, key, mask=mask)
        gbase = vsub(vadd(vmul(qg, dqg, mask=mask), vmul(ktilde, dkt, mask=mask), mask=mask), kr, mask=mask)
        terminal = vadd(terminal, kr, mask=mask)
        ggrad = vadd(gbase, vload(self.g, offset), mask=mask)
        qgrad = vadd(qgrad, vload(self.q, offset), mask=mask)
        kgrad = vadd(kgrad, vload(self.k, offset), mask=mask)
        return (qgrad, kgrad, ggrad, terminal, query, key)


vload_broadcast = common.vload_broadcast
vmadd = common.vmadd

class StageDenseCausalMatmul(common.CenteredCausalMatmul):
    def __init__(self, shared, masked=False):
        self.shared = shared
        self.masked = masked
        self.norm_context = None
        self.cache_e_enabled = False
        self.local_scale = shared.prefetch_tokens
        self.compact_features = shared.fuse_base
        shape = make_layout((CHUNK_SIZE // 2, 2 * D_HALF))
        self.q = reinterpret(shared.batch_fp32[0], layout=shape)
        self.k = reinterpret(shared.batch_fp32[1], layout=shape)
        self.g = reinterpret(shared.batch_fp32[2], layout=shape)
        self.dq = reinterpret(shared.wy_diagonal_residual[0], layout=shape)
        self.dk = reinterpret(shared.wy_diagonal_residual[1], layout=shape)
        self.beta = shared.beta_tile
        self.forward = self.k if self.compact_features else reinterpret(shared.value_output.next_write(), dtype=dtypes.float32, layout=shape)
        results = _stage_one_scratch('panel_results', dtypes.float32, (3 * CHUNK_SIZE + (2 * shared.skew_bytes + D_HALF * 4 - 1) // (D_HALF * 4), D_HALF))
        result_storage = results
        results = reinterpret(results, layout=make_layout((3 * CHUNK_SIZE // 2, 2 * D_HALF)))
        self.query_result = reinterpret(result_storage, offset=0 * (CHUNK_SIZE // 2 * SUPPORTED_HEAD_DIM * 4 + shared.skew_bytes), layout=make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)))
        self.key_result = reinterpret(result_storage, offset=1 * (CHUNK_SIZE // 2 * SUPPORTED_HEAD_DIM * 4 + shared.skew_bytes), layout=make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)))
        self.col_result = reinterpret(result_storage, offset=2 * (CHUNK_SIZE // 2 * SUPPORTED_HEAD_DIM * 4 + shared.skew_bytes), layout=make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)))
        self.range_flag = shared.fp32_rows[12]
        self.common_gamma = shared.fp32_rows[13]
        self.diagonal = shared.fp32_rows[14]
        self.coefficients = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, CHUNK_SIZE)))
        key_pool = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=1).next_write()
        feature_pool = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((4 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=1).next_write()
        self.key_high = key_pool[:CHUNK_SIZE, None]
        self.key_low = key_pool[CHUNK_SIZE:2 * CHUNK_SIZE, None]
        self.query_beta_high = feature_pool[:2 * CHUNK_SIZE, None]
        self.query_beta_low = feature_pool[2 * CHUNK_SIZE:4 * CHUNK_SIZE, None]
        self.features = (self.key_high, self.query_beta_high[:CHUNK_SIZE, None], self.query_beta_high[CHUNK_SIZE:2 * CHUNK_SIZE, None])
        self.coefficients_low = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, CHUNK_SIZE)))
        self.fused_coefficient_scale = False

class StagePipelinedCausalMatmul(StageDenseCausalMatmul):
    @jit
    def _publish_key_features(self, valid):
        work = self.shared.value_gradient.next_write()
        shape = make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM))
        high = reinterpret(work, offset=0, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        low = reinterpret(work, offset=24576, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            active = full
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                reference = common.vload_broadcast(self.g, row * SUPPORTED_HEAD_DIM)
                for half in drange(2, unroll_full=True):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    shifted = vsub(vload(self.g, offset), reference, mask=full)
                    if const_expr(self.masked):
                        active = vlts(vdups(first + row, dtypes.int32, mask=full), valid, mask=full)
                        shifted = vselect(shifted, zero, cond_mask=active)
                    inverse = vexp(vmuls(shifted, -1.0, mask=full), mask=full)
                    if const_expr(self.masked):
                        inverse = vselect(inverse, zero, cond_mask=active)
                    ki = vcast(vload_unpack(self.shared.batch_bf16[1], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                    kv = vmul(ki, inverse, mask=full)
                    self._split_store(high, low, row, kv, full, half)
                    vstore(self.g, offset, inverse, full)
            vmem_bar('vst_vld')
        mem_copy(tile_slice(self.key_high, (32, 128), (get_subblock_id(), 0)), high)
        mem_copy(tile_slice(self.key_low, (32, 128), (get_subblock_id(), 0)), low)
        cube_sync_all()
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
        cube_sync_block_wait(PIPE.S, 1, mode=2)
        onchip_rewind(reset_sync_id=True)

    @jit
    def _publish_forward_features(self, valid):
        work = self.shared.value_gradient.next_write()
        extra = self.shared.value_output.next_write()
        shape = make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM))
        high_q = reinterpret(work, offset=8192, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        high_b = reinterpret(work, offset=16384, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        low_q = reinterpret(extra, offset=0, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        low_b = reinterpret(extra, offset=8192, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        raw_gamma = reinterpret(self.shared.wy_diagonal_residual[0], layout=shape)
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            factor = common.vload_broadcast(self.diagonal, 0)
            active = full
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                reference = common.vload_broadcast(raw_gamma, row * SUPPORTED_HEAD_DIM)
                for half in drange(2, unroll_full=True):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    shifted = vsub(vload(raw_gamma, offset), reference, mask=full)
                    if const_expr(self.masked):
                        active = vlts(vdups(first + row, dtypes.int32, mask=full), valid, mask=full)
                        shifted = vselect(shifted, zero, cond_mask=active)
                    forward = vexp(shifted, mask=full)
                    if const_expr(self.masked):
                        forward = vselect(forward, zero, cond_mask=active)
                    qi = vcast(vload_unpack(self.shared.batch_bf16[0], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                    ki = vcast(vload_unpack(self.shared.batch_bf16[1], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                    qv = vmul(qi, forward, mask=full)
                    bv = vmul(vmul(ki, common.vload_broadcast(self.beta, first + row), mask=full), forward, mask=full)
                    if const_expr(self.local_scale and not self.fused_coefficient_scale):
                        qv = vmul(qv, factor, mask=full)
                        bv = vmul(bv, factor, mask=full)
                    self._split_store(high_q, low_q, row, qv, full, half)
                    self._split_store(high_b, low_b, row, bv, full, half)
                    vstore(self.forward, offset, forward, full)
            vmem_bar('vst_vld')
        mem_copy(tile_slice(self.features[1], (32, 128), (get_subblock_id(), 0)), high_q)
        mem_copy(tile_slice(self.features[2], (32, 128), (get_subblock_id(), 0)), high_b)
        mem_copy(tile_slice(self.query_beta_low[:64, None], (32, 128), (get_subblock_id(), 0)), low_q)
        mem_copy(tile_slice(self.query_beta_low[64:128, None], (32, 128), (get_subblock_id(), 0)), low_b)
        cube_sync_all()
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 2, mode=2)
        cube_sync_block_wait(PIPE.S, 2, mode=2)
        onchip_rewind(reset_sync_id=True)

    @jit
    def _compute_rows(self):
        row_a = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, 2 * CHUNK_SIZE)), depth=1)
        row_b = _cube_ring(MemLoc.L0B, dtypes.bfloat16, make_layout((2 * D_HALF, 2 * CHUNK_SIZE)), depth=1)
        row_c = _cube_ring(MemLoc.L0C, dtypes.float32, make_layout((2 * CHUNK_SIZE, 2 * D_HALF)), depth=1)
        a = row_a.next_write()
        for part in (0, 1):
            mem_copy(tile_slice(a, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, part)), self.coefficients)
        b = row_b.next_write()
        mem_copy(tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 0)), permute(self.key_high, (1, 0)))
        mem_copy(tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 1)), permute(self.key_low, (1, 0)))
        a = row_a.next_read()
        b = row_b.next_read()
        result = row_c.next_write()
        matmul(result, a, b, init=True)
        row_a_low = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, 2 * CHUNK_SIZE)), depth=1, _slot=1)
        a_low = row_a_low.next_write()
        mem_copy(tile_slice(a_low, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 0)), self.coefficients_low)
        if const_expr(not self.shared.compact_stage):
            mem_copy(tile_slice(a_low, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 1)), self.coefficients_low)
            matmul(result, row_a_low.next_read(), b, init=False)
        else:
            matmul(result, tile_slice(row_a_low.next_read(), (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 0)), tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 0)), init=False)
        row_output = row_c.next_read()
        query_slice = tile_slice(row_output, (CHUNK_SIZE, 2 * D_HALF), (0, 0))
        key_slice = tile_slice(row_output, (CHUNK_SIZE, 2 * D_HALF), (1, 0))
        query_output = reinterpret(query_slice, layout=make_layout((CHUNK_SIZE, 2 * D_HALF)), physical_layout=query_slice.physical_layout, data_format='nz')
        key_output = reinterpret(key_slice, layout=make_layout((CHUNK_SIZE, 2 * D_HALF)), physical_layout=key_slice.physical_layout, data_format='nz')
        mem_copy(self.query_result, query_output.partition(dim=0))
        mem_copy(self.key_result, key_output.partition(dim=0))

    @jit
    def _compute_columns(self):
        col_a = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, 4 * CHUNK_SIZE)), depth=1)
        col_b = _cube_ring(MemLoc.L0B, dtypes.bfloat16, make_layout((2 * D_HALF, 4 * CHUNK_SIZE)), depth=1)
        col_c = _cube_ring(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, 2 * D_HALF)), depth=1, _slot=1)
        a = col_a.next_write()
        for part in (0, 1):
            mem_copy(tile_slice(a, (CHUNK_SIZE, 2 * CHUNK_SIZE), (0, part)), permute(self.coefficients, (1, 0)))
        b = col_b.next_write()
        mem_copy(tile_slice(b, (2 * D_HALF, 2 * CHUNK_SIZE), (0, 0)), permute(self.query_beta_high, (1, 0)))
        mem_copy(tile_slice(b, (2 * D_HALF, 2 * CHUNK_SIZE), (0, 1)), permute(self.query_beta_low, (1, 0)))
        a = col_a.next_read()
        b = col_b.next_read()
        result = col_c.next_write()
        matmul(result, a, b, init=True)
        col_a_low = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, 4 * CHUNK_SIZE)), depth=1, _slot=1)
        a_low = col_a_low.next_write()
        for part in (0, 1):
            mem_copy(tile_slice(a_low, (CHUNK_SIZE, 2 * CHUNK_SIZE), (0, part)), permute(self.coefficients_low, (1, 0)))
        matmul(result, col_a_low.next_read(), b, init=False)
        mem_copy(self.col_result, col_c.next_read().partition(dim=0))
    @jit
    def compute(self, coefficients, lower, valid, gm_flags, chunk, gm_dkb=None, gm_dkg=None, gm_gamma=None):
        for owner in range(2):
            mem_copy(tile_slice(self.common_gamma, (1, CHUNK_SIZE // 2), (0, owner)), gm_flags[chunk * CHUNK_SIZE + 1 + owner:chunk * CHUNK_SIZE + 2 + owner, 8:8 + CHUNK_SIZE // 2])
        self._publish_coefficients(coefficients, lower, valid)
        if const_expr(self.shared.fuse_base and gm_dkb is not None and (gm_dkg is not None)):
            mem_copy(self.shared.wy_diagonal_residual[0], self.g)
        if const_expr(self.cache_e_enabled and self.shared.compact_stage):
            mem_copy(self.shared.wy_diagonal_residual[1], self.k)
        self._publish_key_features(valid)
        self._compute_rows()
        self._publish_forward_features(valid)
        self._compute_columns()
        if const_expr(self.compact_features and self.norm_context is not None):
            self._prefetch_base(gm_dkb, gm_dkg, gm_gamma, chunk, valid)
        elif const_expr(self.shared.fuse_base and gm_dkb is not None and (gm_dkg is not None)):
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            tile = (chunk * 2 + get_subblock_id(), 0)
            fp = self.shared.value_gradient.next_write()
            if const_expr(self.shared.resident_dkg is None):
                mem_copy(tile_slice(fp, shape, (1, 0)), tile_slice(gm_dkg, shape, tile))
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            one, _ = update_mask(1, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=full)
            vstore(self.shared.partial_beta, 0, zero, full)
            factor = vload_broadcast(self.diagonal, 0)
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                beta_sum = zero
                cached_beta = vload_broadcast(self.beta, first + row)
                for half in drange(2, unroll_full=True):
                    offset = row * 2 * D_HALF + half * D_HALF
                    cached_q_product = vload(self.query_result, offset)
                    cached_k_product = vload(self.key_result, offset)
                    cached_col_product = vload(self.col_result, offset)
                    forward = vload(self.forward, offset)
                    inverse = vload(self.g, offset)
                    dq = vmul(forward, cached_q_product, mask=full) if self.fused_coefficient_scale else vmul(vmul(forward, cached_q_product, mask=full), factor, mask=full)
                    kr = vmul(forward, cached_k_product, mask=full) if self.fused_coefficient_scale else vmul(vmul(forward, cached_k_product, mask=full), factor, mask=full)
                    if const_expr(self.local_scale):
                        col = vmul(inverse, cached_col_product, mask=full)
                    else:
                        col = vmul(inverse, cached_col_product, mask=full) if self.fused_coefficient_scale else vmul(vmul(inverse, cached_col_product, mask=full), factor, mask=full)
                    key_row = vmul(cached_beta, kr, mask=full)
                    if const_expr(self.compact_features):
                        raw_q = vcast(vload_unpack(self.shared.batch_bf16[0], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                        k = vcast(vload_unpack(self.shared.batch_bf16[1], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                        qvalue = vmul(raw_q, forward, mask=full)
                        if const_expr(self.local_scale):
                            qvalue = qvalue if self.fused_coefficient_scale else vmul(qvalue, factor, mask=full)
                        q = qvalue
                    else:
                        q = vmul(vload(self.q, offset), forward, mask=full)
                        k = vload(self.k, offset)
                    raw_forward = forward
                    raw_inverse = inverse
                    k_inverse_high = vmul(k, raw_inverse, mask=full)
                    bk = vmul(vmul(k, cached_beta, mask=full), raw_forward, mask=full)
                    if const_expr(self.local_scale):
                        bk = bk if self.fused_coefficient_scale else vmul(bk, factor, mask=full)
                    bk_high = bk
                    dg = vsub(vadd(vmul(q, cached_q_product, mask=full), vmul(bk_high, cached_k_product, mask=full), mask=full), vmul(k_inverse_high, cached_col_product, mask=full), mask=full)
                    if const_expr(not self.local_scale):
                        dg = dg if self.fused_coefficient_scale else vmul(dg, factor, mask=full)
                    vstore(self.q, offset, dq, full)
                    vstore(self.k, offset, vadd(key_row, col, mask=full), full)
                    vstore(self.g, offset, dg, full)
                    beta_sum = vmadd(k, kr, beta_sum, mask=full)
                vstore_first(self.shared.partial_beta, first + row, vreduce_sum(beta_sum, mask=full))
            vmem_bar('vst_vld')
        ready = dtypes.int32(1)
        if const_expr(self.compact_features and self.norm_context is not None):
            ready = 3
        return ready


vneg = common.vneg
RoundingMode = common.RoundingMode

class StageCoalescedCausalMatmul(StagePipelinedCausalMatmul):
    def __init__(self, shared, masked=False):
        StagePipelinedCausalMatmul.__init__(self, shared, masked=masked)
        storage = common._stage_one_scratch('panel_results', dtypes.float32, (3 * CHUNK_SIZE + (2 * shared.skew_bytes + D_HALF * 4 - 1) // (D_HALF * 4), D_HALF))
        self.row_results = reinterpret(storage, layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)))
        self.query_result = tile_slice(self.row_results, (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM), (0, 0))
        self.key_result = tile_slice(self.row_results, (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM), (1, 0))
    @jit
    def _publish_coefficients(self, a, lower, valid):
        work = self.shared.value_gradient.next_write()
        planes = tuple((reinterpret(work, offset=16384 + i * 4096, dtype=dtypes.bfloat16, data_format='nz', layout=make_layout((CHUNK_SIZE // 2, CHUNK_SIZE))) for i in range(4)))
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            scale = vload_broadcast(self.diagonal, 8)
            gamma_columns = vload(self.common_gamma, 0)
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                token = first + row
                causal, _ = update_mask(token + 1, elem_bits=32)
                delta = vsub(vload_broadcast(self.common_gamma, token), gamma_columns, mask=full)
                delta = vselect(delta, zero, cond_mask=causal)
                decay = vexp(delta, mask=full)
                if const_expr(self.fused_coefficient_scale):
                    a_value = vmul(vselect(vmuls(vload(a, token * CHUNK_SIZE), self.input_attention_scale, mask=full), zero, cond_mask=causal), decay, mask=full)
                else:
                    a_value = vmul(vselect(vload(a, token * CHUNK_SIZE), zero, cond_mask=causal), decay, mask=full)
                if const_expr(self.fused_coefficient_scale):
                    strict, _ = update_mask(token, elem_bits=32)
                    l_value = vmul(vselect(vneg(vload(lower, token * CHUNK_SIZE), mask=full), zero, cond_mask=strict), decay, mask=full)
                else:
                    l_value = vmul(vload(lower, token * CHUNK_SIZE), decay, mask=full)
                if const_expr(self.masked):
                    active = vlts(vdups(token, dtypes.int32, mask=full), valid, mask=full)
                    a_value = vselect(a_value, zero, cond_mask=active)
                    l_value = vselect(l_value, zero, cond_mask=active)
                af = a_value if self.fused_coefficient_scale else vmul(a_value, scale, mask=full)
                lf = l_value if self.fused_coefficient_scale else vmul(l_value, scale, mask=full)
                a_high = vcast(af, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
                l_high = vcast(lf, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
                a_low = vcast(vsub(af, vcast(a_high, dtypes.float32, mask=full), mask=full), dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
                l_low = vcast(vsub(lf, vcast(l_high, dtypes.float32, mask=full), mask=full), dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
                self._store_bf16(planes[2], row, a_low, full)
                self._store_bf16(planes[3], row, l_low, full)
                self._store_bf16(planes[0], row, a_high, full)
                self._store_bf16(planes[1], row, l_high, full)
            vmem_bar('vst_vld')
        mem_copy(tile_slice(self.coefficients, (CHUNK_SIZE // 2, CHUNK_SIZE), (2 * get_subblock_id(), 0)), planes[0])
        mem_copy(tile_slice(self.coefficients, (CHUNK_SIZE // 2, CHUNK_SIZE), (2 * get_subblock_id() + 1, 0)), planes[1])

        mem_copy(tile_slice(self.coefficients_low, (CHUNK_SIZE // 2, CHUNK_SIZE), (2 * get_subblock_id(), 0)), planes[2])
        mem_copy(tile_slice(self.coefficients_low, (CHUNK_SIZE // 2, CHUNK_SIZE), (2 * get_subblock_id() + 1, 0)), planes[3])


    @jit
    def _compute_rows(self):
        row_a = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, 2 * CHUNK_SIZE)), depth=1)
        row_b = _cube_ring(MemLoc.L0B, dtypes.bfloat16, make_layout((2 * D_HALF, 2 * CHUNK_SIZE)), depth=1)
        row_c = _cube_ring(MemLoc.L0C, dtypes.float32, make_layout((2 * CHUNK_SIZE, 2 * D_HALF)), depth=1)
        a = row_a.next_write()
        for part in (0, 1):
            mem_copy(tile_slice(a, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, part)), self.coefficients)
        b = row_b.next_write()
        mem_copy(tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 0)), permute(self.key_high, (1, 0)))
        mem_copy(tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 1)), permute(self.key_low, (1, 0)))
        a = row_a.next_read()
        b = row_b.next_read()
        result = row_c.next_write()
        matmul(result, a, b, init=True)
        row_a_low = _cube_ring(MemLoc.L0A, dtypes.bfloat16, make_layout((2 * CHUNK_SIZE, 2 * CHUNK_SIZE)), depth=1, _slot=1)
        a_low = row_a_low.next_write()
        mem_copy(tile_slice(a_low, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 0)), self.coefficients_low)
        if const_expr(not self.shared.compact_stage):
            mem_copy(tile_slice(a_low, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 1)), self.coefficients_low)
            matmul(result, row_a_low.next_read(), b, init=False)
        else:
            matmul(result, tile_slice(row_a_low.next_read(), (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 0)), tile_slice(b, (2 * D_HALF, CHUNK_SIZE), (0, 0)), init=False)
        mem_copy(self.row_results, row_c.next_read().partition(dim=0))

    @jit
    def _publish_forward_features(self, valid):
        work = self.shared.value_gradient.next_write()
        extra = self.shared.value_output.next_write()
        shape = make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM))
        high_q = reinterpret(work, offset=8192, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        high_b = reinterpret(work, offset=16384, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        low_q = reinterpret(extra, offset=0, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        low_b = reinterpret(extra, offset=8192, dtype=dtypes.bfloat16, data_format='nz', layout=shape)
        raw_gamma = reinterpret(self.shared.wy_diagonal_residual[0], layout=shape)
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        with vf(mode='simd'):
            full = create_mask(pattern='all')
            zero = vdups(0.0, dtypes.float32, mask=full)
            factor = common.vload_broadcast(self.diagonal, 0)
            active = full
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                reference = common.vload_broadcast(raw_gamma, row * SUPPORTED_HEAD_DIM)
                for half in drange(2, unroll_full=True):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    shifted = vsub(vload(raw_gamma, offset), reference, mask=full)
                    if const_expr(self.masked):
                        active = vlts(vdups(first + row, dtypes.int32, mask=full), valid, mask=full)
                        shifted = vselect(shifted, zero, cond_mask=active)
                    forward = vexp(shifted, mask=full)
                    if const_expr(self.masked):
                        forward = vselect(forward, zero, cond_mask=active)
                    qi = vcast(vload_unpack(self.shared.batch_bf16[0], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                    ki = vcast(vload_unpack(self.shared.batch_bf16[1], offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=full)
                    qv = vmul(qi, forward, mask=full)
                    bv = vmul(vmul(ki, common.vload_broadcast(self.beta, first + row), mask=full), forward, mask=full)
                    if const_expr(self.local_scale and not self.fused_coefficient_scale):
                        qv = vmul(qv, factor, mask=full)
                        bv = vmul(bv, factor, mask=full)
                    self._split_store(high_q, low_q, row, qv, full, half)
                    self._split_store(high_b, low_b, row, bv, full, half)
                    vstore(self.forward, offset, forward, full)
            vmem_bar('vst_vld')
        mem_copy(tile_slice(self.query_beta_high, (32, 128), (2 * get_subblock_id(), 0)), high_q)
        mem_copy(tile_slice(self.query_beta_high, (32, 128), (2 * get_subblock_id() + 1, 0)), high_b)
        mem_copy(tile_slice(self.query_beta_low, (32, 128), (2 * get_subblock_id(), 0)), low_q)
        mem_copy(tile_slice(self.query_beta_low, (32, 128), (2 * get_subblock_id() + 1, 0)), low_b)
        cube_sync_all()
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 2, mode=2)
        cube_sync_block_wait(PIPE.S, 2, mode=2)
        onchip_rewind(reset_sync_id=True)
