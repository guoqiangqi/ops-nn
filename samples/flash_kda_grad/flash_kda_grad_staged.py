# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

"Four-stage backward; fused recompute adds a preceding global forward phase."
from cannbotdsl import Buffer, Constexpr, MemLoc, const_expr, dtypes
from cannbotdsl import make_layout, permute
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import (
    create_mask,
    vadd,
    vexp,
    vload,
    vmem_bar,
    vmul,
    vmuls,
    vstore,
    vsub,
)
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
    from .flash_kda_grad import (
        ABI_VERSION,
        BF16_ELEMENT_BYTES,
        BackwardCastVector,
        BetaCombineVector,
        CHUNK_SIZE,
        CUBE_TILE_ROWS,
        D_HALF,
        FP32_ELEMENT_BYTES,
        FusedBaseNorm,
        GATE_SCALAR_TRANSFER_WIDTH,
        HEADER_ABI_VERSION,
        HEADER_MAGIC,
        HEADER_STATUS,
        KEY_DIM,
        LANES,
        MAGIC,
        PIPE,
        PackMode,
        STATUS_OK,
        SUPPORTED_HEAD_DIM,
        StageOneCausalOperandVector,
        StageOneCausalResultVector,
        StageOneInverseMaskVector,
        StageOneMatmul,
        StageOneWyOperandVector,
        StageOneWyResultVector,
        StageTwoMatmulResources,
        StageTwoOutputVector,
        StageTwoPipelineMatmul,
        StageTwoReversePreVector,
        StageTwoVector,
        UnpackMode,
        VALUE_DIM,
        ValueBetaEpilogueVector,
        _FixedScratchSlot,
        _StageOneScratchScope,
        _cube_ring,
        _full_token_tile,
        _gate_parameter_row,
        _gradient_slot,
        _load_valid_half,
        _load_zero_padded,
        _run_single_chunk_gate_sensitivity,
        _stage_one_scratch,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
        _zero_parameter_tile,
        copy_options,
        cube_sync_all,
        cube_sync_block_arrive,
        get_block_num,
        load_bypass,
        reinterpret,
        update_mask,
        vadds,
        vcast,
        vdiv,
        vdups,
        vec_sync_all,
        vec_sync_block_arrive,
        vec_sync_block_wait,
        vload_unpack,
        vlog,
        vlts,
        vmaxs,
        vmins,
        vreduce_sum,
        vselect,
        vstore_first,
        vstore_pack,
    )
else:
    import flash_kda_grad as common
    from flash_kda_grad import (
        ABI_VERSION,
        BF16_ELEMENT_BYTES,
        BackwardCastVector,
        BetaCombineVector,
        CHUNK_SIZE,
        CUBE_TILE_ROWS,
        D_HALF,
        FP32_ELEMENT_BYTES,
        FusedBaseNorm,
        GATE_SCALAR_TRANSFER_WIDTH,
        HEADER_ABI_VERSION,
        HEADER_MAGIC,
        HEADER_STATUS,
        KEY_DIM,
        LANES,
        MAGIC,
        PIPE,
        PackMode,
        STATUS_OK,
        SUPPORTED_HEAD_DIM,
        StageOneCausalOperandVector,
        StageOneCausalResultVector,
        StageOneInverseMaskVector,
        StageOneMatmul,
        StageOneWyOperandVector,
        StageOneWyResultVector,
        StageTwoMatmulResources,
        StageTwoOutputVector,
        StageTwoPipelineMatmul,
        StageTwoReversePreVector,
        StageTwoVector,
        UnpackMode,
        VALUE_DIM,
        ValueBetaEpilogueVector,
        _FixedScratchSlot,
        _StageOneScratchScope,
        _cube_ring,
        _full_token_tile,
        _gate_parameter_row,
        _gradient_slot,
        _load_valid_half,
        _load_zero_padded,
        _run_single_chunk_gate_sensitivity,
        _stage_one_scratch,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
        _zero_parameter_tile,
        copy_options,
        cube_sync_all,
        cube_sync_block_arrive,
        get_block_num,
        load_bypass,
        reinterpret,
        update_mask,
        vadds,
        vcast,
        vdiv,
        vdups,
        vec_sync_all,
        vec_sync_block_arrive,
        vec_sync_block_wait,
        vload_unpack,
        vlog,
        vlts,
        vmaxs,
        vmins,
        vreduce_sum,
        vselect,
        vstore_first,
        vstore_pack,
    )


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
        self.d_v_new_state_matmul = StageTwoPipelineMatmul(
            value_shard_rows, True, resources
        )
        self.d_state_value_matmul = StageTwoPipelineMatmul(
            value_shard_rows, False, resources
        )
        self.state_gradient = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
        )
        self.output_state_gradient = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
        )
        self.gate_last = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM)))

    @jit
    def prepare_state_update(self):
        """Decay and output-state addition need no dR.T @ W result."""
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for key in range(0, KEY_DIM, D_HALF):
                decay = vexp(vload(self.gate_last, key), mask=mask)
                for value in drange(self.live_rows):
                    offset = value * self.state_gradient.physical_layout.stride[0] + key
                    state = vmul(vload(self.state_gradient, offset), decay, mask=mask)
                    output = vmuls(
                        vload(self.output_state_gradient, offset), self.scale, mask=mask
                    )
                    vstore(
                        self.state_gradient,
                        offset,
                        vadd(state, output, mask=mask),
                        mask,
                    )
            vmem_bar("vst_vld")

    @jit
    def finish_state_update(self, contribution):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for offset in range(0, self.live_rows * KEY_DIM, D_HALF):
                value = vsub(
                    vload(self.state_gradient, offset),
                    vload(contribution, offset),
                    mask=mask,
                )
                vstore(self.state_gradient, offset, value, mask)
            vmem_bar("vst_vld")

    @jit
    def run(
        self,
        gm_kg,
        gm_w,
        gm_g_cumsum,
        gm_d_v_new,
        gm_final_state_gradient,
        gm_task_metadata,
        gm_sequence_lengths,
        gm_state_gradients,
        gm_dh0,
        gm_Aqk,
        gm_output_gradient,
        gm_qg,
        gm_masked_aqk,
        gm_masked_output_gradient,
        gm_masked_kg,
        gm_masked_w,
        gm_value_scratch,
        padded_layout: dtypes.int64,
        task_count: dtypes.int64,
    ):
        vector = StageTwoVector()
        aqk_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        do_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, self.value_rows)),
            depth=1,
        )
        aqk_l0a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        do_l0b = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.value_rows, CHUNK_SIZE)),
            depth=1,
        )
        value_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, self.value_rows)),
            depth=1,
        )
        begin, end, step = _metadata._state_loop_bounds(gm_task_metadata)
        for owner in range(begin, end, step):
            task, value_part = _metadata._staged_reverse_owner(owner, self.value_parts)
            value_tile = value_part * 2 + get_subblock_id()
            (
                seq_idx,
                compact_token_start,
                first_chunk,
                chunks,
                seq_len,
                value_head,
                flat_chunk_start,
            ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
            mem_copy(
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                tile_slice(
                    gm_final_state_gradient[seq_idx, value_head, None, None],
                    (self.live_rows, KEY_DIM),
                    (value_tile, 0),
                ),
            )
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
            output_state_gradient_rows = tile_slice(
                self.output_state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
            for reverse_index in range(chunks):
                chunk = chunks - reverse_index - 1
                gradient_slot = _gradient_slot(
                    gm_task_metadata, gm_sequence_lengths, task, chunk, True
                )
                valid_rows = seq_len - chunk * CHUNK_SIZE
                if valid_rows > CHUNK_SIZE:
                    valid_rows = CHUNK_SIZE
                source_row_start = source_token_start + chunk * CHUNK_SIZE
                compact_row_start = gradient_slot * CHUNK_SIZE
                current_state_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, KEY_DIM),
                    (
                        (2 * gradient_slot + 1) * (VALUE_DIM // self.live_rows)
                        + value_tile,
                        0,
                    ),
                )
                mem_copy(
                    current_state_tile,
                    tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                )
                matrix_batch = dtypes.int64(storage_batch)
                matrix_row = source_row_start
                if not padded_layout:
                    matrix_batch = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
                    matrix_row = 0
                matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
                output_source = gm_output_gradient[
                    storage_batch, value_head, None, None
                ]
                direct = 0
                if (
                    valid_rows == CHUNK_SIZE
                    and kg_source.physical_layout.stride[-1] == 1
                    and (w_source.physical_layout.stride[-1] == 1)
                    and (matrix_source.physical_layout.stride[-1] == 1)
                    and (output_source.physical_layout.stride[-1] == 1)
                ):
                    direct = 1
                kg_tile = tile_slice(
                    gm_masked_kg, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)
                )
                w_tile = tile_slice(
                    gm_masked_w, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)
                )
                aqk_tile = tile_slice(
                    gm_masked_aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
                )
                do_tile = tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, VALUE_DIM),
                    (get_block_idx(), 0),
                )
                if direct == 0:
                    row = get_subblock_id() * (CHUNK_SIZE // 2)
                    valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
                    vector.copy_window(
                        kg_source,
                        source_row_start + row,
                        kg_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        w_source,
                        source_row_start + row,
                        w_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        matrix_source,
                        matrix_row + row,
                        aqk_tile,
                        row,
                        valid,
                        CHUNK_SIZE,
                        False,
                        column_limit=valid_rows,
                    )
                    vector.copy_window(
                        output_source,
                        source_row_start + row,
                        do_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    _sync_cube_vector_handoff(0)
                output_state_gradient_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, KEY_DIM),
                    (2 * gradient_slot * (VALUE_DIM // self.live_rows) + value_tile, 0),
                )
                mem_copy(
                    self.gate_last,
                    tile_slice(
                        gate_source,
                        (1, KEY_DIM),
                        (source_row_start + valid_rows - 1, 0),
                    ),
                )
                self.d_v_new_state_matmul._publish_left(self.state_gradient)
                product = self.d_v_new_state_matmul
                if direct == 1:
                    mem_copy(
                        product.token_gm_l1.next_write(),
                        _full_token_tile(kg_source, source_row_start, KEY_DIM),
                    )
                else:
                    mem_copy(product.token_gm_l1.next_write(), kg_tile)
                mem_copy(product.left_l0a.next_write(), product.token_gm_l1.next_read())
                mem_copy(
                    product.right_l0b.next_write(),
                    tile_slice(
                        product.operand_l1.next_read(), product.operand_shape, (0, 0)
                    ),
                )
                total = product.result_l0c.next_write()
                matmul(
                    total,
                    product.left_l0a.next_read(),
                    product.right_l0b.next_read(),
                    init=True,
                )
                if direct == 1:
                    mem_copy(
                        aqk_l1.next_write(),
                        _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE),
                    )
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if direct == 1:
                    mem_copy(
                        do_l1.next_write(),
                        _token_rows_tile(
                            output_source,
                            source_row_start,
                            CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        ),
                    )
                else:
                    mem_copy(
                        do_l1.next_write(),
                        tile_slice(
                            do_tile, (CHUNK_SIZE, self.value_rows), (0, value_part)
                        ),
                    )
                mem_copy(aqk_l0a.next_write(), permute(aqk_l1.next_read(), (1, 0)))
                mem_copy(do_l0b.next_write(), permute(do_l1.next_read(), (1, 0)))
                matmul(total, aqk_l0a.next_read(), do_l0b.next_read(), init=False)
                summed = product.result_l0c.next_read()
                mem_copy(value_l1.next_write(), summed)
                if direct == 1:
                    mem_copy(
                        _token_rows_tile(
                            d_v_new_destination,
                            compact_row_start,
                            CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        ),
                        summed,
                    )
                else:
                    mem_copy(
                        tile_slice(
                            gm_value_scratch,
                            (CHUNK_SIZE, self.value_rows),
                            (get_block_idx(), 0),
                        ),
                        summed,
                    )
                state_product = self.d_state_value_matmul
                if direct == 1:
                    mem_copy(
                        state_product.token_gm_l1.next_write(),
                        _full_token_tile(
                            gm_qg[storage_batch, value_head, None, None],
                            source_row_start,
                            KEY_DIM,
                        ),
                    )
                else:
                    _sync_cube_vector_handoff(2)
                    row = get_subblock_id() * (CHUNK_SIZE // 2)
                    valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
                    vector.copy_window(
                        gm_qg[storage_batch, value_head, None, None],
                        source_row_start + row,
                        kg_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    _sync_cube_vector_handoff(0)
                    mem_copy(state_product.token_gm_l1.next_write(), kg_tile)
                state_product._compute(
                    do_l1.next_read(), state_product.token_gm_l1.next_read()
                )
                mem_copy(output_state_gradient_rows, state_product.next_read())
                if direct == 1:
                    mem_copy(
                        state_product.token_gm_l1.next_write(),
                        _full_token_tile(w_source, source_row_start, KEY_DIM),
                    )
                else:
                    mem_copy(state_product.token_gm_l1.next_write(), w_tile)
                state_product._compute(
                    value_l1.next_read(), state_product.token_gm_l1.next_read()
                )
                if direct == 0:
                    _sync_cube_vector_handoff(1)
                    for row in range(get_subblock_id(), valid_rows, get_subblock_dim()):
                        mem_copy(
                            tile_slice(
                                vector.state_row.next_write(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                            tile_slice(
                                gm_value_scratch,
                                (1, self.value_rows),
                                (get_block_idx() * CHUNK_SIZE + row, 0),
                            ),
                        )
                        mem_copy(
                            tile_slice(
                                d_v_new_destination,
                                (1, self.value_rows),
                                (compact_row_start + row, value_part),
                            ),
                            tile_slice(
                                vector.state_row.next_read(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                        )
                    _sync_cube_vector_handoff(3)
                self.prepare_state_update()
                self.finish_state_update(self.d_state_value_matmul.next_read())
            mem_copy(
                tile_slice(
                    initial_state_gradient, (self.live_rows, KEY_DIM), (value_tile, 0)
                ),
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
            )
            _sync_cube_vector_handoff(3)


@jit
def run_staged_flash_kda_grad(
    stage_two_gm_Aqk,
    stage_two_gm_qg,
    stage_two_gm_kg,
    stage_two_gm_w,
    stage_two_gm_v_new,
    stage_two_gm_g_cumsum,
    stage_two_gm_chunk_states,
    stage_two_gm_output_gradient,
    stage_two_gm_final_state_gradient,
    stage_two_gm_task_metadata,
    stage_two_gm_sequence_lengths,
    stage_two_gm_d_v_new,
    stage_two_gm_d_Aqk,
    stage_two_gm_d_qg,
    stage_two_gm_d_kg,
    stage_two_gm_d_w,
    stage_two_gm_d_gate_last,
    stage_two_gm_dh0,
    stage_two_gm_state_gradients,
    stage_two_gm_masked_aqk,
    stage_two_gm_masked_qg,
    stage_two_gm_masked_v_new,
    stage_two_gm_masked_output_gradient,
    stage_two_gm_d_v_new_output,
    stage_two_gm_d_kg_scratch,
    stage_two_gm_d_v_new_scratch,
    stage_two_gm_d_v_new_low,
    stage_two_gm_d_qg_scratch,
    stage_two_gm_d_w_scratch,
    stage_two_gm_state_high,
    stage_two_gm_state_residual,
    stage_two_gm_saved_state_high,
    stage_one_gm_effective_query,
    stage_one_gm_effective_key,
    stage_one_gm_value,
    stage_one_gm_activated_beta,
    stage_one_gm_Akk,
    stage_one_gm_saved_qg,
    stage_one_gm_saved_kg,
    stage_one_gm_g_cumsum,
    stage_one_gm_stage_two_d_v_new,
    stage_one_gm_stage_two_d_w,
    stage_one_gm_stage_two_d_qg,
    stage_one_gm_stage_two_d_kg,
    stage_one_gm_stage_two_d_Aqk,
    stage_one_gm_stage_two_d_gate_last,
    stage_one_gm_task_metadata,
    stage_one_gm_sequence_lengths,
    stage_one_gm_public_d_value,
    stage_one_gm_public_d_beta,
    stage_one_gm_raw_gate,
    stage_one_gm_A_log,
    stage_one_gm_dt_bias,
    stage_one_gm_q_rstd,
    stage_one_gm_k_rstd,
    stage_one_gm_public_d_query,
    stage_one_gm_public_d_key,
    stage_one_gm_public_d_gate,
    stage_one_gm_public_dA,
    stage_one_gm_public_dBias,
    stage_one_gm_inverse,
    stage_one_gm_values,
    stage_one_gm_keys,
    stage_one_gm_gamma,
    stage_one_gm_beta,
    stage_one_gm_d_v_new_low,
    stage_one_gm_d_w_low,
    stage_one_gm_weighted_v,
    stage_one_gm_weighted_k,
    stage_one_gm_d_beta_v,
    stage_one_gm_d_beta_k,
    stage_one_gm_d_beta_wy,
    stage_one_gm_d_lower_unmasked,
    stage_one_gm_qg,
    stage_one_gm_kg,
    stage_one_gm_d_qg,
    stage_one_gm_d_kg,
    stage_one_gm_d_gate_last,
    stage_one_gm_d_query_base,
    stage_one_gm_d_key_base,
    stage_one_gm_d_gate_base,
    stage_one_gm_query,
    stage_one_gm_d_Aqk,
    stage_one_gm_d_beta_matrix,
    stage_one_gm_d_query_pair,
    stage_one_gm_d_key_pair,
    stage_one_gm_d_gate_pair,
    stage_one_gm_d_beta_pair,
    stage_one_gm_d_value,
    stage_one_gm_d_beta,
    gm_owner_schedule,
    stage_one_fused_beta: dtypes.int64,
    stage_one_heads_per_key_head: dtypes.int64,
    stage_one_fused_gate: dtypes.int64,
    stage_one_has_bias: dtypes.int64,
    stage_one_use_l2norm: dtypes.int64,
    stage_one_softplus: dtypes.int64,
    stage_one_beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    use_full_chunks: Constexpr[bool],
    needs_masked_chunks: Constexpr[bool],
    cube_causal: Constexpr[bool],
    stage_two_scale: dtypes.float32,
    stage_one_scale: dtypes.float32,
    stage_one_inverse_factor: dtypes.float32,
    stage_one_lower_bound: dtypes.float32,
    recomputed: Constexpr[bool],
):
    if const_expr(not recomputed):
        _initialize_backward_gradients(
            stage_one_gm_public_dA, stage_one_gm_public_dBias, stage_one_fused_gate
        )
    task_count = dtypes.int64(
        stage_two_gm_task_metadata[_metadata.HEADER_BATCH]
    ) * dtypes.int64(stage_two_gm_task_metadata[_metadata.HEADER_VALUE_HEADS])
    if (
        stage_two_gm_task_metadata[HEADER_STATUS] != STATUS_OK
        or stage_two_gm_task_metadata[HEADER_MAGIC] != MAGIC
        or stage_two_gm_task_metadata[HEADER_ABI_VERSION] != ABI_VERSION
    ):
        task_count = 0
    first_task, end_task = _metadata._chunk_task_loop_bounds(
        stage_two_gm_task_metadata, stage_one_heads_per_key_head
    )
    if stage_two_gm_task_metadata[_metadata.HEADER_STATE_PARTS] == 1:
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_FULL_VALUE_ROWS)
        reverse.run(
            stage_two_gm_kg,
            stage_two_gm_w,
            stage_two_gm_g_cumsum,
            stage_two_gm_d_v_new,
            stage_two_gm_final_state_gradient,
            stage_two_gm_task_metadata,
            stage_two_gm_sequence_lengths,
            stage_two_gm_state_gradients,
            stage_two_gm_dh0,
            stage_two_gm_Aqk,
            stage_two_gm_output_gradient,
            stage_two_gm_qg,
            stage_two_gm_masked_aqk,
            stage_two_gm_masked_output_gradient,
            stage_two_gm_masked_qg,
            stage_two_gm_masked_v_new,
            stage_two_gm_d_v_new_output,
            padded_layout,
            task_count,
        )
    else:
        onchip_rewind(reset_sync_id=True)
        reverse = StagedReverseState(stage_two_scale, _metadata.STAGED_SPLIT_VALUE_ROWS)
        reverse.run(
            stage_two_gm_kg,
            stage_two_gm_w,
            stage_two_gm_g_cumsum,
            stage_two_gm_d_v_new,
            stage_two_gm_final_state_gradient,
            stage_two_gm_task_metadata,
            stage_two_gm_sequence_lengths,
            stage_two_gm_state_gradients,
            stage_two_gm_dh0,
            stage_two_gm_Aqk,
            stage_two_gm_output_gradient,
            stage_two_gm_qg,
            stage_two_gm_masked_aqk,
            stage_two_gm_masked_output_gradient,
            stage_two_gm_masked_qg,
            stage_two_gm_masked_v_new,
            stage_two_gm_d_v_new_output,
            padded_layout,
            task_count,
        )
    _sync_cube_vector_handoff(1, grid=True)
    _sync_cube_vector_handoff(2, reset_sync_id=True)
    for group in range(
        first_task // stage_one_heads_per_key_head,
        end_task // stage_one_heads_per_key_head,
    ):
        group_task = group * stage_one_heads_per_key_head
        first_chunk, end_chunk = _metadata._staged_chunk_bounds(
            stage_two_gm_task_metadata,
            stage_two_gm_sequence_lengths,
            group_task,
            stage_one_heads_per_key_head,
        )
        for chunk in range(first_chunk, end_chunk):
            for local_head in range(stage_one_heads_per_key_head):
                resident_dqg = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM))
                )
                resident_dr = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM))
                )
                resident_dw = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE // 2, KEY_DIM))
                )
                task = group_task + local_head
                _finish_track_chunk(
                    stage_two_gm_v_new,
                    stage_two_gm_chunk_states,
                    stage_two_gm_output_gradient,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_d_v_new,
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_w,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_state_gradients,
                    stage_two_gm_masked_v_new,
                    stage_two_gm_masked_output_gradient,
                    stage_two_gm_d_v_new_scratch,
                    stage_two_gm_d_v_new_low,
                    stage_two_gm_d_kg_scratch,
                    stage_two_gm_d_qg_scratch,
                    stage_two_gm_d_w_scratch,
                    stage_two_gm_state_high,
                    stage_two_gm_state_residual,
                    stage_two_gm_saved_state_high,
                    stage_two_gm_d_Aqk,
                    stage_two_scale,
                    padded_layout,
                    task,
                    chunk,
                    staged=True,
                    resident_dr=resident_dr,
                    resident_dw=resident_dw,
                    resident_dqg=resident_dqg,
                )
                _sync_cube_vector_handoff(2, reset_sync_id=True)
                with _StageOneScratchScope(
                    resident_dr=resident_dr,
                    resident_dw=resident_dw,
                    panel_results=True,
                    resident_dqg=resident_dqg,
                ) as scratch:
                    _finish_masked_track_chunk(
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_one_gm_saved_qg,
                        stage_one_gm_saved_kg,
                        stage_one_gm_g_cumsum,
                        stage_one_gm_stage_two_d_v_new,
                        stage_one_gm_stage_two_d_w,
                        stage_one_gm_stage_two_d_qg,
                        stage_one_gm_stage_two_d_kg,
                        stage_one_gm_stage_two_d_Aqk,
                        stage_one_gm_stage_two_d_gate_last,
                        stage_one_gm_task_metadata,
                        stage_one_gm_sequence_lengths,
                        stage_one_gm_public_d_value,
                        stage_one_gm_public_d_beta,
                        stage_one_gm_raw_gate,
                        stage_one_gm_A_log,
                        stage_one_gm_dt_bias,
                        stage_one_gm_q_rstd,
                        stage_one_gm_k_rstd,
                        stage_one_gm_public_d_query,
                        stage_one_gm_public_d_key,
                        stage_one_gm_public_d_gate,
                        stage_one_gm_public_dA,
                        stage_one_gm_public_dBias,
                        stage_one_gm_inverse,
                        stage_one_gm_values,
                        stage_one_gm_keys,
                        stage_one_gm_gamma,
                        stage_one_gm_beta,
                        stage_one_gm_d_v_new_low,
                        stage_one_gm_d_w_low,
                        stage_one_gm_weighted_v,
                        stage_one_gm_weighted_k,
                        stage_one_gm_d_beta_v,
                        stage_one_gm_d_beta_k,
                        stage_one_gm_d_beta_wy,
                        stage_one_gm_d_lower_unmasked,
                        stage_one_gm_qg,
                        stage_one_gm_kg,
                        stage_one_gm_d_qg,
                        stage_one_gm_d_kg,
                        stage_one_gm_d_gate_last,
                        stage_one_gm_d_query_base,
                        stage_one_gm_d_key_base,
                        stage_one_gm_d_gate_base,
                        stage_one_gm_query,
                        stage_one_gm_d_Aqk,
                        stage_one_gm_d_beta_matrix,
                        stage_one_gm_d_query_pair,
                        stage_one_gm_d_key_pair,
                        stage_one_gm_d_gate_pair,
                        stage_one_gm_d_beta_pair,
                        stage_one_gm_d_value,
                        stage_one_gm_d_beta,
                        stage_one_scale,
                        stage_one_fused_beta,
                        stage_one_inverse_factor,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        stage_one_lower_bound,
                        stage_one_beta_fp32,
                        padded_layout,
                        stage_one_fused_gate
                        and stage_one_softplus
                        and (stage_one_gm_effective_query.shape[2] > 0)
                        and (stage_one_gm_g_cumsum.shape[2] > 0)
                        and (stage_two_gm_chunk_states.shape[2] > 0),
                        task,
                        chunk,
                        staged=True,
                        resident_dr=scratch.resident_dr,
                        resident_dw=scratch.resident_dw,
                        resident_dqg=scratch.resident_dqg,
                    )
    _sync_cube_vector_handoff(3, reset_sync_id=True)
    if stage_one_fused_gate and stage_one_softplus:
        _run_single_chunk_gate_sensitivity(
            stage_one_gm_effective_query,
            stage_one_gm_effective_key,
            stage_one_gm_value,
            stage_one_gm_g_cumsum,
            stage_one_gm_activated_beta,
            stage_two_gm_chunk_states,
            stage_two_gm_output_gradient,
            stage_two_gm_final_state_gradient,
            stage_one_gm_task_metadata,
            stage_one_gm_sequence_lengths,
            stage_one_gm_public_dA,
            stage_one_gm_public_d_beta,
            stage_one_scale,
            stage_one_heads_per_key_head,
            stage_one_beta_fp32,
            padded_layout,
            stage_one_fused_beta,
            stage_one_inverse_factor,
            recomputed,
            gm_owner_schedule,
            stage_one_gm_d_beta_matrix,
        )


class DirectCausalDeltaVector(common.DirectCausalDeltaVector):
    def __init__(
        self,
        shared,
        adjacent_decay=False,
        panel_causal=False,
        resident_row_output=False,
        prepared_inputs=False,
    ):
        super().__init__(
            shared,
            adjacent_decay=False,
            panel_causal=True,
            resident_row_output=resident_row_output,
            prepared_inputs=prepared_inputs,
        )

    @jit
    def process_chunk(
        self,
        gm_q,
        gm_k,
        gm_g,
        gm_b,
        gm_a,
        gm_l,
        gm_dq,
        gm_dk,
        gm_dg,
        gm_db,
        gm_partial,
        scale,
        chunk,
        valid,
        gm_dkb=None,
        gm_dkg=None,
        gm_gamma=None,
    ):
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
                mem_copy(
                    reinterpret(q, layout=make_layout(load_shape)),
                    tile_slice(gm_q, load_shape, load_index),
                )
                mem_copy(
                    reinterpret(k, layout=make_layout(load_shape)),
                    tile_slice(gm_k, load_shape, load_index),
                )
            else:
                raw_q = self.shared.batch_bf16[0].reinterpret(
                    dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF))
                )
                raw_k = self.shared.batch_bf16[1].reinterpret(
                    dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF))
                )
                mem_copy(
                    reinterpret(raw_q, layout=make_layout(load_shape)),
                    tile_slice(gm_q, load_shape, load_index),
                )
                mem_copy(
                    reinterpret(raw_k, layout=make_layout(load_shape)),
                    tile_slice(gm_k, load_shape, load_index),
                )
                self._convert_qk(raw_q, raw_k, q, k)
            mem_copy(
                reinterpret(g, layout=make_layout(load_shape)),
                tile_slice(gm_g, load_shape, load_index),
            )
            if const_expr(gm_b.dtype == dtypes.float32):
                mem_copy(self.beta, tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)))
            else:
                mem_copy(
                    self.shared.bf16_scalars.next_write(),
                    tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)),
                )
                self._convert_beta(self.shared.bf16_scalars.next_read())
        work = reinterpret(
            self.shared.value_gradient.next_write(),
            layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
        )
        lower = tile_slice(work, (CHUNK_SIZE, D_HALF), (0, 0))
        dg = tile_slice(work, (CHUNK_SIZE, D_HALF), (1, 0))
        coefficients = self.shared.value_output.next_write().reinterpret(
            dtype=dtypes.float32, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
        )
        mem_copy(coefficients, tile_slice(gm_a, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        mem_copy(lower, tile_slice(gm_l, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
        coefficients = self.shared.value_output.next_read().reinterpret(
            dtype=dtypes.float32, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
        )
        row_ready = dtypes.int32(0)
        if const_expr(not self.panel_causal):
            self._prepare_coefficients(coefficients, lower, scale, valid)
        if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
            if self.uniform_eligible:
                if valid <= 8:
                    row_ready = self.column_panel.run_short(
                        coefficients, lower, gm_g, gm_dkb, gm_dkg, scale, chunk, valid
                    )
                else:
                    row_ready = self.column_panel.run(
                        coefficients, lower, gm_g, gm_dkb, gm_dkg, scale, chunk, valid
                    )
            elif const_expr(self.panel_causal):
                if const_expr(not self.prepared_inputs):
                    self.panel.prepare_and_check_range(
                        coefficients,
                        lower,
                        gm_partial,
                        chunk,
                        valid,
                        gm_g,
                        scale,
                        self.prepared_inputs,
                    )
                flags = self.flag_base
                safe_first = load_bypass(
                    flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 1), 0))
                )
                safe_second = load_bypass(
                    flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 2), 0))
                )
                if safe_first == 1065353216 and safe_second == 1065353216:
                    if const_expr(self.prepared_inputs):
                        self.panel.prepare_and_check_range(
                            coefficients,
                            lower,
                            gm_partial,
                            chunk,
                            valid,
                            gm_g,
                            scale,
                            True,
                        )
                    row_ready = self.panel.compute(
                        coefficients,
                        lower,
                        valid,
                        gm_partial,
                        chunk,
                        gm_dkb,
                        gm_dkg,
                        gm_gamma,
                    )
                else:
                    if const_expr(self.prepared_inputs):
                        self._prepare_coefficients(coefficients, lower, scale, valid)
                    if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
                        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                        mem_copy(
                            tile_slice(
                                gm_dkb, shape, (chunk * 2 + get_subblock_id(), 0)
                            ),
                            self.query,
                        )
                        vec_sync_all()
                    self._reload_features(
                        gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid
                    )
                    self._compute(
                        q,
                        k,
                        g,
                        coefficients,
                        lower,
                        dg,
                        self.partial_beta,
                        valid,
                        self.adjacent_decay,
                    )
            else:
                self._compute(
                    q,
                    k,
                    g,
                    coefficients,
                    lower,
                    dg,
                    self.partial_beta,
                    valid,
                    self.adjacent_decay,
                )
        elif const_expr(self.panel_causal):
            if const_expr(not self.prepared_inputs):
                self.panel.prepare_and_check_range(
                    coefficients,
                    lower,
                    gm_partial,
                    chunk,
                    valid,
                    gm_g,
                    scale,
                    self.prepared_inputs,
                )
            flags = self.flag_base
            safe_first = load_bypass(
                flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 1), 0))
            )
            safe_second = load_bypass(
                flags.ptr((self.flag_offset + (chunk * CHUNK_SIZE + 2), 0))
            )
            if safe_first == 1065353216 and safe_second == 1065353216:
                if const_expr(self.prepared_inputs):
                    self.panel.prepare_and_check_range(
                        coefficients, lower, gm_partial, chunk, valid, gm_g, scale, True
                    )
                row_ready = self.panel.compute(
                    coefficients,
                    lower,
                    valid,
                    gm_partial,
                    chunk,
                    gm_dkb,
                    gm_dkg,
                    gm_gamma,
                )
            else:
                if const_expr(self.prepared_inputs):
                    self._prepare_coefficients(coefficients, lower, scale, valid)
                if const_expr(self.prepared_inputs and self.shared.prefetch_tokens):
                    shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                    mem_copy(
                        tile_slice(gm_dkb, shape, (chunk * 2 + get_subblock_id(), 0)),
                        self.query,
                    )
                    vec_sync_all()
                self._reload_features(gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid)
                self._compute(
                    q,
                    k,
                    g,
                    coefficients,
                    lower,
                    dg,
                    self.partial_beta,
                    valid,
                    self.adjacent_decay,
                )
        else:
            self._compute(
                q,
                k,
                g,
                coefficients,
                lower,
                dg,
                self.partial_beta,
                valid,
                self.adjacent_decay,
            )
        if row_ready >= 1:
            if const_expr(not self.resident_row_output):
                row_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                row_tile = (chunk * 2 + feature, 0)
                mem_copy(
                    tile_slice(gm_dq, row_shape, row_tile), self.shared.batch_fp32[0]
                )
                mem_copy(
                    tile_slice(gm_dk, row_shape, row_tile), self.shared.batch_fp32[1]
                )
                mem_copy(
                    tile_slice(gm_dg, row_shape, row_tile), self.shared.batch_fp32[2]
                )
        else:
            mem_copy(
                tile_slice(gm_dq, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                reinterpret(self.dq, layout=make_layout((CHUNK_SIZE, D_HALF))),
            )
            mem_copy(
                tile_slice(gm_dk, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                reinterpret(self.dk, layout=make_layout((CHUNK_SIZE, D_HALF))),
            )
            mem_copy(
                tile_slice(gm_dg, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                tile_slice(
                    reinterpret(
                        self.shared.value_gradient.next_read(),
                        layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
                    ),
                    (CHUNK_SIZE, D_HALF),
                    (1, 0),
                ),
            )
        combine_partial = dtypes.int32(1)
        if const_expr(self.resident_row_output and self.shared.fuse_base):
            if row_ready:
                combine_partial = 0
        if combine_partial:
            mem_copy(
                tile_slice(gm_partial, (1, CHUNK_SIZE), (chunk * CHUNK_SIZE, feature)),
                self.partial_beta,
            )
            if const_expr(self.shared.fuse_base):
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=1)
                vec_sync_block_wait(PIPE.S, 1, mode=1)
                onchip_rewind(reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(1, reset_sync_id=True)
            if get_subblock_id() == 0:
                mem_copy(
                    self.shared.fp32_rows[0],
                    tile_slice(
                        gm_partial, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE, 0)
                    ),
                )
                self._sum_beta(
                    self.shared.fp32_rows[0], self.shared.beta_gradient.next_write()
                )
                mem_copy(
                    tile_slice(gm_db, (CHUNK_SIZE,), (chunk,)),
                    self.shared.beta_gradient.next_read(),
                )
        return row_ready

    @jit
    def _reload_features(self, gm_q, gm_k, gm_g, q, k, g, chunk, feature, valid):
        if const_expr(gm_q.dtype == dtypes.float32):
            load_padded_rows(
                q, tile_slice(gm_q, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid
            )
            load_padded_rows(
                k, tile_slice(gm_k, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid
            )
        else:
            raw_q = self.shared.batch_bf16[0].reinterpret(
                dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF))
            )
            raw_k = self.shared.batch_bf16[1].reinterpret(
                dtype=dtypes.bfloat16, layout=make_layout((CHUNK_SIZE, D_HALF))
            )
            load_padded_rows(
                raw_q, tile_slice(gm_q, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid
            )
            load_padded_rows(
                raw_k, tile_slice(gm_k, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid
            )
            self._convert_qk(raw_q, raw_k, q, k)
        load_padded_rows(
            g, tile_slice(gm_g, (CHUNK_SIZE, D_HALF), (chunk, feature)), valid
        )


@jit
def load_padded_rows(dst, src, valid):
    if valid == dst.shape[0]:
        mem_copy(dst, src)
    else:
        _load_zero_padded(dst, src[:valid, None])


class BaseGradientVector(common.BaseGradientVector):
    @jit
    def _process_chunk_batch(
        self,
        gm_key,
        gm_qg,
        gm_kg,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
    ):
        for group in range(CHUNK_SIZE // self.batch_rows):
            token_start = group * self.batch_rows
            row_tile = chunk * (CHUNK_SIZE // self.batch_rows) + group
            shape = (self.batch_rows, LANES)
            low_write = self.batch_low.next_write()
            load_padded_rows(
                self._batch_plane(low_write, 0, BF16_ELEMENT_BYTES),
                tile_slice(gm_key, shape, (row_tile, col)),
                max(0, min(self.batch_rows, length - token_start)),
            )
            load_padded_rows(
                self._batch_plane(low_write, 1, BF16_ELEMENT_BYTES),
                tile_slice(gm_qg, shape, (row_tile, col)),
                max(0, min(self.batch_rows, length - token_start)),
            )
            load_padded_rows(
                self._batch_plane(low_write, 2, BF16_ELEMENT_BYTES),
                tile_slice(gm_kg, shape, (row_tile, col)),
                max(0, min(self.batch_rows, length - token_start)),
            )
            fp_write = self.batch_float.next_write()
            load_padded_rows(
                self._batch_plane(fp_write, 0, FP32_ELEMENT_BYTES),
                tile_slice(gm_gamma, shape, (row_tile, col)),
                max(0, min(self.batch_rows, length - token_start)),
            )
            mem_copy(
                self._batch_plane(fp_write, 1, FP32_ELEMENT_BYTES),
                tile_slice(gm_dkbeta, shape, (row_tile, col)),
            )
            mem_copy(
                self._batch_plane(fp_write, 2, FP32_ELEMENT_BYTES),
                tile_slice(gm_dqg, shape, (row_tile, col)),
            )
            mem_copy(
                self._batch_plane(fp_write, 3, FP32_ELEMENT_BYTES),
                tile_slice(gm_dkg, shape, (row_tile, col)),
            )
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
            self._compute_batch(
                key,
                qg,
                kg,
                gamma,
                dkbeta,
                dqg,
                dkg,
                beta,
                last_gamma,
                dgamma,
                token_start,
                length,
                out_q,
                out_k,
                out_g,
            )
            mem_copy(
                tile_slice(gm_out_q, shape, (row_tile, col)),
                self._batch_plane(fp_read, 4, FP32_ELEMENT_BYTES),
            )
            mem_copy(
                tile_slice(gm_out_k, shape, (row_tile, col)),
                self._batch_plane(fp_read, 5, FP32_ELEMENT_BYTES),
            )
            mem_copy(
                tile_slice(gm_out_g, shape, (row_tile, col)),
                self._batch_plane(fp_read, 6, FP32_ELEMENT_BYTES),
            )


class GenericRowGate(common.FusedBaseNorm):
    @jit
    def prepare_gate(
        self,
        gm_raw,
        gm_bias,
        gm_exchange,
        chunk,
        row_start,
        valid,
        head,
        has_bias,
        fused,
    ):
        first = get_subblock_id() * (CHUNK_SIZE // 2)
        active = max(0, min(CHUNK_SIZE // 2, valid - first))
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        self.raw = reinterpret(
            self.s.value_gradient.next_write(),
            dtype=gm_raw.dtype,
            layout=make_layout(shape),
        )
        self.bias = self.s.fp32_rows[2]
        if fused:
            raw_src = _token_rows_tile(
                gm_raw, row_start + first, CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM
            )
            if active == CHUNK_SIZE // 2:
                mem_copy(self.raw, raw_src)
            else:
                _load_zero_padded(self.raw, raw_src[:active, None])
        if fused and has_bias:
            mem_copy(self.bias, tile_slice(gm_bias, (1, SUPPORTED_HEAD_DIM), (head, 0)))
        else:
            with vf(mode="simd"):
                mask = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=mask)
                for half in range(2):
                    vstore(self.bias, half * D_HALF, zero, mask)
                vmem_bar("vst_vld")
        if const_expr(self.s.defer_terminal_prefix):
            if get_subblock_id() == 0:
                mem_copy(
                    tile_slice(
                        gm_exchange,
                        (1, SUPPORTED_HEAD_DIM),
                        (chunk * CHUNK_SIZE + 4, 0),
                    ),
                    self.s.fused_terminal,
                )
        if get_subblock_id() == 1:
            self._gate_suffix()
            mem_copy(
                tile_slice(
                    gm_exchange, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE + 3, 0)
                ),
                self.s.fused_terminal,
            )

    @jit
    def finish_gate(
        self,
        gm_raw,
        gm_bias,
        gm_exchange,
        gm_output,
        gm_dA,
        gm_dBias,
        chunk,
        row_start,
        valid,
        head,
        has_bias,
        alog: dtypes.float32,
        lower_bound: dtypes.float32,
        suffix_ready: Constexpr[bool],
        fused,
        softplus,
        store_alog,
    ):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        self.raw = reinterpret(
            self.s.value_gradient.next_read(),
            dtype=gm_raw.dtype,
            layout=make_layout(shape),
        )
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
            mem_copy(
                _token_rows_tile(
                    gm_output, row_start + first, CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM
                )[:active, None],
                self.raw[:active, None],
            )
        if fused and has_bias:
            mem_copy(
                tile_slice(
                    gm_dBias,
                    (1, SUPPORTED_HEAD_DIM),
                    (_gate_parameter_row(gm_dA, head), 0),
                ),
                self.s.gate_task_bias_sum,
                options=copy_options(atomic_add=True),
            )
        if fused and store_alog:
            mem_copy(
                tile_slice(gm_dA, (1, 8), (_gate_parameter_row(gm_dA, head), 0)),
                self.s.gate_task_alog_sum,
                options=copy_options(atomic_add=True),
            )

    @jit
    def _gate_compute(
        self, alog, lower_bound, has_suffix: Constexpr[bool], valid, fused, softplus
    ):
        if fused:
            if softplus:
                self.compute(alog, lower_bound, has_suffix, valid, True, True)
            else:
                self.compute(alog, lower_bound, has_suffix, valid, True, False)
        else:
            self.compute(alog, lower_bound, has_suffix, valid, False, False)

    @jit
    def run(
        self,
        gm_base,
        gm_pair,
        gm_raw,
        gm_bias,
        gm_exchange,
        gm_output,
        gm_dA,
        gm_dBias,
        chunk,
        row_start,
        valid,
        head,
        has_bias,
        alog,
        lower_bound,
        fused,
        softplus,
        store_alog,
    ):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        index = (chunk * 2 + get_subblock_id(), 0)
        mem_copy(self.k, tile_slice(gm_base, shape, index))
        mem_copy(self.g, tile_slice(gm_pair, shape, index))
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in drange(CHUNK_SIZE // 2, unroll=2):
                live = vlts(
                    vdups(
                        get_subblock_id() * (CHUNK_SIZE // 2) + row,
                        dtypes.int32,
                        mask=full,
                    ),
                    valid,
                    mask=full,
                )
                for half in drange(2, unroll_full=True):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    step = vadd(vload(self.k, offset), vload(self.g, offset), mask=full)
                    vstore(self.g, offset, vselect(step, zero, cond_mask=live), full)
            vmem_bar("vst_vld")
        self.prepare_gate(
            gm_raw, gm_bias, gm_exchange, chunk, row_start, valid, head, has_bias, fused
        )
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        self.finish_gate(
            gm_raw,
            gm_bias,
            gm_exchange,
            gm_output,
            gm_dA,
            gm_dBias,
            chunk,
            row_start,
            valid,
            head,
            has_bias,
            alog,
            lower_bound,
            False,
            fused,
            softplus,
            store_alog,
        )

    @jit
    def compute(
        self,
        alog,
        lower_bound,
        has_suffix: Constexpr[bool],
        valid,
        fused: Constexpr[bool],
        softplus: Constexpr[bool],
    ):
        raw = self.raw
        bias = self.bias
        out = self.raw
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            scalar_mask, _ = update_mask(1, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            alog_sum = zero
            alpha = vexp(vdups(alog, dtypes.float32, mask=mask), mask=mask)
            for half in range(2):
                running = zero
                if const_expr(has_suffix):
                    running = vload(self.s.fused_terminal, half * D_HALF)
                bias_sum = zero
                for reverse_row in range(CHUNK_SIZE // 2):
                    row = CHUNK_SIZE // 2 - 1 - reverse_row
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    running = vadd(running, vload(self.g, offset), mask=mask)
                    step = running
                    grad = step
                    if const_expr(fused):
                        if const_expr(raw.dtype == dtypes.float32):
                            raw32 = vload(raw, offset)
                        else:
                            raw32 = vcast(
                                vload_unpack(
                                    raw, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=mask,
                            )
                        pre = vadd(raw32, vload(bias, half * D_HALF), mask=mask)
                        x = vmul(alpha, pre, mask=mask)
                        if const_expr(softplus):
                            x = pre
                        negative = vmins(x, 0.0, mask=mask)
                        positive = vmaxs(x, 0.0, mask=mask)
                        tiny_exp = vexp(vsub(negative, positive, mask=mask), mask=mask)
                        sigmoid = vdiv(
                            vselect(
                                tiny_exp,
                                vdups(1.0, dtypes.float32, mask=mask),
                                cond_mask=vlts(x, 0.0, mask=mask),
                            ),
                            vadds(tiny_exp, 1.0, mask=mask),
                            mask=mask,
                        )
                        denominator = vadds(tiny_exp, 1.0, mask=mask)
                        derivative = vdiv(
                            tiny_exp,
                            vmul(denominator, denominator, mask=mask),
                            mask=mask,
                        )
                        dz = vmuls(
                            vmul(step, derivative, mask=mask), lower_bound, mask=mask
                        )
                        grad = vmul(alpha, dz, mask=mask)
                        dA_channel = vmul(dz, x, mask=mask)
                        if const_expr(softplus):
                            grad = vmuls(
                                vmul(step, vmul(alpha, sigmoid, mask=mask), mask=mask),
                                -1.0,
                                mask=mask,
                            )
                            tail_sum = vadds(tiny_exp, 1.0, mask=mask)
                            tail_error = vsub(
                                tiny_exp, vadds(tail_sum, -1.0, mask=mask), mask=mask
                            )
                            softplus_tail = vadd(
                                vlog(tail_sum, mask=mask),
                                vdiv(tail_error, tail_sum, mask=mask),
                                mask=mask,
                            )
                            softplus_value = vadd(positive, softplus_tail, mask=mask)
                            dA_channel = vmuls(
                                vmul(
                                    step,
                                    vmul(alpha, softplus_value, mask=mask),
                                    mask=mask,
                                ),
                                -1.0,
                                mask=mask,
                            )
                        live = vlts(
                            vdups(
                                get_subblock_id() * (CHUNK_SIZE // 2) + row,
                                dtypes.int32,
                                mask=mask,
                            ),
                            valid,
                            mask=mask,
                        )
                        grad = vselect(grad, zero, cond_mask=live)
                        dA_channel = vselect(dA_channel, zero, cond_mask=live)
                        bias_sum = vadd(bias_sum, grad, mask=mask)
                        scalar = vreduce_sum(dA_channel, mask=mask)
                        alog_sum = vadd(alog_sum, scalar, mask=scalar_mask)
                    if const_expr(out.dtype == dtypes.float32):
                        vstore(out, offset, grad, mask)
                    else:
                        vstore_pack(
                            out,
                            offset,
                            vcast(grad, dtypes.bfloat16, mask=mask),
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                vstore(self.s.gate_task_bias_sum, half * D_HALF, bias_sum, mask)
            vstore_first(self.s.gate_task_alog_sum, 0, alog_sum)
            vmem_bar("vst_vld")

    @jit
    def run_resident(
        self,
        gm_raw,
        gm_bias,
        gm_exchange,
        gm_output,
        gm_dA,
        gm_dBias,
        chunk,
        row_start,
        valid,
        head,
        has_bias,
        alog,
        lower_bound,
        fused,
        softplus,
        store_alog,
    ):
        self.prepare_gate(
            gm_raw, gm_bias, gm_exchange, chunk, row_start, valid, head, has_bias, fused
        )
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        self.finish_gate(
            gm_raw,
            gm_bias,
            gm_exchange,
            gm_output,
            gm_dA,
            gm_dBias,
            chunk,
            row_start,
            valid,
            head,
            has_bias,
            alog,
            lower_bound,
            False,
            fused,
            softplus,
            store_alog,
        )


class StageOneVector(common.StageOneVector):
    @jit
    def prefetch_fused_base(
        self,
        gm_qg,
        gm_kg,
        gm_gamma,
        gm_dkbeta,
        gm_dkg,
        gm_dgamma,
        chunk,
        valid_rows=CHUNK_SIZE,
        base_ready=0,
        retained_dkb=None,
    ):
        self._reset_fused_terminal()
        if get_subblock_id() == 1 and (not self.defer_terminal_prefix):
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            load_padded_rows(
                reinterpret(self.value_output.next_write(), layout=make_layout(shape)),
                tile_slice(gm_kg, shape, (chunk * 2, 0)),
                min(valid_rows, CHUNK_SIZE // 2),
            )
            load_padded_rows(
                reinterpret(
                    self.value_gradient.next_write(), layout=make_layout(shape)
                ),
                tile_slice(gm_dkg, shape, (chunk * 2, 0)),
                min(valid_rows, CHUNK_SIZE // 2),
            )
            self._fused_terminal_prefix(
                reinterpret(self.value_output.next_read(), layout=make_layout(shape)),
                reinterpret(self.value_gradient.next_read(), layout=make_layout(shape)),
            )
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        tile = chunk * 2 + get_subblock_id()
        mem_copy(
            self.fp32_rows[0],
            tile_slice(
                gm_gamma,
                (1, SUPPORTED_HEAD_DIM),
                (chunk * CHUNK_SIZE + valid_rows - 1, 0),
            ),
        )
        mem_copy(
            self.fp32_rows[1],
            tile_slice(gm_dgamma, (1, SUPPORTED_HEAD_DIM), (chunk, 0)),
        )
        fp = self.value_gradient.next_write()
        low = self.value_output.next_write()
        if const_expr(retained_dkb is None):
            mem_copy(
                tile_slice(fp, shape, (0, 0)), tile_slice(gm_dkbeta, shape, (tile, 0))
            )
        else:
            mem_copy(tile_slice(fp, shape, (0, 0)), retained_dkb)
        if base_ready == 0:
            if const_expr(self.resident_dkg is None):
                _load_valid_half(
                    tile_slice(fp, shape, (1, 0)),
                    tile_slice(gm_dkg, shape, (tile, 0)),
                    valid_rows,
                )
        _load_valid_half(
            tile_slice(low, shape, (0, 0)),
            tile_slice(gm_qg, shape, (tile, 0)),
            valid_rows,
        )
        _load_valid_half(
            tile_slice(low, shape, (1, 0)),
            tile_slice(gm_kg, shape, (tile, 0)),
            valid_rows,
        )

    @jit
    def add_head_row(
        self, gm_d_query_base, gm_d_query_pair, gm_d_key_base, gm_d_key_pair, flat_row
    ):
        mem_copy(
            self.fp32_rows[1],
            tile_slice(gm_d_query_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        mem_copy(
            self.fp32_rows[3],
            tile_slice(gm_d_key_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        self._add_head_row(
            self.fp32_rows[0], self.fp32_rows[1], self.fp32_rows[2], self.fp32_rows[3]
        )

    @jit
    def _add_head_row(self, query_base, query_pair, key_base, key_pair):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            for half in range(2):
                offset = half * D_HALF
                q = vadd(
                    vload(self.head_query_sum, offset),
                    vload(query_pair, offset),
                    mask=mask,
                )
                k = vadd(
                    vload(self.head_key_sum, offset), vload(key_pair, offset), mask=mask
                )
                vstore(self.head_query_sum, offset, q, mask)
                vstore(self.head_key_sum, offset, k, mask)


class StageOneProcess:
    """Run the dependent WY inverse and local-gradient stages per chunk."""

    def __init__(
        self,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        adjacent_decay=False,
        cube_causal=False,
        panel_causal=False,
    ):
        fuse_base = True
        self.vector = StageOneVector(
            batch_rows=True,
            fuse_base=fuse_base,
            resident_dr=resident_dr,
            resident_dw=resident_dw,
            direct_results=cube_causal,
        )
        self.vector.defer_terminal_prefix = (
            fuse_base and adjacent_decay and (not cube_causal)
        )
        self.cube_causal = cube_causal
        resident_wy = fuse_base and (not cube_causal) and self.vector.prefetch_tokens
        wy_results = None
        if resident_wy:
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            panel = _stage_one_scratch(
                "panel_results", dtypes.float32, (3 * CHUNK_SIZE, D_HALF)
            )
            wy_results = tuple(
                (
                    tile_slice(
                        reinterpret(
                            panel,
                            layout=make_layout(
                                (3 * CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                            ),
                        ),
                        shape,
                        (i, 0),
                    )
                    for i in range(2)
                )
            )
        self.matmul = StageOneMatmul(
            self.vector.causal_results,
            self.vector.causal_l1,
            self.vector.stacked_matrix,
            self.vector.stacked_matrix_residual,
            wy_results,
            weighted_resident=fuse_base
            and (adjacent_decay or panel_causal)
            and (not cube_causal),
            token_prefetch=self.vector.prefetch_tokens,
        )
        self.associate = self.matmul.token_cache is not None and (
            not self.matmul.direct_results
        )
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.inverse_mask = StageOneInverseMaskVector(self.vector)
            self.causal_operands = StageOneCausalOperandVector(False, self.vector)
            self.causal_result = StageOneCausalResultVector(False, self.vector)
        reuse_causal = adjacent_decay and fuse_base and (not cube_causal)
        self.wy_result = StageOneWyResultVector(
            self.vector, reuse_causal, True, resident_wy
        )
        if resident_wy:
            self.wy_result.wy_fp32 = wy_results
        self.base_gradient = BaseGradientVector(self.vector)
        self.value_beta = ValueBetaEpilogueVector(self.vector)
        self.beta_combine = BetaCombineVector(self.vector)
        self.direct_delta = DirectCausalDeltaVector(
            self.vector,
            adjacent_decay and (not cube_causal),
            panel_causal,
            fuse_base,
            reuse_causal,
        )
        if self.matmul.weighted_resident:
            self.matmul.weighted_l1 = (
                self.direct_delta.panel.features[0],
                self.direct_delta.panel.features[1],
            )
        self.matmul.weighted_l1 = (
            self.direct_delta.panel.features[0],
            self.direct_delta.panel.features[1],
        )
        self.wy_operands = StageOneWyOperandVector(self.vector, self.matmul.weighted_l1)
        self.vector.head_batch_rows = 16
        self.base_gradient.batch_rows = 16
        wy_results = (
            self.direct_delta.panel.query_result,
            self.direct_delta.panel.key_result,
        )
        self.matmul.wy_results = wy_results
        self.wy_result.wy_fp32 = wy_results
        self.wy_result.resident_gradients = True
        self.wy_result.cache_causal = True
        self.direct_delta.prepared_inputs = True
        self.vector.fused_terminal = _stage_one_scratch(
            "terminal", dtypes.float32, (1, SUPPORTED_HEAD_DIM)
        )

    @jit
    def process_chunk(
        self,
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_qg,
        gm_kg,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale: dtypes.float32,
        fused_beta: dtypes.int64,
        inverse_factor: dtypes.float32,
        chunk,
        valid_rows,
        diagonal_ready=0,
    ):
        row_ready = dtypes.int32(0)
        inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
        inner_rows = dtypes.int64(CHUNK_SIZE)
        if const_expr(self.associate):
            if self.direct_delta.uniform_eligible:
                inner_rows = valid_rows
        self.matmul.compute_weighted_beta_gradient(
            inverse,
            tile_slice(gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            tile_slice(gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            inner_rows=inner_rows,
        )
        if const_expr(self.associate):
            self.matmul.compute_associated_key_gradient(
                tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0))
            )
        else:
            self.matmul.compute_weighted_beta_gradient(
                inverse,
                tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                True,
            )
        self.wy_operands.process_chunk(
            gm_values,
            gm_keys,
            gm_gamma,
            gm_beta,
            gm_weighted_v,
            gm_weighted_k,
            chunk,
            valid_rows,
            self.associate,
        )
        if const_expr(self.matmul.weighted_l1 is None):
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        else:
            cube_sync_all()
            cube_sync_block_arrive(PIPE.MTE3, 8, mode=2)
            vec_sync_block_wait(PIPE.S, 8, mode=2)
        if const_expr(self.associate):
            self.matmul.compute_corrected_inverse_chain(
                tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
            )
        else:
            self.matmul.compute_inverse_chain(
                inverse,
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
                ),
                tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)),
            )
        if const_expr(self.associate):
            diagonal_ready = diagonal_ready * 2
        self.wy_result.process_chunk(
            gm_d_beta_v,
            gm_d_beta_k,
            gm_values,
            gm_keys,
            gm_gamma,
            gm_d_beta_wy,
            chunk,
            diagonal_ready,
            gm_query,
            gm_d_beta_matrix,
            gm_d_value,
            valid_rows,
        )
        if const_expr(not self.vector.fuse_base):
            self.base_gradient.process_chunk(
                gm_keys,
                gm_qg,
                gm_kg,
                gm_gamma,
                gm_beta,
                gm_d_beta_k,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_gate_base,
                chunk,
                valid_rows,
            )
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        if const_expr(self.cube_causal):
            self.inverse_mask.process_chunk(
                gm_d_lower_unmasked, None, chunk, valid_rows
            )
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk)
            _sync_cube_vector_handoff(3, reset_sync_id=True)
            self.causal_operands.process_chunk_pair(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                scale,
                chunk,
                valid_rows,
                0,
                CHUNK_SIZE,
                0,
            )
            _sync_cube_vector_handoff(1, reset_sync_id=True)
            self.matmul.compute_causal(
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            _sync_cube_vector_handoff(2, reset_sync_id=True)
            if const_expr(not self.wy_result.cache_causal):
                self.value_beta.process_chunk(
                    gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
                )
            if const_expr(self.vector.fuse_base):
                self.vector.prefetch_fused_base(
                    gm_qg,
                    gm_kg,
                    gm_gamma,
                    gm_d_beta_k,
                    gm_d_kg,
                    gm_d_gate_last,
                    chunk,
                    valid_rows,
                )
            self.causal_result.process_chunk(
                gm_query,
                gm_keys,
                gm_gamma,
                None,
                None,
                None,
                None,
                None,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                chunk,
                valid_rows,
                0,
                CHUNK_SIZE,
                0,
                True,
            )
            _sync_cube_vector_handoff(3, reset_sync_id=True)
        else:
            row_ready = self.direct_delta.process_chunk(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_beta_matrix,
                scale,
                chunk,
                valid_rows,
                gm_d_beta_k,
                gm_d_kg,
                gm_gamma,
            )
            if const_expr(not self.wy_result.cache_causal):
                self.value_beta.process_chunk(
                    gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
                )
            if const_expr(self.vector.fuse_base):
                if row_ready != 3:
                    self.vector.prefetch_fused_base(
                        gm_qg,
                        gm_kg,
                        gm_gamma,
                        gm_d_beta_k,
                        gm_d_kg,
                        gm_d_gate_last,
                        chunk,
                        valid_rows,
                        row_ready,
                    )
            if const_expr(self.vector.fuse_base):
                vec_sync_all()
                onchip_rewind(reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(3, reset_sync_id=True)
        owned = dtypes.int32(0)
        if const_expr(self.vector.fuse_base):
            owned = row_ready
        if owned:
            self.beta_combine.process_owned_rows(
                gm_d_beta_wy, gm_d_beta, chunk, valid_rows, fused_beta, inverse_factor
            )
        elif get_subblock_id() == 0:
            self.beta_combine.process_chunk_single_pair(
                gm_beta,
                gm_d_beta_wy,
                gm_d_beta_pair,
                gm_d_beta,
                chunk,
                valid_rows,
                fused_beta,
                inverse_factor,
            )
        if const_expr(not self.vector.fuse_base):
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        return row_ready


@jit
def _finish_masked_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_qg,
    gm_saved_kg,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_qg,
    gm_kg,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    heads_per_key_head: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    softplus: dtypes.int64,
    lower_bound: dtypes.float32,
    beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    recompute_single_chunk_alog: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    panel_causal: Constexpr[bool] = False,
    resident_dr=None,
    resident_dw=None,
    resident_dqg=None,
):
    global_flags = gm_d_beta_matrix.view(dtype=dtypes.uint32)
    global_gm_d_query_base = gm_d_query_base
    global_gm_d_key_base = gm_d_key_base
    global_gm_d_query_pair = gm_d_query_pair
    global_gm_d_key_pair = gm_d_key_pair
    process = StageOneProcess(
        fuse_base=panel_causal,
        panel_causal=panel_causal,
        resident_dr=resident_dr,
        resident_dw=resident_dw,
    )
    process.direct_delta.flag_base = global_flags
    vector = process.vector
    block_idx = get_block_idx()
    task = selected_task
    gradient_slot = _gradient_slot(
        gm_task_metadata, gm_sequence_lengths, task, selected_chunk, staged
    )
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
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
    if fused_gate:
        if chunk < chunks:
            vector.begin_gate_task()
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            scratch_slot = (
                block_idx * heads_per_key_head + value_head % heads_per_key_head
            )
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
            gm_inverse = tile_slice(
                gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0)
            )
            gm_values = tile_slice(
                gm_values, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_keys = tile_slice(
                gm_keys, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_gamma = tile_slice(
                gm_gamma, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_v_new_low = tile_slice(
                gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_w_low = tile_slice(
                gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_weighted_v = tile_slice(
                gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_weighted_k = tile_slice(
                gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_beta_v = tile_slice(
                gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_beta_k = tile_slice(
                gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_beta_wy = tile_slice(gm_d_beta_wy, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_lower_unmasked = tile_slice(
                gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0)
            )
            gm_qg = tile_slice(
                gm_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_kg = tile_slice(
                gm_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_qg = tile_slice(
                gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_kg = tile_slice(
                gm_d_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_gate_last = tile_slice(
                gm_d_gate_last, (1, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_query_base = tile_slice(
                gm_d_query_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_key_base = tile_slice(
                gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_gate_base = tile_slice(
                gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_query = tile_slice(
                gm_query, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_Aqk = tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (scratch_slot, 0))
            gm_d_beta_matrix = tile_slice(
                gm_d_beta_matrix, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_query_pair = tile_slice(
                gm_d_query_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_key_pair = tile_slice(
                gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_gate_pair = tile_slice(
                gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_beta_pair = tile_slice(gm_d_beta_pair, (CHUNK_SIZE,), (scratch_slot,))
            gm_d_value = tile_slice(
                gm_d_value, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_slot, 0)
            )
            gm_d_beta = tile_slice(gm_d_beta, (CHUNK_SIZE,), (scratch_slot,))
            scratch_chunk = 0
            process.direct_delta.flag_offset = scratch_slot * CHUNK_SIZE
            gm_query = _full_token_tile(query_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_keys = _full_token_tile(key_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_values = _full_token_tile(
                value_source, raw_row_start, SUPPORTED_HEAD_DIM
            )
            gm_gamma = _full_token_tile(gamma_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_qg = _full_token_tile(qg_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_kg = _full_token_tile(kg_source, raw_row_start, SUPPORTED_HEAD_DIM)
            gm_d_qg = _full_token_tile(
                d_qg_source, compact_row_start, SUPPORTED_HEAD_DIM
            )
            gm_d_kg = _full_token_tile(
                d_kg_source, compact_row_start, SUPPORTED_HEAD_DIM
            )
            gm_d_Aqk = _full_token_tile(d_Aqk_source, 0, CHUNK_SIZE)
            if get_subblock_id() == 0:
                vector.load_fp32_row(
                    d_gate_last_source,
                    gradient_slot,
                    gm_d_gate_last,
                    scratch_chunk,
                    True,
                    SUPPORTED_HEAD_DIM,
                    6,
                )
            diagonal_ready = 0
            half_start = get_subblock_id() * (CHUNK_SIZE // 2)
            destination_row = scratch_chunk * CHUNK_SIZE + half_start
            vector.load_full_chunk_rows(
                inverse_source,
                inverse_row_start + half_start,
                gm_inverse,
                destination_row,
                CHUNK_SIZE,
                valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                column_limit=valid_rows,
            )
            vector.load_full_chunk_rows(
                d_v_new_source,
                compact_row_start + half_start,
                gm_d_v_new_low,
                destination_row,
                SUPPORTED_HEAD_DIM,
                True,
                0,
                valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                resident=resident_dr,
            )
            vector.load_full_chunk_rows(
                d_w_source,
                compact_row_start + half_start,
                gm_d_w_low,
                destination_row,
                SUPPORTED_HEAD_DIM,
                True,
                1,
                valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                resident=resident_dw,
            )
            if const_expr(vector.correct_wy_diagonal):
                if valid_rows == CHUNK_SIZE:
                    diagonal_ready = 1
            if get_subblock_id() == 0:
                if valid_rows == CHUNK_SIZE:
                    if beta_source.physical_layout.stride[-2] == 1:
                        vector.load_contiguous_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                    else:
                        vector.load_strided_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                else:
                    vector.load_beta_window(
                        beta_source, raw_row_start, gm_beta, scratch_chunk, valid_rows
                    )
            _sync_cube_vector_handoff(0, reset_sync_id=True)
            row_ready = process.process_chunk(
                gm_inverse,
                gm_values,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_v_new_low,
                gm_d_w_low,
                gm_weighted_v,
                gm_weighted_k,
                gm_d_beta_v,
                gm_d_beta_k,
                gm_d_beta_wy,
                gm_d_lower_unmasked,
                gm_qg,
                gm_kg,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_gate_base,
                gm_query,
                gm_d_Aqk,
                gm_d_beta_matrix,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_value,
                gm_d_beta,
                scale,
                fused_beta,
                inverse_factor,
                scratch_chunk,
                valid_rows,
                diagonal_ready,
            )
            shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            index = (scratch_chunk * 2 + get_subblock_id(), 0)
            if row_ready == 0:
                mem_copy(
                    vector.batch_fp32[0], tile_slice(gm_d_query_pair, shape, index)
                )
                mem_copy(vector.batch_fp32[1], tile_slice(gm_d_key_pair, shape, index))
                mem_copy(vector.batch_fp32[2], tile_slice(gm_d_gate_pair, shape, index))
            if row_ready == 0:
                _load_valid_half(
                    vector.batch_bf16[0], tile_slice(gm_query, shape, index), valid_rows
                )
            if row_ready == 0:
                _load_valid_half(
                    vector.batch_bf16[1], tile_slice(gm_keys, shape, index), valid_rows
                )
            norm = FusedBaseNorm(vector)
            if row_ready == 0:
                _load_valid_half(
                    norm.gamma, tile_slice(gm_gamma, shape, index), valid_rows
                )
            norm.dqg = resident_dqg
            norm._base_without_norm(get_subblock_id() * (CHUNK_SIZE // 2), valid_rows)
            if heads_per_key_head == 1:
                vector.finish_single_head_chunk(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    gm_effective_query,
                    gm_effective_key,
                    gm_q_rstd,
                    gm_k_rstd,
                    gm_public_d_query,
                    gm_public_d_key,
                    scratch_chunk,
                    raw_batch,
                    qk_head,
                    raw_row_start,
                    raw_batch,
                    raw_row_start,
                    use_l2norm,
                    resident_pair=True,
                    valid_rows=valid_rows,
                    partial_batches=True,
                )
            else:
                mem_copy(
                    tile_slice(gm_d_query_pair, shape, index), vector.batch_fp32[0]
                )
                mem_copy(tile_slice(gm_d_key_pair, shape, index), vector.batch_fp32[1])
            alog = 0.0
            if fused_gate:
                alog = gm_A_log[value_head]
            store_alog = 1
            if recompute_single_chunk_alog and chunks == 1:
                store_alog = 0
            GenericRowGate(vector).run_resident(
                raw_gate_source,
                gm_dt_bias,
                gm_d_beta_matrix,
                gate_destination,
                gm_public_dA,
                gm_public_dBias,
                scratch_chunk,
                raw_row_start,
                valid_rows,
                value_head,
                has_bias,
                alog,
                lower_bound,
                fused_gate,
                softplus,
                store_alog,
            )
            half_start = get_subblock_id() * (CHUNK_SIZE // 2)
            vector.store_value_window(
                gm_d_value,
                scratch_chunk * CHUNK_SIZE + half_start,
                value_destination,
                raw_row_start + half_start,
                max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
            )
            if get_subblock_id() == 0:
                beta_output_rows = valid_rows
                if recompute_single_chunk_alog:
                    if chunks == 1:
                        beta_output_rows = 0
                if (
                    beta_output_rows == CHUNK_SIZE
                    and beta_destination.physical_layout.stride[-2] == 1
                ):
                    vector.store_contiguous_beta_chunk(
                        gm_d_beta, scratch_chunk, beta_destination, raw_row_start
                    )
                    beta_output_rows = 0
                if beta_output_rows > 0:
                    vector.store_beta_window(
                        gm_d_beta,
                        scratch_chunk,
                        beta_destination,
                        raw_row_start,
                        beta_output_rows,
                    )
            _sync_cube_vector_handoff(2, reset_sync_id=True)
    _sync_cube_vector_handoff(1, reset_sync_id=True)
    gm_d_query_base = global_gm_d_query_base
    gm_d_key_base = global_gm_d_key_base
    gm_d_query_pair = global_gm_d_query_pair
    gm_d_key_pair = global_gm_d_key_pair
    if (
        gm_effective_query.shape[2] > 0
        and heads_per_key_head > 1
        and (value_head % heads_per_key_head == heads_per_key_head - 1)
    ):
        chunk_start = selected_chunk * CHUNK_SIZE
        valid = min(CHUNK_SIZE, max(seq_len - chunk_start, 0))
        for row in range(get_subblock_id(), valid, get_subblock_dim()):
            vector.begin_head_row()
            for local_head in range(heads_per_key_head):
                scratch_row = (
                    block_idx * heads_per_key_head + local_head
                ) * CHUNK_SIZE + row
                vector.add_head_row(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    scratch_row,
                )
            vector.finish_head_row(
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                raw_batch,
                qk_head,
                raw_token_start + chunk_start + row,
                raw_batch,
                raw_token_start + chunk_start + row,
                use_l2norm,
            )
    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            heads_per_key_head,
            seq_len,
        )
    _sync_cube_vector_handoff(2, reset_sync_id=True)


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
                mem_copy(dBias[row : row + valid, None], zeros[:valid, None])
                mem_copy(dA[row : row + valid, :8], zeros[:valid, :8])
        else:
            zeros = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM))
            )
            with vf(mode="simd"):
                mask, _ = update_mask(D_HALF, elem_bits=32)
                zero = vdups(0.0, dtypes.float32, mask=mask)
                vstore(zeros, 0, zero, mask)
                vstore(zeros, D_HALF, zero, mask)
            first = get_block_idx() * get_subblock_dim() + get_subblock_id()
            step = get_block_num() * get_subblock_dim()
            for value_head in range(first, dA.shape[0], step):
                mem_copy(
                    tile_slice(dBias, (1, SUPPORTED_HEAD_DIM), (value_head, 0)), zeros
                )
                mem_copy(
                    tile_slice(dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (value_head, 0)),
                    tile_slice(zeros, (1, GATE_SCALAR_TRANSFER_WIDTH), (0, 0)),
                )
    _sync_cube_vector_handoff(0)


class StageTwoMatmul(common.StageTwoMatmul):
    def compute_saved_state_cached(
        self,
        gm_token,
        gm_state_high,
        gm_result,
        transpose_state: bool,
        reuse_token,
        reuse_state,
    ):
        if not reuse_token:
            mem_copy(self.token_left_l1.next_write(), gm_token)
        if not reuse_state:
            mem_copy(self.state_l1.next_write(), gm_state_high)
        mem_copy(self.token_l0a.next_write(), self.token_left_l1.next_read())
        mem_copy(
            self.state_l0b.next_write(),
            permute(self.state_l1.next_read(), (1, 0))
            if transpose_state
            else self.state_l1.next_read(),
        )
        matmul(
            self.token_result_l0c.next_write(),
            self.token_l0a.next_read(),
            self.state_l0b.next_read(),
            init=True,
        )
        mem_copy(gm_result, self.token_result_l0c.next_read().partition(dim=0))

    def compute_value_state_cached(
        self, gm_token, gm_state_high, gm_state_residual, gm_result
    ):
        """Accumulate BF16 high and residual state products in FP32 L0C."""
        result = self.token_result_l0c.next_write()
        mem_copy(self.state_l1.next_write(), gm_state_high)
        mem_copy(self.token_l0a.next_write(), self.token_right_l1.next_read())
        mem_copy(
            self.state_l0b.next_write(), permute(self.state_l1.next_read(), (1, 0))
        )
        token_left = self.token_l0a.next_read()
        matmul(result, token_left, self.state_l0b.next_read(), init=True)
        mem_copy(self.state_l1.next_write(), gm_state_residual)
        mem_copy(
            self.state_l0b.next_write(), permute(self.state_l1.next_read(), (1, 0))
        )
        matmul(result, token_left, self.state_l0b.next_read(), init=False)
        mem_copy(gm_result, self.token_result_l0c.next_read())


class StageTwoReversePostVector:
    def __init__(self, resident_dw, resident_dqg):
        self.dqg = resident_dqg
        self.dw = resident_dw
        self.result = _FixedScratchSlot(self.dqg)

    @jit
    def finish_token_gradient(
        self, gm_destination, scale: dtypes.float32, dw_result: Constexpr[bool] = False
    ):
        result = self.dw if dw_result else self.dqg
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for i in drange(CHUNK_SIZE * KEY_DIM // (2 * D_HALF), unroll=4):
                offset = i * D_HALF
                vstore(
                    result, offset, vmuls(vload(result, offset), scale, mask=full), full
                )
            vmem_bar("vst_vld")


class ResidentBackwardCastVector(common.BackwardCastVector):
    def __init__(self, width: int, rows: int, resident_source):
        self.width = width
        self.rows = rows
        self.source = _FixedScratchSlot(resident_source)
        low_storage = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((2 * rows, width)), depth=1
        ).next_write()
        self.destination = _FixedScratchSlot(low_storage[:rows, None])
        self.residual_destination = _FixedScratchSlot(
            low_storage[rows : 2 * rows, None]
        )


@jit
def _finish_track_chunk(
    gm_v_new,
    gm_chunk_states,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_qg,
    gm_d_kg,
    gm_d_w,
    gm_d_gate_last,
    gm_state_gradients,
    gm_masked_v_new,
    gm_masked_output_gradient,
    gm_d_v_new_scratch,
    gm_d_v_new_low,
    gm_d_kg_scratch,
    gm_d_qg_scratch,
    gm_d_w_scratch,
    gm_state_high,
    gm_state_residual,
    gm_saved_state_high,
    gm_d_Aqk,
    scale: dtypes.float32,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    resident_dr=None,
    resident_dw=None,
    resident_dqg=None,
):
    matrix_vector = StageTwoOutputVector(double_buffer=False)
    "Finish the current chunk using the two live per-core state slots."
    matmul = StageTwoMatmul()
    vector = StageTwoVector()
    pre_vector = StageTwoReversePreVector(rows=32)
    post_vector = StageTwoReversePostVector(resident_dw, resident_dqg)
    state_cast = BackwardCastVector(KEY_DIM, rows=64)
    saved_state_cast = BackwardCastVector(KEY_DIM, rows=64)
    d_v_new_cast = ResidentBackwardCastVector(
        VALUE_DIM, rows=32, resident_source=resident_dr
    )
    block_idx = get_block_idx()
    task = selected_task
    gradient_slot = _gradient_slot(
        gm_task_metadata, gm_sequence_lengths, task, selected_chunk, staged
    )
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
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
        if (
            v_new_source.shape[-2] >= CHUNK_SIZE
            and v_new_source.physical_layout.stride[-1] == 1
            and (output_source.shape[-2] >= CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (d_v_new_source.shape[-2] >= CHUNK_SIZE)
            and (d_v_new_source.physical_layout.stride[-1] == 1)
            and (d_qg_destination.shape[-2] >= CHUNK_SIZE)
            and (d_qg_destination.physical_layout.stride[-1] == 1)
            and (d_kg_destination.shape[-2] >= CHUNK_SIZE)
            and (d_kg_destination.physical_layout.stride[-1] == 1)
            and (d_w_destination.shape[-2] >= CHUNK_SIZE)
            and (d_w_destination.physical_layout.stride[-1] == 1)
        ):
            if valid_rows == CHUNK_SIZE:
                direct_gm = 1
        if direct_gm == 1:
            value_tile = _full_token_tile(v_new_source, source_row_start, VALUE_DIM)
            output_tile = _full_token_tile(
                output_source, source_token_start + chunk * CHUNK_SIZE, VALUE_DIM
            )
            d_value_tile = _full_token_tile(
                d_v_new_source, compact_row_start, VALUE_DIM
            )
            d_qg_tile = _full_token_tile(d_qg_destination, compact_row_start, KEY_DIM)
            d_kg_tile = _full_token_tile(d_kg_destination, compact_row_start, KEY_DIM)
            d_w_tile = _full_token_tile(d_w_destination, compact_row_start, KEY_DIM)
            current_state = tile_slice(
                gm_state_gradients, (VALUE_DIM, KEY_DIM), (2 * gradient_slot + 1, 0)
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            state_cast.run_split(
                current_state,
                tile_slice(
                    gm_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_residual,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
            )
            saved_state_cast.run(
                saved_state,
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
            )
            d_v_new_cast.run(
                d_value_tile,
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
            )
            d_gate_last = tile_slice(
                d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)
            )
            _sync_cube_vector_handoff(0)
            pre_vector.reduce_gate_last(
                current_state, saved_state, d_gate_last, get_subblock_id()
            )
            matmul.compute_d_Aqk(
                output_tile, value_tile, matrix_vector.matrix_in.next_write()
            )
            matrix_vector.mask_matrix(
                tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (gradient_slot, 0)),
                valid_rows,
                get_subblock_id(),
            )
            matmul.compute_saved_state_cached(
                output_tile,
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                post_vector.result.next_write(),
                True,
                True,
                False,
            )
            post_vector.finish_token_gradient(d_qg_tile, scale)
            matmul.compute_saved_state_cached(
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                resident_dw,
                True,
                False,
                True,
            )
            post_vector.finish_token_gradient(d_w_tile, -1.0, dw_result=True)
            matmul.compute_value_state_cached(
                value_tile,
                tile_slice(
                    gm_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_residual,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                d_kg_tile,
            )
            _sync_cube_vector_handoff(3)
        else:
            row = get_subblock_id() * (CHUNK_SIZE // 2)
            valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
            vector.copy_window(
                v_new_source,
                source_row_start + row,
                tile_slice(
                    gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                row,
                valid,
                KEY_DIM,
                False,
            )
            vector.copy_window(
                output_source,
                source_token_start + chunk * CHUNK_SIZE + row,
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                KEY_DIM,
                False,
            )
            vector.copy_window(
                d_v_new_source,
                compact_row_start + row,
                tile_slice(
                    gm_d_v_new_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                row,
                valid,
                KEY_DIM,
                True,
            )
            current_state = tile_slice(
                gm_state_gradients, (VALUE_DIM, KEY_DIM), (2 * gradient_slot + 1, 0)
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            state_cast.run_split(
                current_state,
                tile_slice(
                    gm_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_residual,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
            )
            saved_state_cast.run(
                saved_state,
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
            )
            d_v_new_cast.run(
                tile_slice(
                    gm_d_v_new_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                True,
            )
            d_gate_last = tile_slice(
                d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)
            )
            _sync_cube_vector_handoff(0)
            pre_vector.reduce_gate_last(
                current_state, saved_state, d_gate_last, get_subblock_id()
            )
            matmul.compute_d_Aqk(
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                matrix_vector.matrix_in.next_write(),
            )
            matrix_vector.mask_matrix(
                tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (gradient_slot, 0)),
                valid_rows,
                get_subblock_id(),
            )
            matmul.compute_saved_state_cached(
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                post_vector.result.next_write(),
                True,
                True,
                False,
            )
            post_vector.finish_token_gradient(
                tile_slice(gm_d_qg_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)),
                scale,
            )
            matmul.compute_saved_state_cached(
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                tile_slice(
                    gm_saved_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                resident_dw,
                True,
                False,
                True,
            )
            post_vector.finish_token_gradient(
                tile_slice(gm_d_w_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)),
                -1.0,
                dw_result=True,
            )
            matmul.compute_value_state_cached(
                tile_slice(
                    gm_masked_v_new, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                tile_slice(
                    gm_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_residual,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_d_kg_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
            )
            _sync_cube_vector_handoff(2)
            row = get_subblock_id() * (CHUNK_SIZE // 2)
            valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
            compact_row = compact_row_start + row
            vector.copy_window(
                tile_slice(
                    gm_d_kg_scratch, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                row,
                d_kg_destination,
                compact_row,
                valid,
                KEY_DIM,
                True,
            )
            _sync_cube_vector_handoff(3)
