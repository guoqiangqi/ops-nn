# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast-scale staged Pipeline1; legacy provider implementations remain separate."""
import dataclasses
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import cannbotdsl
from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, aot, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops import reg as reg_ops
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id, get_system_cycle, is_aiv
from cannbotdsl.ops.scalar import cube_store_bypass
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import vpack, vreinterpret, vreinterpret_lanes, vstore_strided
from cannbotdsl.ops.reg import (
    vgather,
    vmadd,
    vbitwise_and,
    vshl,
    PackMode,
    UnpackMode,
    mask_xor,
    veq,
    varange,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdups,
    vexp,
    vexp_sub,
    vload,
    vload_broadcast,
    vload_unpack,
    vmem_bar,
    vmul,
    vmuls,
    vreduce_sum,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
)
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.sync import (
    cube_fill_l1_zero,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    cube_sync_pipe,
    onchip_rewind,
    vec_sync_all,
    vec_sync_pipe,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import idx2crd, reinterpret, tile_slice
from cannbotdsl import Array
import torch

from . import pair_rows as _pair_rows

from .flash_kda_metadata import (
    ABI_VERSION,
    HEADER_ABI_VERSION,
    HEADER_BATCH,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STAGE12_ROUND_NUM,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    HEADER_WORDS,
    MAGIC,
    MAX_AIC_CORES,
    STATUS_OK,
    TEMPLATE_STAGED,
    TEMPLATE_WARPED,
    WARPED_GROUP_CHUNKS,
    WARPED_SEQUENCE_LENGTH,
    WARPED_WORDS,
    WARPED_PRODUCER_CORES,
    WARPED_VALUE_SPLITS,
    WORKSPACE_SLOTS,
)
from .flash_kda_metadata import HEADER_HAS_CU, TEMPLATE_PERSISTENT
from .flash_kda_persistent import run_persistent_flash_kda
from .flash_kda_staged_tail import run_staged_flash_kda as _run_staged_h2_tail, _run_stage2_dynamic as _run_stage2_dynamic_tail
from .flash_kda_staged import (
    CHUNK_SIZE,
    D_HALF,
    HALF_CHUNK_SIZE,
    NEUMANN_BLOCK_SIZE,
    NEUMANN_DIAG_BLOCK_NUM,
    STAGE1_BOUNDARY_FLAG_ID,
    STAGE2_BOUNDARY_FLAG_ID,
    SUPPORTED_HEAD_DIM,
    StageOneMatmul,
    StageOneVector,
    StageOneVectorRow32,
    VL,
    _run_stage2_dynamic,
    _stage_boundary_reset,
    run_staged_flash_kda,
    run_warped_flash_kda,
)

# Allocation order is frozen P1: D16 NZ, owned full-pitch N32, prefix.
# N32 is disjoint from score FIX and stays live through the last delayed D gather.
def _init_pipeline1_legacy(self, *, scale_value, subblock_idx):
    self.scale_value = scale_value
    self.subblock_idx = subblock_idx
    self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_qk_exchange = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)))
    self.ub_diag_inv_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout((4, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz').next_write()
    self.ub_inverse_input_full = Buffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)))
    self.ub_inverse_prefix = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 32)))
    self.ub_inverse_indices = reinterpret(self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32)
    self.ub_g_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    self.ub_alpha = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1).next_write()
    self.ub_beta_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, 1)), depth=1).next_write()
    self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)))
    self.ub_v_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_gamma_c = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, D_HALF)), depth=1).next_write()
    self.ub_cs_snapshot = [Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_mqk = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)), depth=2)
    self.ub_bf16_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 128)), depth=2, physical_layout=make_layout((8, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz')
    self.ub_cast_bf16 = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_mqk_bf16 = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
    self.ub_raw_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_kkt = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
    self.ub_kkt_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout(((CHUNK_SIZE + 16 - 1) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz').next_write()
    self.ub_per_d_nd = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, D_HALF)), depth=2)
    self.ub_per_d_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, D_HALF)), depth=2, physical_layout=make_layout(((D_HALF + 16 - 1) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=((NEUMANN_BLOCK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz')
    self.l1_per_d_operand = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
    self.beta_packet = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((64, 256)), depth=1).next_write()
    self.l1_K_decayed_beta_for_W = self.beta_packet[0:64, 0:128]
    self.l1_v_beta = self.beta_packet[0:64, 128:256]
    self.ub_pair_score_fast = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 512)), physical_layout=make_layout((32, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz')
    self.ub_shared_score_nz = reinterpret(self.ub_pair_score_fast, layout=make_layout((128, 128)), data_format='nz', physical_layout=make_layout((8, 8, 16, 16), stride=(2064, 256, 16, 1)))

class StageOneMatmulPipeline1(StageOneMatmul):
    """Original P1 inverse composition and early score publication."""

    @jit
    def compute_pair_inverse(self, vector, identity, inverse_index):
        vector.compute_diagonal_inverse16(self, inverse_index)
        self.compute_pair_inverse_from_ready(identity)


    @jit
    def compute_pair_inverse_from_ready(self, identity):
        negative = self.neumann_power_handoff_l1
        diagonal = self.tile_inv_l1
        self.issue_odd_lower_even_inv_full64(negative, diagonal)
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_aux, init_c=True, unit_flag=3)
        self.fixpipe_packed64_full_to_half_l1(self.tile_power_l1, self.raw_l0c_aux)
        left = self.raw_l0a_db.next_write()
        right = self.raw_l0b_db.next_write()
        mem_copy(left, self.zero_l1)
        for block in range_constexpr(NEUMANN_DIAG_BLOCK_NUM):
            source = tile_slice(diagonal, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (block, block))
            target = reinterpret(left, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(block, block) * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=left.physical_layout.stride))
            mem_copy(target, source)
        mem_copy(reinterpret(right, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz'), identity.permute(1, 0))
        self._load_packed16_pair_to_full64_l0b_trans_with_gap(self.tile_power_l1, right, src0_row_block=1, src0_col_block=0, src1_row_block=3, src1_col_block=2, dst_offset_elems=4 * 256, dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals())
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_main, init_c=True, unit_flag=3)
        mem_copy(self.packed_inv64_l1, self.raw_l0c_main, options=copy_options(unit_flag=2))
        self.compose_odd_even_lower32_to64_accum_full64(negative, self.packed_inv64_l1)


    @jit
    def prepare_fast_score_inputs(self, vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf):
        self.score_scale = vector.scale_value
        destination = self.l1_score_ring.next_write()
        fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0)
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1)
        vector.publish_pair_scores(fast_destination)
        source = reinterpret(self.l1_score_ring.next_read(), layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        return source


    @jit
    def compute_per16_scores(self, vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, inverse_index, buffer_parity):
        self.score_scale = vector.scale_value
        destination = self.l1_score_ring.next_write()
        vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0, destination)
        vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1, destination)
        self.l1_shared_score_cache = self.l1_score_ring.next_read()
        self.issue_per16_cached_scores()


class StageOneVectorRow32Pipeline1(StageOneVectorRow32):
    """Owned full-pitch N32 survives current-score FIX through delayed D16."""

    def __init__(self, *, scale_value, subblock_idx):
        _init_pipeline1_legacy(self, scale_value=scale_value, subblock_idx=subblock_idx)
        self.ub_q = [x.reshape((32, 128)) for x in self.ub_q]
        self.ub_k = [x.reshape((32, 128)) for x in self.ub_k]
        self.ub_g_raw = self.ub_g_raw.reshape((32, 128))
        self.ub_v_raw = self.ub_v_raw.reshape((32, 128))
        self.ub_cs_snapshot = [x.reshape((32, 128)) for x in self.ub_cs_snapshot]
        self.ub_raw_k = [x.reshape((32, 128)) for x in self.ub_raw_k]
        self.ub_cast_bf16 = self.ub_cast_bf16.reshape((32, 128))
        self.pair_refs = self.ub_qk_exchange.flatten()[768:1280,].reshape((4, 128))
        self.pair_totals = [self.ub_qk_exchange.flatten()[1280:1408,], self.ub_qk_exchange.flatten()[1408:1536,]]
        self.pair_offsets = [self.ub_qk_exchange.flatten()[1600:1728,], self.ub_qk_exchange.flatten()[1728:1856,]]

    @jit
    def apply_beta_and_finish_t_for_neumann(
        self, beta_slot, power_handoff_l1, subblock_base: int, buffer_parity: int
    ):
        row_base = subblock_base * HALF_CHUNK_SIZE
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            zero_reg = vdups(0.0, dtypes.float32, mask=row_mask)
            store_mask, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            nz_stride = self.ub_kkt_nz.physical_layout.stride[0]
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                row_off = row * CHUNK_SIZE
                t_true = vload(self.ub_kkt, row_off)
                beta_brc = vload_broadcast(beta_slot, row_base + row)
                t_beta = vmul(t_true, beta_brc, mask=row_mask)
                tril_mask, _ = update_mask(row_base + row, elem_bits=32)
                t_tril = vselect_raw(t_beta, zero_reg, cond_mask=tril_mask)
                neg_t = vmuls(t_tril, -1.0, mask=row_mask)
                vstore(self.ub_inverse_input_full, row_off, neg_t, row_mask)
                neg_t_fp16 = vcast(neg_t, dtypes.float16, mask=row_mask)
                packed = vpack(vreinterpret_lanes(neg_t_fp16, dtypes.uint32), dtypes.uint16)
                packed_half = vreinterpret(packed, dtypes.float16)
                vstore_strided(self.ub_kkt_nz, row * 16, packed_half, store_mask, block_stride=nz_stride // 16)
        self._store_neumann_tmp_to_handoff_l1(power_handoff_l1, subblock_base)


    @jit
    def compute_diagonal_inverse16(self, matmul_stage, chunk_idx):
        if chunk_idx == 0:
            with vf(mode="simd"):
                inverse_fp32, _ = update_mask(CHUNK_SIZE, elem_bits=32)
                low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
                zero = vdups(0.0, dtypes.float32, mask=inverse_fp32)
                inverse_fp16 = vcast(zero, dtypes.float16, mask=inverse_fp32)
                packed_inverse = vreinterpret(
                    vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
                )
                for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                    vstore_strided(
                        self.ub_diag_inv_nz, row * 16, packed_inverse, low,
                        block_stride=self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
                    )
                vmem_bar("vst_vld")
        for start, count in ((0, 11), (11, 5)):
            with vf(mode="simd"):
                self.solve_diagonal_inverse_rows(start, count)
                vmem_bar("vst_vld")
        copy_destination = matmul_stage.tile_inv_l1.partition(dim=0, part_id=self.subblock_idx)
        copy_source = self.ub_diag_inv_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])


    @jit
    def solve_diagonal_inverse_rows(self, start, count):
        """Solve consecutive rows of each 16x16 diagonal inverse with ascending FP32 FMA."""
        lane_mask, _ = update_mask(32, elem_bits=32)
        mask_b16, _ = update_mask(32, elem_bits=16)
        zero = vdups(0.0, dtypes.float32, mask=lane_mask)
        one = vdups(1.0, dtypes.float32, mask=lane_mask)
        if const_expr(start == 0):
            lane_idx = varange(0, dtypes.uint32)
            block_idx = vbitwise_and(lane_idx, vdups(16, dtypes.uint32), mask=lane_mask)
            lane_in_block = vbitwise_and(lane_idx, vdups(15, dtypes.uint32), mask=lane_mask)
            block_base = vadd(vshl(block_idx, 6, mask=lane_mask), block_idx, mask=lane_mask)
            block_base = vadds(block_base, self.subblock_idx * 32, mask=lane_mask)
            vstore(self.ub_inverse_indices, 0, lane_in_block, lane_mask)
            vstore(self.ub_inverse_indices, 32, block_base, lane_mask)
        else:
            lane_in_block = vload(self.ub_inverse_indices, 0)
            block_base = vload(self.ub_inverse_indices, 32)
        inverse_rows = []
        for row in range_constexpr(start, start + count):
            diagonal = veq(lane_in_block, vdups(row, dtypes.uint32), mask=lane_mask)
            inverse_rows.append(vselect_raw(one, zero, cond_mask=diagonal))
        if const_expr(start > 0):
            row_acc0 = inverse_rows[0]
            row_acc1 = inverse_rows[1]
            row_acc2 = inverse_rows[2]
            row_acc3 = inverse_rows[3]
            row_acc4 = inverse_rows[4]
            for col in dsl_range(0, start, 1, unroll=1):
                prefix_inverse = vload(self.ub_inverse_prefix, col * 32)
                indices = vadds(block_base, (start + 0) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc0 = vmadd(value, prefix_inverse, row_acc0, mask=lane_mask)
                indices = vadds(block_base, (start + 1) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc1 = vmadd(value, prefix_inverse, row_acc1, mask=lane_mask)
                indices = vadds(block_base, (start + 2) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc2 = vmadd(value, prefix_inverse, row_acc2, mask=lane_mask)
                indices = vadds(block_base, (start + 3) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc3 = vmadd(value, prefix_inverse, row_acc3, mask=lane_mask)
                indices = vadds(block_base, (start + 4) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc4 = vmadd(value, prefix_inverse, row_acc4, mask=lane_mask)
            inverse_rows = [row_acc0, row_acc1, row_acc2, row_acc3, row_acc4]
        for row in range_constexpr(start, start + count):
            acc = inverse_rows[row - start]
            for col in range_constexpr(start, row):
                indices = vadds(block_base, row * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                acc = vmadd(value, inverse_rows[col - start], acc, mask=lane_mask)
            inverse_rows[row - start] = acc
            if const_expr(start == 0):
                vstore(self.ub_inverse_prefix, row * 32, acc, lane_mask)
            inverse_fp16 = vcast(acc, dtypes.float16, mask=lane_mask)
            packed_inverse = vreinterpret(
                vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
            )
            vstore_strided(
                self.ub_diag_inv_nz, self.subblock_idx * 2 * self.ub_diag_inv_nz.physical_layout.stride[0] + row * 16,
                packed_inverse, mask_b16, block_stride=16 + self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
            )


# Host guarantees the ABI-rounded scale is in closed [-0.125, 0.125].
# Score(c) -> prior MQK/restore -> D(d); current snapshot/Qdecay/beta follows.
@jit
def _run_stage1_body_pipeline1_fast(tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta_brc, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U_pre, gm_w, gm_identity16, workspace_task_base: int, batch: int, head_count: int, chunks_total: int, seq_len: int, head_base: int, group_start: int, group_count: int, eff_group: int, active_core_num: int, task_start: int, task_end: int, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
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
    if block_idx < active_core_num:
        stage1_matmul = StageOneMatmulPipeline1()
        stage1_matmul.score_scale = scale_value
        vector = vector_type(scale_value=scale_value, subblock_idx=subblock_idx)
        task_indices = Array(dtypes.int64, 2)
        task_valid_row_counts = Array(dtypes.int64, 2)
        identity = stage1_matmul.prepare_packed64_identity_l1(gm_identity16)
        stage1_matmul.zero_half_l1(stage1_matmul.zero_l1)
        pipeline_tick = 0
        issued_task_count = 0
        qk_halves_prefetched = False
        for local_task_index in range(task_start, task_end):
            current_local_head_index = local_task_index // group_count
            current_group_chunk_index = local_task_index - current_local_head_index * group_count
            current_chunk_index = group_start + current_group_chunk_index
            current_global_head_index = head_base + current_local_head_index
            current_batch_index, current_value_head_index = idx2crd(current_global_head_index, [batch_count, value_head_count])
            current_query_key_head_index = current_value_head_index // heads_per_key_head
            current_valid_rows = CHUNK_SIZE
            if tail_group:
                if current_group_chunk_index + 1 == group_count:
                    current_valid_rows = tail_rows
            buffer_parity = local_task_index % 2
            vector.issue_raw_gate(gm_g, gm_A_log, gm_dt_bias, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows)
            if not qk_halves_prefetched:
                vector.issue_qk_local_halves(gm_Q, gm_K, current_batch_index, current_query_key_head_index, current_chunk_index, current_valid_rows, buffer_parity)
            else:
                vector.notify_qk_local_halves_ready()
            has_delayed_task = pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count
            delayed_inverse_index = 0
            delayed_workspace_task_index = 0
            delayed_buffer_parity = 0
            if has_delayed_task:
                delayed_task_slot = (pipeline_tick - 1) % 2
                delayed_task_index = task_indices[delayed_task_slot]
                local_head_index = delayed_task_index // group_count
                group_chunk_index = delayed_task_index - local_head_index * group_count
                chunk_index = group_start + group_chunk_index
                global_head_index = head_base + local_head_index
                batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
                buffer_parity = delayed_task_index % 2
                delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
                delayed_inverse_index = delayed_task_index - task_start
                delayed_workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
                delayed_buffer_parity = buffer_parity
                vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
                vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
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
            workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
            buffer_parity = local_task_index % 2
            vector.finish_and_publish_qk_partials(gm_qk_exchange, block_idx, current_valid_rows, buffer_parity)
            vector.issue_peer_qk_partials(gm_qk_exchange, block_idx)
            gate_cumsum_dhalf = vector.activate_issued_gate(lower_bound, current_valid_rows, buffer_parity)
            normalized_k_dhalf, normalized_q_dhalf = vector.finish_qk_partial_exchange(buffer_parity)
            vector.issue_raw_beta(gm_beta_brc, batch_index, value_head_index, chunk_index, current_valid_rows)
            if local_task_index + 1 < task_end:
                next_local_task_index = local_task_index + 1
                next_local_head_index = next_local_task_index // group_count
                next_group_chunk_index = next_local_task_index - next_local_head_index * group_count
                next_chunk_index = group_start + next_group_chunk_index
                next_global_head_index = head_base + next_local_head_index
                next_batch_index, next_value_head_index = idx2crd(next_global_head_index, [batch_count, value_head_count])
                next_query_key_head_index = next_value_head_index // heads_per_key_head
                next_valid_rows = CHUNK_SIZE
                if tail_group:
                    if next_group_chunk_index + 1 == group_count:
                        next_valid_rows = tail_rows
                next_buffer_parity = next_local_task_index % 2
                vector.prefetch_qk_local_halves(gm_Q, gm_K, next_batch_index, next_query_key_head_index, next_chunk_index, next_valid_rows, next_buffer_parity)
                qk_halves_prefetched = True
            else:
                qk_halves_prefetched = False
            score_inputs = stage1_matmul.prepare_fast_score_inputs(vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf)
            stage1_matmul.issue_six_complete32_scores(vector, score_inputs, local_task_index - task_start, buffer_parity)
            if has_delayed_task:
                log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, delayed_workspace_task_index, subblock_idx, delayed_buffer_parity)
                vector.store_restored_state_inputs(gm_k_restored, gm_gamma, delayed_workspace_task_index, log_gamma_c_dhalf, delayed_buffer_parity)
                vector.compute_diagonal_inverse16(stage1_matmul, delayed_inverse_index)
                stage1_matmul.compute_pair_inverse_from_ready(identity)
                stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, delayed_workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)
            vector.prepare_normalized_chunk_inputs(normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity)
            vector.store_q_decayed_scratch(gm_q_decayed, workspace_task_index, vector.ub_cast_bf16)
            vector.activate_issued_beta(current_valid_rows)
            stage1_matmul.finish_per_d_kkt(vector.ub_kkt)
            stage1_matmul.finish_per_d_mqk(vector.ub_mqk)
            issued_task_count = issued_task_count + 1
            pipeline_tick = pipeline_tick + 1
        if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
            delayed_task_slot = (pipeline_tick - 1) % 2
            delayed_task_index = task_indices[delayed_task_slot]
            local_head_index = delayed_task_index // group_count
            group_chunk_index = delayed_task_index - local_head_index * group_count
            chunk_index = group_start + group_chunk_index
            global_head_index = head_base + local_head_index
            batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
            workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
            buffer_parity = delayed_task_index % 2
            delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
            vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
            vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
            stage1_matmul.compute_pair_inverse(vector, identity, delayed_task_index - task_start)
            log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
            vector.store_restored_state_inputs(gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity)
            stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)

@jit
def _run_staged_serial_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (metadata_status == STATUS_OK) and (metadata_core_num == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED):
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
                _run_stage1_body_pipeline1_fast(tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads, chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num, task_start, task_end, scale_value, lower_bound, vector_type=vector_type)
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num, batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base, stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base, stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num)
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()

@jit
def run_staged_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_pipeline1(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)

@jit
def _run_staged_serial_pipeline1_tail(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (metadata_status == STATUS_OK) and (metadata_core_num == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED):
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
                _run_stage1_body_pipeline1_fast(tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads, chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num, task_start, task_end, scale_value, lower_bound, vector_type=vector_type)
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic_tail(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num, batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base, stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base, stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num)
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()

@jit
def run_staged_pipeline1_tail(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_pipeline1_tail(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)

@kernel(profile=cannbotdsl.ProfileSpec(name='flash_kda', op_type='FlashKDA', inputs=('gm_K', 'gm_V', 'gm_Q', 'gm_beta', 'gm_g', 'gm_A_log', 'gm_dt_bias', 'gm_state_in', 'gm_metadata'), outputs=('gm_O',), inouts=('gm_state_out',)))
class flash_kda_pipeline1_kernel:

    def __call__(self, gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
        block_num = get_block_num()
        if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (gm_metadata[HEADER_STATUS] == STATUS_OK) and (gm_metadata[HEADER_CORE_NUM] == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                if gm_metadata[HEADER_HAS_CU] == 1:
                    onchip_rewind(reset_sync_id=True)
                    run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_staged_pipeline1(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVectorRow32Pipeline1)
            elif selected_template == TEMPLATE_WARPED:
                if gm_metadata[HEADER_HAS_CU] == 1:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVectorRow32)
            else:
                onchip_rewind(reset_sync_id=True)
                run_persistent_flash_kda(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias, gm_identity16, gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value, lower_bound)

@kernel(profile=cannbotdsl.ProfileSpec(name='flash_kda', op_type='FlashKDA', inputs=('gm_K', 'gm_V', 'gm_Q', 'gm_beta', 'gm_g', 'gm_A_log', 'gm_dt_bias', 'gm_state_in', 'gm_metadata'), outputs=('gm_O',), inouts=('gm_state_out',)))
class flash_kda_pipeline1_tail_kernel:

    def __call__(self, gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
        block_num = get_block_num()
        if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (gm_metadata[HEADER_STATUS] == STATUS_OK) and (gm_metadata[HEADER_CORE_NUM] == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                if gm_metadata[HEADER_HAS_CU] == 1:
                    onchip_rewind(reset_sync_id=True)
                    _run_staged_h2_tail(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_staged_pipeline1_tail(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVectorRow32Pipeline1)
            elif selected_template == TEMPLATE_WARPED:
                if gm_metadata[HEADER_HAS_CU] == 1:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVectorRow32)
            else:
                onchip_rewind(reset_sync_id=True)
                run_persistent_flash_kda(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias, gm_identity16, gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value, lower_bound)
