# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Persistent sequence scheduling with resident FP32 recurrent state for FlashKDA inference."""

import os
from functools import lru_cache
from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, aot, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    update_mask,
    vadd,
    vadds,
    varange,
    vbitwise_and,
    vcast,
    vdups,
    veq,
    vexp,
    vexp_sub,
    vgather,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vshl,
    vsub,
    vstore,
    vstore_pack,
    vstore_strided,
)
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.sync import (
    cube_fill_l1_zero,
    cube_sync_all,
    cube_sync_pipe,
    vec_sync_all,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import reinterpret, tile_slice
from .chunk_flash_kda_metadata import (
    ABI_VERSION,
    HEADER_ABI_VERSION,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    HEADER_WORDS,
    MAGIC,
    STATUS_OK,
    TEMPLATE_PERSISTENT,
    CHUNK_TASK_BATCH,
    CHUNK_TASK_LENGTH,
    CHUNK_TASK_NEXT,
    CHUNK_TASK_STORAGE_BATCH,
    CHUNK_TASK_TOKEN_START,
    CHUNK_TASK_VALUE_HEAD,
)

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

CHUNK_SIZE = 32

PAIR_SIZE = 2 * CHUNK_SIZE

ROWS_PER_AIV = CHUNK_SIZE

SUPPORTED_HEAD_DIM = 128

D_HALF = SUPPORTED_HEAD_DIM // 2

Q_DECAYED_OPERAND_INDEX = 0

K_RESTORED_OPERAND_INDEX = 1

K_DECAYED_BETA_OPERAND_INDEX = 2

V_BETA_OPERAND_INDEX = 3

DIAGONAL_BLOCK_SIZE = 16

DIAGONAL_BLOCK_COUNT = PAIR_SIZE // DIAGONAL_BLOCK_SIZE

FRACTAL_ELEMENTS = DIAGONAL_BLOCK_SIZE * DIAGONAL_BLOCK_SIZE

compile_cache = getattr(aot, "compile_cache", lru_cache(maxsize=1))

def cast_and_pack_bf16(value, lane_mask):
    value_bf16 = vcast(value, dtypes.bfloat16, mask=lane_mask)
    packed_value = vpack(vreinterpret_lanes(value_bf16, dtypes.uint32), dtypes.uint16)
    return vreinterpret(packed_value, dtypes.bfloat16)

@jit
def load_sequence_tile(dst, src, tile_idx, column_idx, sequence_length, has_tail, l2_cache_ctl: int = 0):
    """Load one ND tile; explicitly zero invalid rows of a partial sequence."""
    rows, cols = dst.shape
    source_tile = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    if const_expr(has_tail):
        first_row = tile_idx * rows
        if first_row + rows <= sequence_length:
            mem_copy(dst, source_tile, options=copy_options(l2_cache_ctl=l2_cache_ctl))
        else:
            with vf(mode="simd"):
                for offset in range(0, rows * cols, D_HALF):
                    lane_mask, _ = update_mask(rows * cols - offset, elem_bits=32)
                    zero_fp32 = vdups(0.0, dtypes.float32, mask=lane_mask)
                    zero_bf16 = vcast(zero_fp32, dtypes.bfloat16, mask=lane_mask)
                    vstore_pack(dst, offset, zero_bf16, lane_mask, pack_mode=PackMode.B32_TO_B16)
                vmem_bar("vst_vld")
            if first_row < sequence_length:
                valid_rows = sequence_length - first_row
                mem_copy(dst[:valid_rows, None], source_tile[:valid_rows, None], options=copy_options(l2_cache_ctl=l2_cache_ctl))
    else:
        mem_copy(dst, source_tile, options=copy_options(l2_cache_ctl=l2_cache_ctl))

@jit
def load_prepared_fp32_tile(dst, src, tile_idx, column_idx, length, tail, l2_cache_ctl: int = 0):
    rows, cols = dst.shape
    tile = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    valid = rows
    if const_expr(tail):
        valid = min(rows, max(0, length - tile_idx * rows))
    if valid < rows:
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for base in range(0, rows * cols, 64):
                vstore(dst, base, zero, mask)
            vmem_bar('vst_vld')
    if valid > 0:
        mem_copy(dst[:valid, None], tile[:valid, None], options=copy_options(l2_cache_ctl=l2_cache_ctl))

class PreparedSequenceInputs:
    """Read scaled normalized Q/K, activated beta and local gate prefixes."""

    def __init__(self, subblock_idx):
        self.subblock_idx = subblock_idx
        self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 64))) for _ in range(4)]
        self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 64))) for _ in range(2)]
        self.ub_v_raw = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 64)))
        self.ub_beta_raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 1)))
        self.gate_slots = [Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 64))) for _ in range(2)]
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
        self.ub_beta_neg = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
        self.ub_operand_staging = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 256)), physical_layout=make_layout((16, 4, 16, 16), stride=(1040, 256, 16, 1)), data_format='nz')
        self.ub_recurrent_operands_nz = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 256)), physical_layout=make_layout((16, 4, 16, 16), stride=(1040, 256, 16, 1)), data_format='nz')
        self.l1_recurrent_operands = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 512)), depth=4)
        self.ub_k_fp32_cache = Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 64)))
        self.operand_tiles = None

    def load_head(self, a_log, bias, value_head_idx):
        pass

    @jit
    def load_chunk_inputs(self, q, k, v, g, beta, chunk_idx):
        vec_sync_wait(PIPE.V, PIPE.MTE2, 6)
        for panel in range_constexpr(2):
            if chunk_idx == 0:
                load_sequence_tile(self.ub_q[panel], q, chunk_idx * 2 + panel, self.subblock_idx, self.sequence_length, self.has_tail)
                load_sequence_tile(self.ub_k[panel], k, chunk_idx * 2 + panel, self.subblock_idx, self.sequence_length, self.has_tail)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 6)
        if chunk_idx == 0:
            self.prefetch_gate_and_beta(g, beta, chunk_idx)
        load_sequence_tile(self.ub_v_raw, v, chunk_idx, self.subblock_idx, self.sequence_length, self.has_tail, l2_cache_ctl=4)

    @jit
    def prefetch_next_head_raw_inputs(self, q, k, v, sequence_length):
        vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
        vec_sync_wait(PIPE.V, PIPE.MTE2, 6)
        for panel in range_constexpr(2):
            load_sequence_tile(self.ub_q[panel], q, panel, self.subblock_idx, sequence_length, True)
            load_sequence_tile(self.ub_k[panel], k, panel, self.subblock_idx, sequence_length, True)
        load_sequence_tile(self.ub_v_raw, v, 0, self.subblock_idx, sequence_length, True, l2_cache_ctl=4)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 6)

    def prefetch_qk_front(self, q, k, chunk_idx):
        self.prefetch_qk_front_geometry(q, k, chunk_idx, self.sequence_length, self.has_tail)

    @jit
    def prefetch_qk_front_geometry(self, q, k, chunk_idx, length, tail):
        load_sequence_tile(self.ub_q[(chunk_idx % 2) * 2 + 0], q, chunk_idx * 2, self.subblock_idx, length, tail)
        load_sequence_tile(self.ub_k[0], k, chunk_idx * 2, self.subblock_idx, length, tail)

    def prefetch_qk_back(self, q, k, chunk_idx):
        self.prefetch_qk_back_geometry(q, k, chunk_idx, self.sequence_length, self.has_tail)

    @jit
    def prefetch_qk_back_geometry(self, q, k, chunk_idx, length, tail):
        load_sequence_tile(self.ub_q[(chunk_idx % 2) * 2 + 1], q, chunk_idx * 2 + 1, self.subblock_idx, length, tail)
        load_sequence_tile(self.ub_k[1], k, chunk_idx * 2 + 1, self.subblock_idx, length, tail)

    @jit
    def prefetch_gate_and_beta(self, g, beta, chunk_idx):
        self.prefetch_gate_and_beta_geometry(g, beta, chunk_idx, self.sequence_length, self.has_tail)

    @jit
    def prefetch_gate_and_beta_geometry(self, g, beta, chunk_idx, length, tail):
        load_prepared_fp32_tile(self.gate_slots[chunk_idx % 2], g, chunk_idx, self.subblock_idx, length, tail, l2_cache_ctl=4)
        load_prepared_fp32_tile(self.ub_beta_raw, beta, chunk_idx, 0, length, tail)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 3)

    def compute_head_norms_and_activations(self, bound, exchange, block, length):
        return self.finish_prepared_inputs(0, length, True)

    def compute_norms_and_activations(self, bound, exchange, block, chunk):
        return self.finish_prepared_inputs(chunk, self.sequence_length, self.has_tail)

    @jit
    def finish_prepared_inputs(self, chunk, length, tail):
        gate_slot = self.gate_slots[chunk % 2]
        vec_sync_wait(PIPE.MTE2, PIPE.V, 6)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        valid = 64
        if const_expr(tail):
            valid = min(64, length - chunk * 64)
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            active, _ = update_mask(valid, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            beta = vselect_raw(vload(self.ub_beta_raw, 0), zero, cond_mask=active)
            vstore(self.ub_beta, 0, beta, mask)
            vstore(self.ub_beta_neg, 0, vmuls(beta, -1.0, mask=mask), mask)
        if self.gate_chunk_size == 32:
            self.expand_local_prefix(valid, True, gate_slot)
        else:
            self.expand_local_prefix(valid, False, gate_slot)

    @jit
    def expand_local_prefix(self, valid, add_back: bool, gate_prefix):
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            front = vload(gate_prefix, (min(valid, 32) - 1) * 64)
            last = vload(gate_prefix, (valid - 1) * 64)
            if const_expr(not add_back):
                if valid > 32:
                    last = vsub(last, front, mask=mask)
                    for row in dsl_range(32, valid, 1, unroll=2):
                        value = vsub(vload(gate_prefix, row * 64), front, mask=mask)
                        vstore(gate_prefix, row * 64, value, mask)
            for row in dsl_range(valid, 64, 1, unroll=2):
                vstore(gate_prefix, row * 64, last, mask)
            vmem_bar('vst_vld')

    @jit
    def prepare_recurrent_operands(self, scale, chunk_decay, gate_prefix, q_chunk, length):
        q_panels = (self.ub_q[(q_chunk % 2) * 2], self.ub_q[(q_chunk % 2) * 2 + 1])
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for panel in range_constexpr(2):
                last = vload(gate_prefix, (panel * 32 + 31) * D_HALF)
                vstore(chunk_decay, panel * D_HALF, vexp(last, mask=lane_mask), lane_mask)
                for row in dsl_range(0, 32, 1, unroll=2):
                    logical_row = panel * 32 + row
                    offset = logical_row * D_HALF
                    prefix = vload(gate_prefix, offset)
                    decay = vexp(prefix, mask=lane_mask)
                    restore = vexp_sub(last, prefix, mask=lane_mask)
                    q = vcast(vload_unpack(q_panels[panel], row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=lane_mask)
                    k = vload(self.ub_k_fp32_cache, offset)
                    v = vcast(vload_unpack(self.ub_v_raw, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=lane_mask)
                    beta = vload_broadcast(self.ub_beta, logical_row)
                    negative_beta = vload_broadcast(self.ub_beta_neg, logical_row)
                    operands = (vmuls(vmul(q, decay, mask=lane_mask), scale, mask=lane_mask), vmul(k, restore, mask=lane_mask), vmul(vmul(k, decay, mask=lane_mask), negative_beta, mask=lane_mask), vmul(v, beta, mask=lane_mask))
                    for field in (0, 1, 2, 3):
                        packed = cast_and_pack_bf16(operands[field], lane_mask)
                        vstore_strided(self.ub_recurrent_operands_nz, logical_row * 16 + field * 4 * self.ub_recurrent_operands_nz.physical_layout.stride[0], packed, low_mask, block_stride=self.ub_recurrent_operands_nz.physical_layout.stride[0] // 16)
        for panel in range_constexpr(2):
            if q_chunk * 64 + panel * 32 < length:
                slot = self.l1_recurrent_operands.next_write()
                for field in range_constexpr(4):
                    dst = tile_slice(slot, (32, 128), (0, field)).partition(dim=1, part_id=self.subblock_idx)
                    src = tile_slice(self.ub_recurrent_operands_nz, (32, 64), (panel, field))
                    mem_copy(dst, src)

    def acquire_recurrent_operands(self):
        slot = self.l1_recurrent_operands.next_read()
        self.operand_tiles = [tile_slice(slot, (32, 128), (0, op)) for op in range(4)]

class RecurrentStateUpdate:
    """Retain FP32 state in UB and publish BF16 snapshots for Cube products."""

    def __init__(self, subblock_idx):
        self.subblock_idx = subblock_idx
        self.ub_state_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, D_HALF)))
        self.ub_state_delta = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, D_HALF)), depth=1).next_write()
        self.ub_state_nz = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, D_HALF)),
            depth=1,
            physical_layout=make_layout((((D_HALF) + 16 - 1) // 16, ((SUPPORTED_HEAD_DIM) + 15) // 16, 16, 16), stride=((((SUPPORTED_HEAD_DIM) + 15) // 16) * 256 + 16, 256, 16, 1)),
            data_format="nz",
        ).next_write()
        self.state_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)), depth=2)
        self.gamma_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((2, D_HALF)), depth=2)
        self.u_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=1)

    def load(self, gm_state_rows):
        mem_copy(self.ub_state_fp32, tile_slice(gm_state_rows, (SUPPORTED_HEAD_DIM, D_HALF), (0, self.subblock_idx)))
        vec_sync_notify(PIPE.MTE2, PIPE.V, 7)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 7)
        self.cast_state_snapshot_to_bf16_nz()
        self.publish_state_snapshot()

    def begin_initial_state_load(self, gm_state_rows):
        # Keep the original resident-state Buffer and its store/load ownership.
        mem_copy(self.ub_state_fp32, tile_slice(gm_state_rows, (SUPPORTED_HEAD_DIM, D_HALF), (0, self.subblock_idx)))
        vec_sync_notify(PIPE.MTE2, PIPE.V, 7)

    def complete_initial_state_load(self):
        # Only linked heads defer this original local readiness wait/snapshot.
        vec_sync_wait(PIPE.MTE2, PIPE.V, 7)
        self.cast_state_snapshot_to_bf16_nz()
        self.publish_state_snapshot()

    @jit
    def cast_state_snapshot_to_bf16_nz(self):
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, SUPPORTED_HEAD_DIM, 1, unroll=4):
                state_bf16 = cast_and_pack_bf16(vload(self.ub_state_fp32, row * D_HALF), lane_mask)
                vstore_strided(
                    self.ub_state_nz, row * 16, state_bf16, low_mask,
                    block_stride=self.ub_state_nz.physical_layout.stride[0] // 16,
                )

    def publish_state_snapshot(self):
        copy_destination = self.state_l1.next_write().partition(dim=1, part_id=self.subblock_idx)
        copy_source = self.ub_state_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    @jit
    def update_recurrent_state(self, part: int):
        chunk_decay = self.current_pair_gamma
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            gamma_c = vload(chunk_decay, part * D_HALF)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, SUPPORTED_HEAD_DIM, 1, unroll=4):
                state_value = vload(self.ub_state_fp32, row * D_HALF)
                state_delta = vload(self.ub_state_delta, row * D_HALF)
                state_next = vmadd(state_value, gamma_c, state_delta, mask=lane_mask)
                vstore(self.ub_state_fp32, row * D_HALF, state_next, lane_mask)
                state_bf16 = cast_and_pack_bf16(state_next, lane_mask)
                vstore_strided(
                    self.ub_state_nz, row * 16, state_bf16, low_mask,
                    block_stride=self.ub_state_nz.physical_layout.stride[0] // 16,
                )

    def store(self, gm_state_rows):
        vec_sync_notify(PIPE.V, PIPE.MTE3, 7)
        vec_sync_wait(PIPE.V, PIPE.MTE3, 7)
        mem_copy(tile_slice(gm_state_rows, (SUPPORTED_HEAD_DIM, D_HALF), (0, self.subblock_idx)), self.ub_state_fp32)

class ChunkMatmul:
    """Compute chunk scores, compose the resident inverse, and update output/state products."""

    def __init__(self):
        self.tile_inv_l1 = tuple(RingBuffer(MemLoc.L1, dtypes.float16, make_layout((32, 32)), depth=1).next_write() for _ in range(2))
        self.packed_inv64_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.inverse_product_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.negative_kkt_l1 = tuple(RingBuffer(MemLoc.L1, dtypes.float16, make_layout((32, 32)), depth=1).next_write() for _ in range(2))
        self.packed_identity_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.zero_l1 = Buffer(MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)))
        self.resident_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.l0a_recurrent = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.l0b_recurrent = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, CHUNK_SIZE)), depth=2)
        self.l0b_state = Buffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)))
        self.l0c_state = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)), depth=1
        ).next_write()
        self.l0c_o = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=1
        ).next_write()
        self.l0c_w = reinterpret(self.l0c_state, layout=make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), data_format="nz")
        self.l0a_scores = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((ROWS_PER_AIV, SUPPORTED_HEAD_DIM)), depth=2
        )
        self.raw_l0a_db = RingBuffer(MemLoc.L0A, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=2)
        self.l0c_kkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1).next_write()
        self.l0c_qkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1).next_write()
        # Current score Fixpipe is consumed before diagonal inversion; next
        # scores start after both C32 updates. Reuse these dead C0 roots so
        # inverse1 does not wait for current state/output Fixpipe's last read.
        self.raw_l0c_main = reinterpret(self.l0c_kkt, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz")
        self.raw_l0c_aux = reinterpret(self.l0c_qkt, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz")
        self.w_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=1)
        # Complete32 score blocks reuse existing score slots and phase-disjoint state RHS.
        self.complete_score_left = (self.l0a_scores.next_write(), self.l0a_scores.next_write())
        self.score_rhs_ring = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((32, 128)), depth=2)
        self.complete_score_right = (self.score_rhs_ring.next_write(), self.score_rhs_ring.next_write())
        self.complete_score_c = tuple(
            reinterpret(root, layout=make_layout((32, 128)), data_format="nz",
                        physical_layout=make_layout((8, 2, 16, 16)))
            for root in (self.l0c_kkt, self.l0c_qkt)
        )

        self.pair_cross_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 32)))
        self.pair_first_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 256)))


    @staticmethod
    def zero_fp16_l1(l1):
        cube_fill_l1_zero(l1, repeat=256, blk_num=1, dst_gap=0)


    @jit
    def compose_chunk_inverse(self, identity, part: int):
        negative = self.negative_kkt_l1[part]
        diagonal = self.tile_inv_l1[part]
        # This intermediate only feeds the lower-left 16x16 tile.
        left = reinterpret(self.raw_l0a_db.next_write(), layout=make_layout((16, 16)),
                           physical_layout=make_layout((1, 1, 16, 16)), data_format='nz')
        right = reinterpret(self.l0b_recurrent.next_write(), dtype=dtypes.float16, layout=make_layout((16, 16)),
                            physical_layout=make_layout((1, 1, 16, 16)), data_format='nz')
        mem_copy(left, negative[16:32, 0:16])
        mem_copy(right, diagonal[0:16, 0:16].permute(1, 0))
        product = reinterpret(self.raw_l0c_aux, layout=make_layout((16, 16)),
                              physical_layout=make_layout((1, 1, 16, 16)), data_format='nz')
        matmul(product, left, right, init=True, unit_flag=3)
        temporary = tile_slice(self.inverse_product_l1, (16, 16), (part, part))
        mem_copy(temporary, product, options=copy_options(unit_flag=3))
        left = reinterpret(self.raw_l0a_db.next_write(), layout=make_layout((32, 32)), physical_layout=make_layout((2, 2, 16, 16)), data_format='nz')
        right = reinterpret(self.l0b_recurrent.next_write(), dtype=dtypes.float16, layout=make_layout((32, 32)), physical_layout=make_layout((2, 2, 16, 16)), data_format='nz')
        mem_copy(left, diagonal)
        mem_copy(right, identity[0:32, 0:32].permute(1, 0))
        mem_copy(right[0:16, 16:32], temporary.permute(1, 0))
        result = reinterpret(self.raw_l0c_main, layout=make_layout((32, 32)), physical_layout=make_layout((2, 2, 16, 16)), data_format='nz')
        matmul(result, left, right, init=True, unit_flag=3)
        mem_copy(tile_slice(self.resident_inv_l1, (32, 32), (part, part)), result, options=copy_options(unit_flag=3))

    def compute_kkt_and_qkt(self, scores_and_inverse, shared_references):
        self.compute_shared_kkt_and_qkt(scores_and_inverse)

    @jit
    def compute_u_pre_and_w(self, preprocessing, recurrent_state, part: int):
        inverse = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 32)), physical_layout=make_layout((2, 2, 16, 16)), data_format='nz')
        mem_copy(inverse, tile_slice(self.resident_inv_l1, (32, 32), (part, part)))
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((128, 32)), physical_layout=make_layout((2, 8, 16, 16)), data_format='nz')
        mem_copy(right, preprocessing.operand_tiles[K_DECAYED_BETA_OPERAND_INDEX].permute(1, 0))
        out = reinterpret(self.l0c_o, layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        matmul(out, inverse, right, init=True)
        mem_copy(self.w_l1.next_write()[0:32, 0:128], out)
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((128, 32)), physical_layout=make_layout((2, 8, 16, 16)), data_format='nz')
        mem_copy(right, preprocessing.operand_tiles[V_BETA_OPERAND_INDEX].permute(1, 0))
        work = reinterpret(self.l0c_w, layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        matmul(work, inverse, right, init=True)

    @jit
    def compute_w_state_and_q_state(self, preprocessing, recurrent_state, part: int):
        mem_copy(self.l0b_state, recurrent_state.state_l1.next_read())
        left = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        mem_copy(left, self.w_l1.next_read()[0:32, 0:128])
        query = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        mem_copy(query, preprocessing.operand_tiles[Q_DECAYED_OPERAND_INDEX])
        work = reinterpret(self.l0c_w, layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        out = reinterpret(self.l0c_o, layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        matmul(work, left, self.l0b_state, init=False)
        matmul(out, query, self.l0b_state, init=True)
        mem_copy(recurrent_state.u_l1.next_write()[0:32, 0:128], work)

    @jit
    def compute_output_and_state_delta(self, preprocessing, recurrent_state, scores_and_inverse, out, chunk_idx, part: int):
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((128, 32)), physical_layout=make_layout((2, 8, 16, 16)), data_format='nz')
        mem_copy(right, preprocessing.operand_tiles[K_RESTORED_OPERAND_INDEX].permute(1, 0))
        value = recurrent_state.u_l1.next_read()[0:32, 0:128]
        left = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((128, 32)), physical_layout=make_layout((2, 8, 16, 16)), data_format='nz')
        mem_copy(left, value.permute(1, 0))
        matmul(self.l0c_state, left, right, init=True)
        causal = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 32)), physical_layout=make_layout((2, 2, 16, 16)), data_format='nz')
        mem_copy(causal, tile_slice(self.current_causal_scores, (32, 32), (part, part)))
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((128, 32)), physical_layout=make_layout((2, 8, 16, 16)), data_format='nz')
        mem_copy(right, value.permute(1, 0))
        output = reinterpret(self.l0c_o, layout=make_layout((32, 128)), physical_layout=make_layout((8, 2, 16, 16)), data_format='nz')
        matmul(output, causal, right, init=False)
        mem_copy(recurrent_state.ub_state_delta, self.l0c_state.partition(dim=1))
        destination = tile_slice(out, (32, 128), (chunk_idx * 2 + part, 0))
        if const_expr(self.has_tail):
            valid = min(32, self.sequence_length - chunk_idx * 64 - part * 32)
            mem_copy(destination[:valid, None], output[:valid, None], options=copy_options(l2_cache_ctl=4))
        else:
            mem_copy(destination, output, options=copy_options(l2_cache_ctl=4))


    def prepare_chunk_identity_l1(self, gm_identity16):
        identity = reinterpret(self.packed_identity_l1, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                               physical_layout=make_layout((2, 2, 16, 16)), data_format="nz")
        cube_fill_l1_zero(identity, repeat=64, blk_num=1, dst_gap=0)
        cube_sync_pipe(PIPE.MTE2)
        for diagonal_tile in range_constexpr(2):
            mem_copy(tile_slice(identity, (16, 16), (diagonal_tile, diagonal_tile)),
                     tile_slice(gm_identity16, (16, 16), (0, 0)))
        return identity

    @jit
    def compute_shared_kkt_and_qkt(self, scores_and_inverse):
        source = reinterpret(scores_and_inverse.l1_score_operands.next_read(), layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        a0, a1 = self.complete_score_left
        b0, b1 = self.complete_score_right
        kkt, qkt = self.complete_score_c
        kk0 = scores_and_inverse.ub_kkt0[0:32, 0:32]
        kk1 = scores_and_inverse.ub_kkt1[0:32, 0:32]
        qk = scores_and_inverse.ub_mqk[0:32, 0:32]
        mem_copy(b0, source[0:32, 256:384])
        mem_copy(a0, source[0:32, 0:128])
        matmul(kkt[0:32, 0:32], a0, b0, init=True)
        mem_copy(a1, source[0:32, 128:256])
        mem_copy(kk0, kkt[0:32, 0:32], options=copy_options(dst_subblock=0))
        matmul(qkt[0:32, 0:32], a1, b0, init=True)
        mem_copy(a0, source[32:64, 0:128])
        mem_copy(b1, source[32:64, 384:512])
        mem_copy(qk, qkt[0:32, 0:32], options=copy_options(dst_subblock=0))
        matmul(kkt[0:32, 32:64], a0, b1, init=True)
        mem_copy(a1, source[32:64, 128:256])
        mem_copy(kk1, kkt[0:32, 32:64], options=copy_options(dst_subblock=1))
        matmul(qkt[0:32, 32:64], a1, b1, init=True)
        mem_copy(qk, qkt[0:32, 32:64], options=copy_options(dst_subblock=1))


class GateWeightedScoresAndDiagonalInverse:
    """Prepare relative-decay score panels and solve four diagonal 16x16 blocks."""

    def __init__(self, subblock_idx, preprocessing):
        self.subblock_idx = subblock_idx
        # Current KKT depends on K-left reaching L1/L0. That field's UB
        # source is therefore dead; next score production starts after inverse.
        self.ub_negative_kkt = reinterpret(preprocessing.ub_operand_staging, dtype=dtypes.float32, layout=make_layout((32, 64)), physical_layout=make_layout((32, 64)), data_format='nd')
        self.ub_score_complete32 = preprocessing.ub_operand_staging
        self.ub_score_operands_nz = reinterpret(
            preprocessing.ub_operand_staging, layout=make_layout((128, 128)), data_format="nz",
            physical_layout=make_layout((8, 8, 16, 16), stride=(2064, 256, 16, 1)),
        )
        self.l1_score_operands = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((18 * DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=1
        )
        # Independent FIX->V ownership for the two C32 destinations.
        # Keep the original 64-element pitch for the unchanged VF loads.
        self.ub_kkt0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((ROWS_PER_AIV, PAIR_SIZE)), depth=1).next_write()
        self.ub_kkt1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((ROWS_PER_AIV, PAIR_SIZE)), depth=1).next_write()
        self.ub_mqk = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((ROWS_PER_AIV, PAIR_SIZE)), depth=1
        ).next_write()
        self.ub_negative_kkt_nz = reinterpret(
            preprocessing.ub_recurrent_operands_nz,
            dtype=dtypes.float16,
            layout=make_layout((ROWS_PER_AIV, PAIR_SIZE)),
            data_format="nz",
            physical_layout=make_layout(
                ((PAIR_SIZE + 15) // 16, (ROWS_PER_AIV + 15) // 16, 16, 16),
                stride=((ROWS_PER_AIV + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.ub_mqk_nz = reinterpret(
            preprocessing.ub_recurrent_operands_nz,
            layout=make_layout((ROWS_PER_AIV, PAIR_SIZE)),
            offset=33 * 16 * 4 * 2,
            data_format="nz",
            physical_layout=make_layout(
                ((PAIR_SIZE + 15) // 16, (ROWS_PER_AIV + 15) // 16, 16, 16),
                stride=((ROWS_PER_AIV + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1)
        self.ub_diag_inv_nz = RingBuffer(
            MemLoc.UB,
            dtypes.float16,
            make_layout((ROWS_PER_AIV, PAIR_SIZE)),
            depth=1,
            physical_layout=make_layout(
                ((PAIR_SIZE + 16 - 1) // 16, (ROWS_PER_AIV + 15) // 16, 16, 16),
                stride=((ROWS_PER_AIV + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
            data_format="nz",
        ).next_write()
        # The K-left field was copied first. Current KKT cannot be available
        # until that field has reached L1 and L0, so its first 2 KiB are dead.
        # Next score production starts only after the current inverse finishes.
        self.ub_inverse_prefix = reinterpret(preprocessing.ub_operand_staging, dtype=dtypes.float32, layout=make_layout((16, 32)), physical_layout=make_layout((16, 32)), offset=8320, data_format='nd')
        self.ub_inverse_indices = reinterpret(
            self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32
        )

    def store_score_operand16(self, value, tile, row, lane_mask):
        vstore_strided(
            self.ub_score_operands_nz, (tile * DIAGONAL_BLOCK_SIZE + row) * 16, value, lane_mask,
            block_stride=self.ub_score_operands_nz.physical_layout.stride[0] // 16,
        )

    @jit
    def compute_diagonal_inverse16(self, matmul_stage, chunk_idx):
        if chunk_idx == 0:
            with vf(mode="simd"):
                inverse_fp32, _ = update_mask(PAIR_SIZE, elem_bits=32)
                low, _ = update_mask(PAIR_SIZE, elem_bits=16)
                zero = vdups(0.0, dtypes.float32, mask=inverse_fp32)
                inverse_fp16 = vcast(zero, dtypes.float16, mask=inverse_fp32)
                packed_inverse = vreinterpret(
                    vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
                )
                for row in dsl_range(0, ROWS_PER_AIV, 1, unroll=4):
                    vstore_strided(
                        self.ub_diag_inv_nz, row * 16, packed_inverse, low,
                        block_stride=self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
                    )
                vmem_bar("vst_vld")
        for start, count in ((0, 11), (11, 5)):
            with vf(mode="simd"):
                self.solve_diagonal_inverse_rows(start, count)
                vmem_bar("vst_vld")
        copy_source = reinterpret(self.ub_diag_inv_nz, layout=make_layout((32, 32)), data_format="nz", physical_layout=make_layout((2, 2, 16, 16), stride=(528, 256, 16, 1)))
        if self.subblock_idx == 0:
            mem_copy(matmul_stage.tile_inv_l1[0], copy_source)
        else:
            mem_copy(matmul_stage.tile_inv_l1[1], copy_source)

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
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                row_acc0 = vmadd(value, prefix_inverse, row_acc0, mask=lane_mask)
                indices = vadds(block_base, (start + 1) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                row_acc1 = vmadd(value, prefix_inverse, row_acc1, mask=lane_mask)
                indices = vadds(block_base, (start + 2) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                row_acc2 = vmadd(value, prefix_inverse, row_acc2, mask=lane_mask)
                indices = vadds(block_base, (start + 3) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                row_acc3 = vmadd(value, prefix_inverse, row_acc3, mask=lane_mask)
                indices = vadds(block_base, (start + 4) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                row_acc4 = vmadd(value, prefix_inverse, row_acc4, mask=lane_mask)
            inverse_rows = [row_acc0, row_acc1, row_acc2, row_acc3, row_acc4]
        for row in range_constexpr(start, start + count):
            acc = inverse_rows[row - start]
            for col in range_constexpr(start, row):
                indices = vadds(block_base, row * 64 + col, mask=lane_mask)
                value = vgather(self.ub_negative_kkt, indices, mask=lane_mask)
                acc = vmadd(value, inverse_rows[col - start], acc, mask=lane_mask)
            inverse_rows[row - start] = acc
            if const_expr(start == 0):
                vstore(self.ub_inverse_prefix, row * 32, acc, lane_mask)
            inverse_fp16 = vcast(acc, dtypes.float16, mask=lane_mask)
            packed_inverse = vreinterpret(
                vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
            )
            vstore_strided(
                self.ub_diag_inv_nz, row * 16,
                packed_inverse, mask_b16, block_stride=16 + self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
            )

    @jit
    def apply_beta_and_mask_kkt(self, preprocessing, matmul_stage):
        if self.subblock_idx == 0:
            self.apply_beta_and_mask_kkt_ready(preprocessing, matmul_stage, self.ub_kkt0)
        else:
            self.apply_beta_and_mask_kkt_ready(preprocessing, matmul_stage, self.ub_kkt1)

    @jit
    def apply_beta_and_mask_kkt_ready(self, preprocessing, matmul_stage, ready_kkt):
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            zero = vdups(0., dtypes.float32, mask=mask)
            for row in dsl_range(0, 32, 1, unroll=4):
                lower, _ = update_mask(row, elem_bits=32)
                beta = vload_broadcast(preprocessing.ub_beta_neg, self.subblock_idx * 32 + row)
                value = vmul(vload(ready_kkt, row * 64), beta, mask=mask)
                negative = vselect_raw(value, zero, cond_mask=lower)
                rounded = vcast(negative, dtypes.float16, mask=mask)
                # Preserve the original persistent FP16 diagonal-solve input.
                vstore(self.ub_negative_kkt, row * 64, vcast(rounded, dtypes.float32, mask=mask), mask)
                off_diagonal, _ = update_mask(min(1, max(0, row - 15)) * 16, elem_bits=32)
                value = vselect_raw(negative, zero, cond_mask=off_diagonal)
                rounded = vcast(value, dtypes.float16, mask=mask)
                packed = vreinterpret(vpack(vreinterpret_lanes(rounded, dtypes.uint32), dtypes.uint16), dtypes.float16)
                vstore_strided(self.ub_negative_kkt_nz, row * 16, packed, low, block_stride=self.ub_negative_kkt_nz.physical_layout.stride[0] // 16)
            vmem_bar('vst_vld')
        source = reinterpret(self.ub_negative_kkt_nz, layout=make_layout((32, 32)), data_format='nz', physical_layout=make_layout((2, 2, 16, 16), stride=(528, 256, 16, 1)))
        if self.subblock_idx == 0:
            mem_copy(matmul_stage.negative_kkt_l1[0], source)
        else:
            mem_copy(matmul_stage.negative_kkt_l1[1], source)

    @jit
    def mask_and_publish_causal_qkt(self):
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            zero = vdups(0., dtypes.float32, mask=mask)
            for row in dsl_range(0, 32, 1, unroll=4):
                causal, _ = update_mask(row + 1, elem_bits=32)
                value = vselect_raw(vload(self.ub_mqk, row * 64), zero, cond_mask=causal)
                packed = cast_and_pack_bf16(value, mask)
                vstore_strided(self.ub_mqk_nz, row * 16, packed, low, block_stride=self.ub_mqk_nz.physical_layout.stride[0] // 16)
        destination = tile_slice(self.mqk_l1.next_write(), (32, 32), (self.subblock_idx, self.subblock_idx))
        source = reinterpret(self.ub_mqk_nz, layout=make_layout((32, 32)), data_format='nz', physical_layout=make_layout((2, 2, 16, 16), stride=(528, 256, 16, 1)))
        mem_copy(destination, source)

    @jit
    def prepare_score_operands(self, preprocessing, q, k, chunk_idx, chunk_num, shared_references, gate_prefix):
        self.pair_preprocessing = preprocessing
        self.scale_value = preprocessing.scale
        self.ub_shared_score_nz = self.ub_score_operands_nz
        destination = self.l1_score_operands.next_write()
        if const_expr(shared_references):
            self.pack_shared_score_panel(preprocessing.ub_q[(chunk_idx % 2) * 2 + 0], preprocessing.ub_k_fp32_cache, gate_prefix, 0)
        else:
            self.pack_per16_score_panel(preprocessing.ub_q[(chunk_idx % 2) * 2 + 0], preprocessing.ub_k_fp32_cache, gate_prefix, 0, destination)
        if chunk_idx + 1 < chunk_num:
            preprocessing.prefetch_qk_front(q, k, chunk_idx + 1)
        if const_expr(shared_references):
            self.pack_shared_score_panel(preprocessing.ub_q[(chunk_idx % 2) * 2 + 1], preprocessing.ub_k_fp32_cache, gate_prefix, 1)
            self.publish_pair_scores(destination)
        else:
            self.pack_per16_score_panel(preprocessing.ub_q[(chunk_idx % 2) * 2 + 1], preprocessing.ub_k_fp32_cache, gate_prefix, 1, destination)
        if chunk_idx + 1 < chunk_num:
            preprocessing.prefetch_qk_back(q, k, chunk_idx + 1)

    @jit
    def prepare_head_score_operands(self, preprocessing, q, k, sequence_length, shared_references, gate_prefix):
        chunk_num = (sequence_length + PAIR_SIZE - 1) // PAIR_SIZE
        self.pair_preprocessing = preprocessing
        self.scale_value = preprocessing.scale
        self.ub_shared_score_nz = self.ub_score_operands_nz
        destination = self.l1_score_operands.next_write()
        if const_expr(shared_references):
            self.pack_shared_score_panel(preprocessing.ub_q[0], preprocessing.ub_k_fp32_cache, gate_prefix, 0)
        else:
            self.pack_per16_score_panel(preprocessing.ub_q[0], preprocessing.ub_k_fp32_cache, gate_prefix, 0, destination)
        if 1 < chunk_num:
            preprocessing.prefetch_qk_front_geometry(q, k, 1, sequence_length, True)
        if const_expr(shared_references):
            self.pack_shared_score_panel(preprocessing.ub_q[1], preprocessing.ub_k_fp32_cache, gate_prefix, 1)
            self.publish_pair_scores(destination)
        else:
            self.pack_per16_score_panel(preprocessing.ub_q[1], preprocessing.ub_k_fp32_cache, gate_prefix, 1, destination)
        if 1 < chunk_num:
            preprocessing.prefetch_qk_back_geometry(q, k, 1, sequence_length, True)

    @jit
    def pack_shared_score_panel(self, q_panel, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx):
        with vf(mode='simd'):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            front = vload(gate_cumsum_dhalf, 16 * 64)
            back = vload(gate_cumsum_dhalf, 48 * 64)
            ref = front if panel_idx == 0 else back
            for row in dsl_range(0, 32, 1, unroll=2):
                logical_row = panel_idx * 32 + row
                off = logical_row * 64
                rawq = vload_unpack(q_panel, row * 64, unpack_mode=UnpackMode.B16_TO_B32)
                rawk = vload_unpack(self.pair_preprocessing.ub_k[panel_idx], row * 64, unpack_mode=UnpackMode.B16_TO_B32)
                qb = rawq
                kb = rawk
                q = vcast(qb, dtypes.float32, mask=mask)
                k = vcast(kb, dtypes.float32, mask=mask)
                vstore(normalized_k_dhalf, off, k, mask)
                gate = vload(gate_cumsum_dhalf, off)
                decay = vexp_sub(gate, ref, mask=mask)
                self.store_complete32_score(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, logical_row, low)
                self.store_complete32_score(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, logical_row, low)
                if const_expr(panel_idx == 0):
                    front_decay = vexp_sub(front, gate, mask=mask)
                    self.store_complete32_score(cast_and_pack_bf16(vmul(k, front_decay, mask=mask), mask), 2, logical_row, low)
                if const_expr(panel_idx == 1):
                    back_decay = vexp_sub(back, gate, mask=mask)
                    self.store_complete32_score(cast_and_pack_bf16(vmul(k, back_decay, mask=mask), mask), 3, logical_row, low)

    def store_complete32_score(self, value, operand, row, mask):
        stride = self.ub_score_complete32.physical_layout.stride[0]
        vstore_strided(self.ub_score_complete32, operand * 4 * stride + row * 16, value, mask, block_stride=stride // 16)

    def store_pair_score(self, value, tile, row, mask):
        stride = self.ub_shared_score_nz.physical_layout.stride[0]
        vstore_strided(self.ub_shared_score_nz, (tile * 16 + row) * 16, value, mask, block_stride=stride // 16)

    @jit
    def publish_pair_scores(self, destination):
        fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format="nz", physical_layout=make_layout((32, 4, 16, 16)))
        for field in range_constexpr(4):
            dst = tile_slice(fast_destination, (64, 128), (0, field)).partition(dim=1, part_id=self.subblock_idx)
            src = tile_slice(self.ub_score_complete32, (64, 64), (0, field))
            mem_copy(dst, src)

    @jit
    def pack_per16_score_panel(self, q_panel, normalized_k, cumsum, panel_idx, destination):
        """Bounded per16 references with two D-half writers for each field."""
        for half in range_constexpr(2):
            col_block = panel_idx * 2 + half
            with vf(mode='simd'):
                mask, _ = update_mask(64, elem_bits=32)
                low, _ = update_mask(64, elem_bits=16)
                ref = vload(cumsum, col_block * 16 * 64)
                for row in dsl_range(0, 16, 1, unroll=2):
                    logical_row = col_block * 16 + row
                    off = logical_row * 64
                    rawq = vload_unpack(q_panel, (half * 16 + row) * 64, unpack_mode=UnpackMode.B16_TO_B32)
                    rawk = vload_unpack(self.pair_preprocessing.ub_k[panel_idx], (half * 16 + row) * 64, unpack_mode=UnpackMode.B16_TO_B32)
                    qb = rawq
                    kb = rawk
                    q = vcast(qb, dtypes.float32, mask=mask)
                    k = vcast(kb, dtypes.float32, mask=mask)
                    vstore(normalized_k, off, k, mask)
                    gate = vload(cumsum, off)
                    decay = vexp_sub(gate, ref, mask=mask)
                    self.store_pair_score(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, row, low)
                    self.store_pair_score(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, row, low)
                    for row_block in range_constexpr(4):
                        if const_expr(row_block >= col_block):
                            right_decay = vexp_sub(vload(cumsum, row_block * 16 * 64), gate, mask=mask)
                            self.store_pair_score(cast_and_pack_bf16(vmul(k, right_decay, mask=mask), mask), 2 + row_block, row, low)
            for kind in range_constexpr(2):
                dst = tile_slice(destination, (16, 128), (2 * col_block + kind, 0)).partition(dim=1, part_id=self.subblock_idx)
                mem_copy(dst, self.ub_shared_score_nz[kind * 16:kind * 16 + 16, 0:64])
            for row_block in range_constexpr(4):
                if const_expr(row_block >= col_block):
                    dst = tile_slice(destination, (16, 128), (8 + row_block * (row_block + 1) // 2 + col_block, 0)).partition(dim=1, part_id=self.subblock_idx)
                    mem_copy(dst, self.ub_shared_score_nz[(2 + row_block) * 16:(3 + row_block) * 16, 0:64])

@jit
def run_persistent_sequence(
    preprocessing,
    recurrent_state,
    matmul_stage,
    scores_and_inverse,
    q,
    k,
    v,
    g,
    beta,
    state_in,
    state_out,
    out,
    a_log,
    bias,
    identity,
    norm_exchange,
    block_idx,
    value_head_idx,
    sequence_length,
    scale,
    lower_bound,
    has_tail,
    shared_references,
    head_inputs_prefetched,
    next_q,
    next_k,
    next_v,
    next_g,
    next_beta,
    next_value_head_idx,
    next_sequence_length,
):
    """Keep FP32 state resident; schedule pairs of independent C32 updates."""
    preprocessing.has_tail = has_tail
    preprocessing.sequence_length = sequence_length
    matmul_stage.has_tail = has_tail
    matmul_stage.sequence_length = sequence_length
    chunk_num = (sequence_length + PAIR_SIZE - 1) // PAIR_SIZE
    next_head_inputs_prefetched = False
    if not head_inputs_prefetched:
        preprocessing.load_head(a_log, bias, value_head_idx)
        recurrent_state.load(state_in)
    else:
        recurrent_state.begin_initial_state_load(state_in)
    if not head_inputs_prefetched:
        vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
        preprocessing.load_chunk_inputs(q, k, v, g, beta, 0)
        preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, 0)
        scores_and_inverse.prepare_score_operands(preprocessing, q, k, 0, chunk_num, shared_references, preprocessing.gate_slots[0])
        if chunk_num > 1:
            preprocessing.prefetch_gate_and_beta(g, beta, 1)
        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), preprocessing.gate_slots[0], 0, sequence_length)
    for chunk_idx in range(chunk_num):
        if chunk_idx + 1 < chunk_num:
            vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
            preprocessing.load_chunk_inputs(q, k, v, g, beta, chunk_idx + 1)
        elif next_sequence_length > 0:
            preprocessing.prefetch_next_head_raw_inputs(next_q, next_k, next_v, next_sequence_length)
            preprocessing.prefetch_gate_and_beta_geometry(next_g, next_beta, 0, next_sequence_length, True)
        if chunk_idx > 0 or not head_inputs_prefetched:
            matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
        scores_and_inverse.apply_beta_and_mask_kkt(preprocessing, matmul_stage)
        scores_and_inverse.compute_diagonal_inverse16(matmul_stage, chunk_idx)
        scores_and_inverse.mask_and_publish_causal_qkt()
        matmul_stage.compose_chunk_inverse(identity, part=0)
        matmul_stage.current_causal_scores = scores_and_inverse.mqk_l1.next_read()
        recurrent_state.current_pair_gamma = recurrent_state.gamma_ub.next_read()
        for part in range_constexpr(2):
            if const_expr(part == 0):
                last_part = part == 1 or chunk_idx * PAIR_SIZE + 32 >= sequence_length
                preprocessing.acquire_recurrent_operands()
                matmul_stage.compute_u_pre_and_w(preprocessing, recurrent_state, part)
                if chunk_idx == 0 and part == 0 and head_inputs_prefetched:
                    recurrent_state.complete_initial_state_load()
                matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state, part)
                if last_part:
                    if chunk_idx + 1 < chunk_num:
                        preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, chunk_idx + 1)
                        scores_and_inverse.prepare_score_operands(preprocessing, q, k, chunk_idx + 1, chunk_num, shared_references, preprocessing.gate_slots[(chunk_idx + 1) % 2])
                        if chunk_idx + 2 < chunk_num:
                            preprocessing.prefetch_gate_and_beta(g, beta, chunk_idx + 2)
                    elif next_sequence_length > 0:
                        # Current beta, diagonal scratch and old-state snapshot have been consumed.
                        # Explicit next geometry never changes the current Cube output geometry.
                        preprocessing.load_head(a_log, bias, next_value_head_idx)
                        preprocessing.compute_head_norms_and_activations(lower_bound, norm_exchange, block_idx, next_sequence_length)
                        scores_and_inverse.prepare_head_score_operands(preprocessing, next_q, next_k, next_sequence_length, shared_references, preprocessing.gate_slots[0])
                        if next_sequence_length > PAIR_SIZE:
                            preprocessing.prefetch_gate_and_beta_geometry(next_g, next_beta, 1, next_sequence_length, True)
                matmul_stage.compute_output_and_state_delta(preprocessing, recurrent_state, scores_and_inverse, out, chunk_idx, part)
                # Both AIVs publish a local inverse, including an invalid tail part.
                # Consume both quanta as before; only their execution order changes.
                # C0 locks retain prior output/state Fixpipe's last read.
                matmul_stage.compose_chunk_inverse(identity, part=1)
                if last_part:
                    if chunk_idx + 1 == chunk_num and next_sequence_length > 0:
                        # The next score packet is ready; its Cube products do not read state.
                        # Start them before next operands and the old head's Vec update/store.
                        matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
                    if chunk_idx + 1 < chunk_num:
                        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), preprocessing.gate_slots[(chunk_idx + 1) % 2], chunk_idx + 1, sequence_length)
                    elif next_sequence_length > 0:
                        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), preprocessing.gate_slots[0], 0, next_sequence_length)
                        next_head_inputs_prefetched = True
                recurrent_state.update_recurrent_state(part)
                if chunk_idx * PAIR_SIZE + (part + 1) * 32 < sequence_length:
                    recurrent_state.publish_state_snapshot()
            elif chunk_idx * PAIR_SIZE + 32 < sequence_length:
                last_part = part == 1 or chunk_idx * PAIR_SIZE + 32 >= sequence_length
                preprocessing.acquire_recurrent_operands()
                matmul_stage.compute_u_pre_and_w(preprocessing, recurrent_state, part)
                if chunk_idx == 0 and part == 0 and head_inputs_prefetched:
                    recurrent_state.complete_initial_state_load()
                matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state, part)
                if last_part:
                    if chunk_idx + 1 < chunk_num:
                        preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, chunk_idx + 1)
                        scores_and_inverse.prepare_score_operands(preprocessing, q, k, chunk_idx + 1, chunk_num, shared_references, preprocessing.gate_slots[(chunk_idx + 1) % 2])
                        if chunk_idx + 2 < chunk_num:
                            preprocessing.prefetch_gate_and_beta(g, beta, chunk_idx + 2)
                    elif next_sequence_length > 0:
                        # Current beta, diagonal scratch and old-state snapshot have been consumed.
                        # Explicit next geometry never changes the current Cube output geometry.
                        preprocessing.load_head(a_log, bias, next_value_head_idx)
                        preprocessing.compute_head_norms_and_activations(lower_bound, norm_exchange, block_idx, next_sequence_length)
                        scores_and_inverse.prepare_head_score_operands(preprocessing, next_q, next_k, next_sequence_length, shared_references, preprocessing.gate_slots[0])
                        if next_sequence_length > PAIR_SIZE:
                            preprocessing.prefetch_gate_and_beta_geometry(next_g, next_beta, 1, next_sequence_length, True)
                matmul_stage.compute_output_and_state_delta(preprocessing, recurrent_state, scores_and_inverse, out, chunk_idx, part)
                if last_part:
                    if chunk_idx + 1 == chunk_num and next_sequence_length > 0:
                        # The next score packet is ready; its Cube products do not read state.
                        # Start them before next operands and the old head's Vec update/store.
                        matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
                    if chunk_idx + 1 < chunk_num:
                        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), preprocessing.gate_slots[(chunk_idx + 1) % 2], chunk_idx + 1, sequence_length)
                    elif next_sequence_length > 0:
                        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), preprocessing.gate_slots[0], 0, next_sequence_length)
                        next_head_inputs_prefetched = True
                recurrent_state.update_recurrent_state(part)
                if chunk_idx * PAIR_SIZE + (part + 1) * 32 < sequence_length:
                    recurrent_state.publish_state_snapshot()
    recurrent_state.store(state_out)
    return next_head_inputs_prefetched

@jit
def run_persistent_flash_kda(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, state_in: Tensor, a_log: Tensor, bias: Tensor, identity: Tensor, norm_exchange: Tensor, out: Tensor, state_out: Tensor, metadata: Tensor, scale: float, lower_bound: float, gate_chunk_size: int, *,
                             input_type=PreparedSequenceInputs, state_type=RecurrentStateUpdate,
                             matmul_type=ChunkMatmul, score_type=GateWeightedScoresAndDiagonalInverse,
                             run_sequence=run_persistent_sequence):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    core_num = get_block_num()
    qk_head_group_size = v.shape[1] // q.shape[1]
    preprocessing = input_type(subblock_idx)
    preprocessing.gate_chunk_size = gate_chunk_size
    preprocessing.scale = scale
    preprocessing.lower_bound = lower_bound
    recurrent_state = state_type(subblock_idx)
    matmul_stage = matmul_type()
    scores_and_inverse = score_type(subblock_idx, preprocessing)
    packed_identity = matmul_stage.prepare_chunk_identity_l1(identity)
    matmul_stage.zero_fp16_l1(matmul_stage.zero_l1)
    if metadata[HEADER_STATUS] == STATUS_OK and metadata[HEADER_CORE_NUM] == core_num and (metadata[HEADER_MAGIC] == MAGIC) and (metadata[HEADER_ABI_VERSION] == ABI_VERSION) and (metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT):
        task = metadata[HEADER_WORDS + block_idx]
        head_inputs_prefetched = False
        while task != 0:
            batch_idx = metadata[task + CHUNK_TASK_BATCH]
            storage_batch_idx = metadata[task + CHUNK_TASK_STORAGE_BATCH]
            token_start = metadata[task + CHUNK_TASK_TOKEN_START]
            sequence_length = dtypes.int64(metadata[task + CHUNK_TASK_LENGTH])
            value_head_idx = metadata[task + CHUNK_TASK_VALUE_HEAD]
            token_stop = token_start + sequence_length
            qk_head_idx = value_head_idx // qk_head_group_size
            sequence_q = q[storage_batch_idx, qk_head_idx, token_start:token_stop, None]
            sequence_k = k[storage_batch_idx, qk_head_idx, token_start:token_stop, None]
            sequence_v = v[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            sequence_g = g[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            sequence_beta = beta[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            sequence_out = out[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            initial_state = state_in[batch_idx, value_head_idx, None, None]
            final_state = state_out[batch_idx, value_head_idx, None, None]
            next_task = metadata[task + CHUNK_TASK_NEXT]
            next_storage_batch_idx = storage_batch_idx
            next_token_start = token_start
            next_token_stop = token_stop
            next_sequence_length = dtypes.int64(0)
            next_value_head_idx = value_head_idx
            if next_task != 0:
                next_storage_batch_idx = metadata[next_task + CHUNK_TASK_STORAGE_BATCH]
                next_token_start = metadata[next_task + CHUNK_TASK_TOKEN_START]
                next_sequence_length = dtypes.int64(metadata[next_task + CHUNK_TASK_LENGTH])
                next_value_head_idx = metadata[next_task + CHUNK_TASK_VALUE_HEAD]
                next_token_stop = next_token_start + next_sequence_length
            next_qk_head_idx = next_value_head_idx // qk_head_group_size
            next_sequence_q = q[next_storage_batch_idx, next_qk_head_idx, next_token_start:next_token_stop, None]
            next_sequence_k = k[next_storage_batch_idx, next_qk_head_idx, next_token_start:next_token_stop, None]
            next_sequence_v = v[next_storage_batch_idx, next_value_head_idx, next_token_start:next_token_stop, None]
            next_sequence_g = g[next_storage_batch_idx, next_value_head_idx, next_token_start:next_token_stop, None]
            next_sequence_beta = beta[next_storage_batch_idx, next_value_head_idx, next_token_start:next_token_stop, None]
            if sequence_length % PAIR_SIZE == 0:
                head_inputs_prefetched = run_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, False, True, head_inputs_prefetched, next_sequence_q, next_sequence_k, next_sequence_v, next_sequence_g, next_sequence_beta, next_value_head_idx, next_sequence_length)
            else:
                head_inputs_prefetched = run_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, True, True, head_inputs_prefetched, next_sequence_q, next_sequence_k, next_sequence_v, next_sequence_g, next_sequence_beta, next_value_head_idx, next_sequence_length)
            task = next_task
    cube_sync_all()
    vec_sync_all()
