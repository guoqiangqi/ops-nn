# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Persistent FlashKDA with resident FP32 state and two C32 blocks per recurrence step."""

import os
from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, dtypes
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
    vselect,
    vshl,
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

SUPPORTED_HEAD_DIM = 128

D_HALF = SUPPORTED_HEAD_DIM // 2

Q_DECAYED_OPERAND_INDEX = 0

K_RESTORED_OPERAND_INDEX = 1

K_DECAYED_BETA_OPERAND_INDEX = 2

V_BETA_OPERAND_INDEX = 3

DIAGONAL_BLOCK_SIZE = 16

DIAGONAL_BLOCK_COUNT = PAIR_SIZE // DIAGONAL_BLOCK_SIZE

FRACTAL_ELEMENTS = DIAGONAL_BLOCK_SIZE * DIAGONAL_BLOCK_SIZE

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


def load_bf16(source, offset, mask):
    return vcast(vload_unpack(source, offset, unpack_mode=UnpackMode.B16_TO_B32),
                 dtypes.float32, mask=mask)


class PreparedSequenceInputs:
    """Load prepared inputs and pack the operands for one paired C32 step."""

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
        self.configure_tall_operands(64, 2)
        # C64 inverse scratch can reuse the score staging after its L1 publication.
        self.ub_q_norm = reinterpret(self.ub_operand_staging, layout=make_layout((64, 64)),
                                     physical_layout=make_layout((64, 64)), data_format="nd")
        self.current_prefix = self.gate_slots[1]
        self.current_q = (self.ub_q[2], self.ub_q[3])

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

    def prefetch_qk_back(self, q, k, chunk_idx):
        self.prefetch_qk_back_geometry(q, k, chunk_idx, self.sequence_length, self.has_tail)

    @jit
    def prefetch_gate_and_beta(self, g, beta, chunk_idx):
        self.prefetch_gate_and_beta_geometry(g, beta, chunk_idx, self.sequence_length, self.has_tail)

    def compute_head_norms_and_activations(self, bound, exchange, block, length):
        return self.finish_prepared_inputs(0, length, True)

    def compute_norms_and_activations(self, bound, exchange, block, chunk):
        return self.finish_prepared_inputs(chunk, self.sequence_length, self.has_tail)

    def configure_tall_operands(self, chunk, depth):
        self.recurrent_chunk = chunk
        physical = make_layout((4, 16, 16, 16), stride=(4112, 256, 16, 1))
        self.tall_staging = reinterpret(self.ub_recurrent_operands_nz, layout=make_layout((256, 64)),
                                        physical_layout=physical, data_format="nz")
        self.l1_recurrent_operands = RingBuffer(MemLoc.L1, dtypes.bfloat16,
                                               make_layout((4 * chunk, 128)), depth=depth)

    @jit
    def pack_recurrent_field_rows(self, q, prefix, gamma, scale, panel: int, is_c32: bool, q_is_panel: bool = False):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            last_row = (panel + 1) * 32 - 1 if is_c32 else 63
            last = vload(prefix, last_row * 64)
            if const_expr(is_c32 or panel == 0):
                vstore(gamma, panel * 64, vexp(last, mask=mask), mask)
            for row in dsl_range(0, 32, 1, unroll=2):
                token = panel * 32 + row
                offset = token * 64
                gate = vload(prefix, offset)
                decay = vexp(gate, mask=mask)
                restore = vexp_sub(last, gate, mask=mask)
                query = load_bf16(q, row * 64 if is_c32 or q_is_panel else offset, mask)
                key = vload(self.ub_k_fp32_cache, offset)
                value = load_bf16(self.ub_v_raw, offset, mask)
                beta = vload_broadcast(self.ub_beta, token)
                negative_beta = vload_broadcast(self.ub_beta_neg, token)
                fields = (vmuls(vmul(query, decay, mask=mask), scale, mask=mask),
                          vmul(key, restore, mask=mask),
                          vmul(vmul(key, decay, mask=mask), negative_beta, mask=mask),
                          vmul(value, beta, mask=mask))
                for field in (0, 1, 2, 3):
                    target = panel * 128 + field * 32 + row if is_c32 else field * 64 + token
                    if const_expr(field == K_DECAYED_BETA_OPERAND_INDEX):
                        half = vcast(fields[field], dtypes.float16, mask=mask)
                        # The common DMA packet transports both types in raw 16-bit lanes.
                        packed = vreinterpret(vpack(vreinterpret_lanes(half, dtypes.uint32), dtypes.uint16), dtypes.bfloat16)
                    else:
                        packed = cast_and_pack_bf16(fields[field], mask)
                    vstore_strided(self.tall_staging, target * 16, packed, low,
                                   block_stride=self.tall_staging.physical_layout.stride[0] // 16)

    def publish_recurrent_panel(self, packet):
        rows = 4 * self.recurrent_chunk
        slot = self.l1_recurrent_operands.next_write().partition(dim=1, part_id=self.subblock_idx)
        mem_copy(slot, tile_slice(self.tall_staging, (rows, 64), (packet, 0)))

    def acquire_recurrent_operands(self):
        slot = self.l1_recurrent_operands.next_read()
        self.operand_tiles = [tile_slice(slot, (self.recurrent_chunk, 128), (field, 0))
                              for field in range(4)]
        fp16_packet = reinterpret(slot, dtype=dtypes.float16)
        self.weighted_key_fp16 = tile_slice(
            fp16_packet, (self.recurrent_chunk, 128), (K_DECAYED_BETA_OPERAND_INDEX, 0),
        )

    @jit
    def finish_prepared_inputs(self, index, length, has_tail):
        vec_sync_wait(PIPE.MTE2, PIPE.V, 6)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        valid = 64
        if const_expr(has_tail):
            valid = min(64, length - index * 64)
        self.make_prefix(valid, self.gate_chunk_size == 32)

    @jit
    def make_prefix(self, valid, input_chunk32):
        raw = self.gate_slots[0]
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            used, _ = update_mask(valid, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            beta = vselect(vload(self.ub_beta_raw, 0), zero, cond_mask=used)
            vstore(self.ub_beta, 0, beta, mask)
            vstore(self.ub_beta_neg, 0, vmuls(beta, -1.0, mask=mask), mask)
            last = vload(raw, (valid - 1) * D_HALF)
            for row in dsl_range(0, min(valid, CHUNK_SIZE), 1, unroll=4):
                vstore(self.current_prefix, row * D_HALF, vload(raw, row * D_HALF), mask)
            if valid > CHUNK_SIZE:
                if input_chunk32:
                    offset = vload(raw, (CHUNK_SIZE - 1) * D_HALF)
                    last = vadd(last, offset, mask=mask)
                    for row in dsl_range(CHUNK_SIZE, valid, 1, unroll=4):
                        back = vload(raw, row * D_HALF)
                        vstore(self.current_prefix, row * D_HALF, vadd(back, offset, mask=mask), mask)
                else:
                    # A C64 prefix already includes the first 32 tokens.
                    for row in dsl_range(CHUNK_SIZE, valid, 1, unroll=4):
                        vstore(self.current_prefix, row * D_HALF, vload(raw, row * D_HALF), mask)
            for row in dsl_range(valid, 64, 1, unroll=2):
                vstore(self.current_prefix, row * 64, last, mask)
            vmem_bar("vst_vld")

    @jit
    def prefetch_gate_and_beta_geometry(self, gate, beta, index, length, has_tail):
        load_prepared_fp32_tile(self.gate_slots[0], gate, index, self.subblock_idx, length, has_tail,
                                   l2_cache_ctl=4)
        load_prepared_fp32_tile(self.ub_beta_raw, beta, index, 0, length, has_tail)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 3)

    @jit
    def prefetch_qk_front_geometry(self, q, k, index, length, has_tail):
        load_sequence_tile(self.ub_q[0], q, index * 2, self.subblock_idx, length, has_tail)
        load_sequence_tile(self.ub_k[0], k, index * 2, self.subblock_idx, length, has_tail)

    @jit
    def prefetch_qk_back_geometry(self, q, k, index, length, has_tail):
        load_sequence_tile(self.ub_q[1], q, index * 2 + 1, self.subblock_idx, length, has_tail)
        load_sequence_tile(self.ub_k[1], k, index * 2 + 1, self.subblock_idx, length, has_tail)

    @jit
    def prepare_recurrent_operands(self, scale, gamma):
        for panel in range_constexpr(2):
            self.pack_recurrent_field_rows(self.current_q[panel], self.current_prefix, gamma,
                                           scale, panel, False, True)
        self.publish_recurrent_panel(0)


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
        self.gamma_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((D_HALF,)), depth=2)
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
    def update_recurrent_state(self):
        chunk_decay = self.gamma_ub.next_read()
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            gamma_c = vload(chunk_decay, 0)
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
    """Compute full-pair score, inverse, output, and state products."""

    def __init__(self):
        self.tile_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.packed_inv64_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.inverse_product_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.negative_kkt_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.packed_identity_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.zero_l1 = Buffer(MemLoc.L1, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)))
        self.resident_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.l0a_recurrent = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.l0b_recurrent = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, PAIR_SIZE)), depth=2)
        self.l0b_state = Buffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)))
        self.l0c_state = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)), depth=1
        ).next_write()
        self.l0c_o = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=1
        ).next_write()
        self.l0c_w = reinterpret(self.l0c_state, layout=make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), data_format="nz")
        self.l0a_scores = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2
        )
        self.raw_l0a_db = RingBuffer(MemLoc.L0A, dtypes.float16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=2)
        self.raw_l0c_main = reinterpret(self.l0c_state, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz")
        self.raw_l0c_aux = reinterpret(self.l0c_o, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz")
        self.l0c_kkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1).next_write()
        self.l0c_qkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1).next_write()
        self.w_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM)), depth=1)
        self.raw_l0b_pending = []
        self.raw_operand_layout = make_layout((PAIR_SIZE, SUPPORTED_HEAD_DIM))
        l0b_cache_0 = self.l0b_recurrent.next_write()
        l0b_cache_1 = self.l0b_recurrent.next_write()
        l0b_cache_2 = self.l0b_state
        k_transpose_panels = []
        panel_layout = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
        for slot, panel in panel_layout:
            operand = reinterpret(
                (l0b_cache_0, l0b_cache_1, l0b_cache_2)[slot],
                layout=make_layout((DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
                offset=panel * DIAGONAL_BLOCK_SIZE * SUPPORTED_HEAD_DIM * 2,
                data_format="nz",
            )
            k_transpose_panels.append(operand)
        self.k_transpose_l0b_cache = tuple(k_transpose_panels)
        fallback_panels = []
        fallback_layout = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1))
        for slot, panel in fallback_layout:
            operand = reinterpret(
                (l0b_cache_0, l0b_cache_1, l0b_cache_2)[slot],
                layout=make_layout((DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
                offset=panel * DIAGONAL_BLOCK_SIZE * SUPPORTED_HEAD_DIM * 2,
                data_format="nz",
            )
            fallback_panels.append(operand)
        self.k_transpose_l0b_fallback_cache = tuple(fallback_panels)

        # Complete32 score blocks reuse existing score slots and phase-disjoint state RHS.
        self.complete_score_left = (self.l0a_scores.next_write(), self.l0a_scores.next_write())
        self.complete_score_right = tuple(
            reinterpret(self.l0b_state, layout=make_layout((32, 128)), offset=index * 8192,
                        data_format="nz", physical_layout=make_layout((8, 2, 16, 16)))
            for index in range(3)
        )
        self.complete_score_c = tuple(
            reinterpret(root, layout=make_layout((32, 128)), data_format="nz",
                        physical_layout=make_layout((8, 2, 16, 16)))
            for root in (self.l0c_kkt, self.l0c_qkt)
        )

        self.pair_cross_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 32)))
        self.pair_first_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 256)))

    @staticmethod
    def l0_matrix_block_offset_elems(row_block: int, col_block: int):
        return (row_block * DIAGONAL_BLOCK_COUNT + col_block) * FRACTAL_ELEMENTS

    @staticmethod
    def zero_fp16_l1(l1):
        cube_fill_l1_zero(l1, repeat=256, blk_num=1, dst_gap=0)

    @staticmethod
    def publish_resident_inverse_bf16_l1(dst_ring_buffer, c_tile):
        mem_copy(dst_ring_buffer, c_tile, options=copy_options(unit_flag=3))

    @staticmethod
    def _pair_inverse_compact_view(root, outer_size: int, contract_size: int):
        return reinterpret(root, layout=make_layout((outer_size, contract_size)), data_format="nz", physical_layout=make_layout((contract_size // 16, outer_size // 16, 16, 16)))

    @staticmethod
    def _pair_inverse_fractal_block(slot, outer_block: int, contract_block: int):
        outer_blocks = slot.shape[0] // DIAGONAL_BLOCK_SIZE
        fractal = contract_block * outer_blocks + outer_block
        return reinterpret(slot, layout=make_layout((16, 16)), offset=fractal * 512, data_format="nz", physical_layout=make_layout((1, 1, 16, 16)))

    @jit
    def _initialize_inverse_l0a_background(self, left, first_chunk):
        if first_chunk:
            mem_copy(left, self.zero_l1)

    def compose_chunk_inverse64(self, identity, first_chunk):
        negative = self.negative_kkt_l1
        diagonal = self.tile_inv_l1
        # Only T0/T1 are consumed: one complete M32N32K16 product.
        left = self._pair_inverse_compact_view(self.raw_l0a_db.next_write(), 32, 16)
        raw_right = self.l0b_recurrent.next_write().reinterpret(layout=self.raw_operand_layout, dtype=dtypes.float16, data_format="nz")
        right = self._pair_inverse_compact_view(raw_right, 32, 16)
        for pair in range_constexpr(2):
            mem_copy(self._pair_inverse_fractal_block(left, pair, 0), tile_slice(negative, (16, 16), (pair * 2 + 1, pair * 2)))
            mem_copy(self._pair_inverse_fractal_block(right, pair, 0), tile_slice(diagonal, (16, 16), (pair * 2, pair * 2)).permute(1, 0))
        first_c = self._pair_inverse_compact_view(self.raw_l0c_aux, 32, 32)
        matmul(first_c, self._pair_inverse_compact_view(self.raw_l0a_db.next_read(), 32, 16), right, init=True, unit_flag=3)
        power = self._pair_inverse_compact_view(self.inverse_product_l1, 32, 32)
        mem_copy(power, first_c, options=copy_options(unit_flag=3))
        left = self.raw_l0a_db.next_write()
        right = self.l0b_recurrent.next_write().reinterpret(layout=self.raw_operand_layout, dtype=dtypes.float16, data_format='nz')
        self.raw_l0b_pending.append(reinterpret(right, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz"))
        # A1 keeps its zero background between chunks of the same head.
        self._initialize_inverse_l0a_background(left, first_chunk)
        for block in range_constexpr(DIAGONAL_BLOCK_COUNT):
            source = tile_slice(diagonal, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (block, block))
            target = reinterpret(left, layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(block, block) * 2, physical_layout=make_layout(((DIAGONAL_BLOCK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=left.physical_layout.stride))
            mem_copy(target, source)
        mem_copy(reinterpret(right, layout=make_layout((PAIR_SIZE, PAIR_SIZE)), data_format="nz"), (identity).permute(1, 0))
        # Keep the full64 second composition, including exact zero off-diagonals.
        # Persistent consumes the entire resident inverse, unlike staged pair-W/U.
        right_full = self._pair_inverse_compact_view(right, 64, 64)
        for pair in range_constexpr(2):
            mem_copy(self._pair_inverse_fractal_block(right_full, pair * 2, pair * 2 + 1), tile_slice(power, (16, 16), (pair, pair)).permute(1, 0))
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_main, init_c=True, unit_flag=3)
        # The BF16 resident publication below consumes the same completion last.
        mem_copy(self.packed_inv64_l1, self.raw_l0c_main, options=copy_options(unit_flag=2))
        self.compose_odd_even_lower32_to64_accum_full64(negative, self.packed_inv64_l1)

    def compute_u_pre_and_w(self, preprocessing, recurrent_state):
        inverse_fp16 = self._load_resident_inv_to_l0a(self.packed_inv64_l1, dtypes.float16)
        k_beta_l0b = self._load_beta_to_l0b(preprocessing.weighted_key_fp16, dtypes.float16)
        # W uses O's accumulator until Q@state, so its L1 copy can overlap U_pre.
        matmul(self.l0c_o, inverse_fp16, k_beta_l0b, init=True)
        mem_copy(self.w_l1.next_write(), self.l0c_o)
        inverse_bf16 = self._load_resident_inv_to_l0a(self.resident_inv_l1, dtypes.bfloat16)
        v_beta_l0b = self._load_beta_to_l0b(preprocessing.operand_tiles[V_BETA_OPERAND_INDEX])
        matmul(self.l0c_w, inverse_bf16, v_beta_l0b, init=True)

    def compute_w_state_and_q_state(self, preprocessing, recurrent_state):
        state_l0b = self.l0b_state
        state_l0b_source = recurrent_state.state_l1.next_read()
        state_l0b = state_l0b.reinterpret(layout=make_layout(state_l0b_source.shape))
        mem_copy(state_l0b, state_l0b_source)
        w_l0a = self.l0a_recurrent.next_write()
        w_l0a_source = self.w_l1.next_read()
        w_l0a = w_l0a.reinterpret(layout=make_layout(w_l0a_source.shape))
        mem_copy(w_l0a, w_l0a_source)
        q_l0a = self.l0a_recurrent.next_write()
        q_l0a_source = preprocessing.operand_tiles[Q_DECAYED_OPERAND_INDEX]
        q_l0a = q_l0a.reinterpret(layout=make_layout(q_l0a_source.shape))
        mem_copy(q_l0a, q_l0a_source)
        matmul(self.l0c_w, w_l0a, state_l0b, init=False)
        matmul(self.l0c_o, q_l0a, state_l0b, init=True)
        mem_copy(recurrent_state.u_l1.next_write(), self.l0c_w)

    @jit
    def compute_output_and_state_delta(
        self, preprocessing, recurrent_state, scores_and_inverse, out, chunk_idx
    ):
        k_l0b = self.l0b_recurrent.next_write()
        k_l0b_source = preprocessing.operand_tiles[K_RESTORED_OPERAND_INDEX].permute(1, 0)
        k_l0b = k_l0b.reinterpret(layout=make_layout(k_l0b_source.shape))
        mem_copy(k_l0b, k_l0b_source)
        causal_scores_l0a = self.l0a_recurrent.next_write()
        causal_scores_l0a_source = scores_and_inverse.mqk_l1.next_read()
        causal_scores_l0a = causal_scores_l0a.reinterpret(layout=make_layout(causal_scores_l0a_source.shape))
        mem_copy(causal_scores_l0a, causal_scores_l0a_source)
        u_l1 = recurrent_state.u_l1.next_read()
        u_l0a = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((SUPPORTED_HEAD_DIM, PAIR_SIZE)), data_format='nz')
        u_l0a_source = u_l1.permute(1, 0)
        u_l0a = u_l0a[tuple(map(slice, u_l0a_source.shape))]
        mem_copy(u_l0a, u_l0a_source)
        matmul(self.l0c_state, u_l0a, k_l0b, init=True)
        u_l0b = self.l0b_recurrent.next_write()
        u_l0b_source = u_l1.permute(1, 0)
        u_l0b = u_l0b.reinterpret(layout=make_layout(u_l0b_source.shape))
        mem_copy(u_l0b, u_l0b_source)
        matmul(self.l0c_o, causal_scores_l0a, u_l0b, init=False)
        mem_copy(recurrent_state.ub_state_delta, (self.l0c_state).partition(dim=1))
        output_tile = tile_slice(out, (PAIR_SIZE, SUPPORTED_HEAD_DIM), (chunk_idx, 0))
        if const_expr(self.has_tail):
            valid_rows = self.sequence_length - chunk_idx * PAIR_SIZE
            if valid_rows > PAIR_SIZE:
                valid_rows = PAIR_SIZE
            mem_copy(output_tile[:valid_rows, None], self.l0c_o[:valid_rows, None], options=copy_options(l2_cache_ctl=4))
        else:
            mem_copy(output_tile, self.l0c_o, options=copy_options(l2_cache_ctl=4))

    def begin_mmad_raw_l0ab_db_packed64(self, c_tile, *, init_c: bool, unit_flag: int):
        """发起 full64 raw MMAD，显式指定 init/accumulate。"""
        l0a_read = self.raw_l0a_db.next_read()
        l0b_read = self.raw_l0b_pending.pop(0)
        matmul(c_tile, l0a_read, l0b_read, init=init_c, unit_flag=unit_flag)

    def prepare_packed64_identity_l1(self, gm_identity16):
        """构造 packed 64x64 identity。"""
        identity_write = self.packed_identity_l1
        self.zero_fp16_l1(identity_write)
        cube_sync_pipe(PIPE.MTE2)
        for diagonal_tile in range_constexpr(DIAGONAL_BLOCK_COUNT):
            mem_copy(
                tile_slice(identity_write, (16, 16), (diagonal_tile, diagonal_tile)),
                tile_slice(gm_identity16, (16, 16), (0, 0)),
            )
        return self.packed_identity_l1

    def compose_odd_even_lower32_to64_accum_full64(self, scratch, packed_inv):
        """Compose only E32=J1@(N10@J0), preserving baseline FP16/BF16 rounds."""
        self.publish_resident_inverse_bf16_l1(self.resident_inv_l1, self.raw_l0c_main)
        left = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 32)), dtype=dtypes.float16, data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((32, 32)), dtype=dtypes.float16, data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        mem_copy(left, scratch[32:64, 0:32])
        mem_copy(right, packed_inv[0:32, 0:32].permute(1, 0))
        cross = reinterpret(self.raw_l0c_aux, layout=make_layout((32, 32)), data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        matmul(cross, left, right, init=True)
        temporary = reinterpret(self.pair_cross_l1, dtype=dtypes.float16)
        mem_copy(temporary, cross)
        left = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((32, 32)), dtype=dtypes.float16, data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        right = reinterpret(self.l0b_recurrent.next_write(), layout=make_layout((32, 32)), dtype=dtypes.float16, data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        mem_copy(left, packed_inv[32:64, 32:64])
        mem_copy(right, temporary.permute(1, 0))
        matmul(cross, left, right, init=True)
        mem_copy(self.resident_inv_l1[32:64, 0:32], cross)
        mem_copy(packed_inv[32:64, 0:32], cross)

    def _load_beta_to_l0b(self, beta_read, dtype=dtypes.bfloat16):
        destination_2 = self.l0b_recurrent.next_write()
        destination_2_source = beta_read.permute(1, 0)
        destination_2 = destination_2.reinterpret(dtype=dtype, layout=make_layout(destination_2_source.shape))
        mem_copy(destination_2, destination_2_source)
        return destination_2

    def _load_resident_inv_to_l0a(self, source, dtype):
        raw = self.l0a_recurrent.next_write()
        dst = raw.reinterpret(dtype=dtype, layout=make_layout((PAIR_SIZE, PAIR_SIZE)),
                              physical_layout=make_layout((4, 4, 16, 16), stride=raw.physical_layout.stride))
        mem_copy(dst, source)
        return dst

    @jit
    def compute_shared_kkt_and_qkt(self, scores_and_inverse):
        main = reinterpret(scores_and_inverse.l1_score_operands.next_read(),
                           layout=make_layout((64, 512)), data_format="nz",
                           physical_layout=make_layout((32, 4, 16, 16)))
        left0, left1 = self.complete_score_left
        right0, right1, right_cross = self.complete_score_right
        kkt, qkt = self.complete_score_c
        mem_copy(right0, main[0:32, 256:384])
        mem_copy(right1, main[32:64, 384:512])
        mem_copy(right_cross, main[0:32, 384:512])
        mem_copy(left0, main[0:32, 0:128])
        mem_copy(left1, main[32:64, 0:128])
        matmul(kkt[0:32, 0:32], left0, right0, init=True)
        matmul(kkt[0:32, 96:128], left1, right1, init=True)
        matmul(kkt[0:32, 64:96], left1, right_cross, init=True)
        mem_copy(scores_and_inverse.ub_kkt, kkt.partition(dim=1))
        mem_copy(left0, main[0:32, 128:256])
        mem_copy(left1, main[32:64, 128:256])
        matmul(qkt[0:32, 0:32], left0, right0, init=True)
        matmul(qkt[0:32, 96:128], left1, right1, init=True)
        matmul(qkt[0:32, 64:96], left1, right_cross, init=True)
        mem_copy(scores_and_inverse.ub_mqk, qkt.partition(dim=1))

    prepare_chunk_identity_l1 = prepare_packed64_identity_l1

    def compute_kkt_and_qkt(self, scores_and_inverse, shared_references):
        self.compute_shared_kkt_and_qkt(scores_and_inverse)


class GateWeightedScoresAndDiagonalInverse:
    """Construct the three causal score blocks and diagonal inverse tiles."""

    def __init__(self, subblock_idx, preprocessing):
        self.subblock_idx = subblock_idx
        self.ub_negative_kkt = preprocessing.ub_q_norm.view(dtype=dtypes.float32).flatten()[0 : 32 * 64,].reshape((32, 64))
        self.ub_score_complete32 = preprocessing.ub_operand_staging
        self.ub_score_operands_nz = reinterpret(
            preprocessing.ub_operand_staging, layout=make_layout((128, 128)), data_format="nz",
            physical_layout=make_layout((8, 8, 16, 16), stride=(2064, 256, 16, 1)),
        )
        self.l1_score_operands = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((18 * DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=1
        )
        self.ub_kkt = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.ub_mqk = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, PAIR_SIZE)), depth=1
        ).next_write()
        self.ub_negative_kkt_nz = reinterpret(
            preprocessing.ub_recurrent_operands_nz,
            dtype=dtypes.float16,
            layout=make_layout((CHUNK_SIZE, PAIR_SIZE)),
            data_format="nz",
            physical_layout=make_layout(
                ((PAIR_SIZE + 15) // 16, (CHUNK_SIZE + 15) // 16, 16, 16),
                stride=((CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.ub_mqk_nz = reinterpret(
            preprocessing.ub_recurrent_operands_nz,
            layout=make_layout((CHUNK_SIZE, PAIR_SIZE)),
            offset=33 * 16 * 4 * 2,
            data_format="nz",
            physical_layout=make_layout(
                ((PAIR_SIZE + 15) // 16, (CHUNK_SIZE + 15) // 16, 16, 16),
                stride=((CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((PAIR_SIZE, PAIR_SIZE)), depth=1)
        self.ub_diag_inv_nz = RingBuffer(
            MemLoc.UB,
            dtypes.float16,
            make_layout((CHUNK_SIZE, PAIR_SIZE)),
            depth=1,
            physical_layout=make_layout(
                ((PAIR_SIZE + 16 - 1) // 16, (CHUNK_SIZE + 15) // 16, 16, 16),
                stride=((CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
            data_format="nz",
        ).next_write()
        self.ub_inverse_prefix = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 32)))
        self.ub_inverse_indices = reinterpret(
            self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32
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
                for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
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
                self.ub_diag_inv_nz, self.subblock_idx * 2 * self.ub_diag_inv_nz.physical_layout.stride[0] + row * 16,
                packed_inverse, mask_b16, block_stride=16 + self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
            )

    @jit
    def apply_beta_and_mask_kkt(self, preprocessing, matmul_stage):
        with vf(mode="simd"):
            lane_mask, _ = update_mask(PAIR_SIZE, elem_bits=32)
            low, _ = update_mask(PAIR_SIZE, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=lane_mask)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                row_offset = self.subblock_idx * CHUNK_SIZE + row
                strict_lower_mask, _ = update_mask(row_offset, elem_bits=32)
                raw_beta = vload_broadcast(preprocessing.ub_beta_neg, row_offset)
                kkt_value = vmul(vload(self.ub_kkt, row * PAIR_SIZE), raw_beta, mask=lane_mask)
                kkt_value = vselect_raw(kkt_value, zero, cond_mask=strict_lower_mask)
                negative_kkt = kkt_value
                kkt_fp16 = vcast(negative_kkt, dtypes.float16, mask=lane_mask)
                vstore(self.ub_negative_kkt, row * PAIR_SIZE, vcast(kkt_fp16, dtypes.float32, mask=lane_mask), lane_mask)
                packed_kkt = vreinterpret(vpack(vreinterpret_lanes(kkt_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16)
                vstore_strided(
                    self.ub_negative_kkt_nz,
                    row * 16,
                    packed_kkt,
                    low,
                    block_stride=self.ub_negative_kkt_nz.physical_layout.stride[0] // 16,
                )
            vmem_bar("vst_vld")
        copy_destination = matmul_stage.negative_kkt_l1.partition(dim=0, part_id=self.subblock_idx)
        copy_source = self.ub_negative_kkt_nz
        mem_copy(copy_destination, copy_source[: copy_destination.shape[0], : copy_destination.shape[1]])

    @jit
    def mask_and_publish_causal_qkt(self):
        with vf(mode="simd"):
            lane_mask, _ = update_mask(PAIR_SIZE, elem_bits=32)
            low_mask, _ = update_mask(PAIR_SIZE, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=lane_mask)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                row_offset = self.subblock_idx * CHUNK_SIZE + row
                causal_mask, _ = update_mask(row_offset + 1, elem_bits=32)
                value_mask = vselect_raw(vload(self.ub_mqk, row * PAIR_SIZE), zero, cond_mask=causal_mask)
                mqk_value = cast_and_pack_bf16(value_mask, lane_mask)
                vstore_strided(
                    self.ub_mqk_nz, row * 16, mqk_value, low_mask, block_stride=self.ub_mqk_nz.physical_layout.stride[0] // 16,
                )
        copy_destination = self.mqk_l1.next_write().partition(dim=0, part_id=self.subblock_idx)
        copy_source = self.ub_mqk_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    def store_complete32_score(self, value, operand, row, mask):
        stride = self.ub_score_complete32.physical_layout.stride[0]
        vstore_strided(self.ub_score_complete32, operand * 4 * stride + row * 16, value, mask, block_stride=stride // 16)

    @jit
    def publish_pair_scores(self, destination):
        fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format="nz", physical_layout=make_layout((32, 4, 16, 16)))
        for field in range_constexpr(4):
            dst = tile_slice(fast_destination, (64, 128), (0, field)).partition(dim=1, part_id=self.subblock_idx)
            src = tile_slice(self.ub_score_complete32, (64, 64), (0, field))
            mem_copy(dst, src)

    @jit
    def prepare_score_operands(self, prep, q, k, index, count, shared):
        self.prepare_paired_scores(prep, q, k, index, count, 0, False)

    @jit
    def prepare_head_score_operands(self, prep, q, k, length, shared):
        self.prepare_paired_scores(prep, q, k, 0, (length + 63) // 64, length, True)

    @jit
    def prepare_paired_scores(self, prep, q, k, index, count, length, linked: bool):
        for panel in range_constexpr(2):
            self.pack_prepared_panel(prep, prep.ub_q[panel], prep.current_prefix, panel)
            if const_expr(panel == 1):
                self.publish_pair_scores(self.l1_score_operands.next_write())
            if index + 1 < count:
                if const_expr(linked):
                    if const_expr(panel == 0):
                        prep.prefetch_qk_front_geometry(q, k, index + 1, length, True)
                    else:
                        prep.prefetch_qk_back_geometry(q, k, index + 1, length, True)
                elif const_expr(panel == 0):
                    prep.prefetch_qk_front(q, k, index + 1)
                else:
                    prep.prefetch_qk_back(q, k, index + 1)

    @jit
    def pack_prepared_panel(self, prep, q, prefix, panel: int):
        k = prep.ub_k[panel]
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            front = vload(prefix, 16 * 64)
            back = vload(prefix, 48 * 64)
            reference = front if panel == 0 else back
            for row in dsl_range(0, 32, 1, unroll=2):
                token = panel * 32 + row
                offset = token * 64
                raw_query = vload_unpack(q, row * 64, unpack_mode=UnpackMode.B16_TO_B32)
                vstore_pack(prep.current_q[panel], row * 64, raw_query, mask, pack_mode=PackMode.B32_TO_B16)
                query = vcast(raw_query, dtypes.float32, mask=mask)
                key = load_bf16(k, row * 64, mask)
                vstore(prep.ub_k_fp32_cache, offset, key, mask)
                gate = vload(prefix, offset)
                decay = vexp_sub(gate, reference, mask=mask)
                k_left = vmul(key, decay, mask=mask)
                q_left = vmuls(vmul(query, decay, mask=mask), prep.scale, mask=mask)
                self.store_complete32_score(cast_and_pack_bf16(k_left, mask), 0, token, low)
                self.store_complete32_score(cast_and_pack_bf16(q_left, mask), 1, token, low)
                if const_expr(panel == 0):
                    k_front = vmul(key, vexp_sub(front, gate, mask=mask), mask=mask)
                    self.store_complete32_score(cast_and_pack_bf16(k_front, mask), 2, token, low)
                k_back = vmul(key, vexp_sub(back, gate, mask=mask), mask=mask)
                self.store_complete32_score(cast_and_pack_bf16(k_back, mask), 3, token, low)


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
    """Keep one head's state resident while processing every 64-token chunk."""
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
        scores_and_inverse.prepare_score_operands(preprocessing, q, k, 0, chunk_num, shared_references)
        if chunk_num > 1:
            preprocessing.prefetch_gate_and_beta(g, beta, 1)
        preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write())
    for chunk_idx in range(chunk_num):
        preprocessing.acquire_recurrent_operands()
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
        matmul_stage.compose_chunk_inverse64(identity, first_chunk=chunk_idx == 0)
        matmul_stage.compute_u_pre_and_w(preprocessing, recurrent_state)
        if chunk_idx == 0 and head_inputs_prefetched:
            # Inverse and W/U_pre do not read state; publish before W@state/Q@state.
            recurrent_state.complete_initial_state_load()
        matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state)
        if chunk_idx + 1 < chunk_num:
            preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, chunk_idx + 1)
            scores_and_inverse.prepare_score_operands(preprocessing, q, k, chunk_idx + 1, chunk_num, shared_references)
            if chunk_idx + 2 < chunk_num:
                preprocessing.prefetch_gate_and_beta(g, beta, chunk_idx + 2)
        elif next_sequence_length > 0:
            # Current beta, diagonal scratch and old-state snapshot have been consumed.
            # Explicit next geometry never changes the current Cube output geometry.
            preprocessing.load_head(a_log, bias, next_value_head_idx)
            preprocessing.compute_head_norms_and_activations(lower_bound, norm_exchange, block_idx, next_sequence_length)
            scores_and_inverse.prepare_head_score_operands(preprocessing, next_q, next_k, next_sequence_length, shared_references)
            if next_sequence_length > PAIR_SIZE:
                preprocessing.prefetch_gate_and_beta_geometry(next_g, next_beta, 1, next_sequence_length, True)
        matmul_stage.compute_output_and_state_delta(preprocessing, recurrent_state, scores_and_inverse, out, chunk_idx)
        if chunk_idx + 1 == chunk_num and next_sequence_length > 0:
            # The next score packet is ready; its Cube products do not read state.
            # Start them before next operands and the old head's Vec update/store.
            matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
        if chunk_idx + 1 < chunk_num:
            preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write())
        elif next_sequence_length > 0:
            preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write())
            next_head_inputs_prefetched = True
        recurrent_state.update_recurrent_state()
        if chunk_idx + 1 < chunk_num:
            recurrent_state.publish_state_snapshot()
    recurrent_state.store(state_out)
    return next_head_inputs_prefetched


@jit
def run_persistent_flash_kda(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, state_in: Tensor, a_log: Tensor, bias: Tensor, identity: Tensor, norm_exchange: Tensor, out: Tensor, state_out: Tensor, metadata: Tensor, scale: float, lower_bound: float, gate_chunk_size: int):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    core_num = get_block_num()
    qk_head_group_size = v.shape[1] // q.shape[1]
    preprocessing = PreparedSequenceInputs(subblock_idx)
    preprocessing.gate_chunk_size = gate_chunk_size
    preprocessing.scale = scale
    preprocessing.lower_bound = lower_bound
    recurrent_state = RecurrentStateUpdate(subblock_idx)
    matmul_stage = ChunkMatmul()
    scores_and_inverse = GateWeightedScoresAndDiagonalInverse(subblock_idx, preprocessing)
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
                head_inputs_prefetched = run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, False, True, head_inputs_prefetched, next_sequence_q, next_sequence_k, next_sequence_v, next_sequence_g, next_sequence_beta, next_value_head_idx, next_sequence_length)
            else:
                head_inputs_prefetched = run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, True, True, head_inputs_prefetched, next_sequence_q, next_sequence_k, next_sequence_v, next_sequence_g, next_sequence_beta, next_value_head_idx, next_sequence_length)
            task = next_task
    cube_sync_all()
    vec_sync_all()
