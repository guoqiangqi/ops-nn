'Persistent sequence scheduling with resident FP32 recurrent state for FlashKDA inference.'
__all__ = []
import os
from functools import lru_cache
from typing import Optional, Tuple
import cannbotdsl
from cannbotdsl import ProfileSpec, make_layout, PIPE, MemLoc, Tensor, aot, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import PackMode, UnpackMode, update_mask, vadd, vadds, varange, vbitwise_and, vcast, vdiv, vdups, veq, vexp, vexp_sub, vgather, vload, vload_broadcast, vload_unpack, vmadd, vmem_bar, vmul, vmuls, vpack, vreduce_sum, vreinterpret, vreinterpret_lanes, vshl, vsqrt, vstore, vstore_first, vstore_pack, vstore_strided
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.sync import cube_fill_l1_zero, cube_sync_all, cube_sync_pipe, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vec_sync_notify, vec_sync_wait
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import reinterpret, tile_slice
import torch
from .flash_kda_dev_metadata import ABI_VERSION, HEADER_ABI_VERSION, HEADER_BATCH, HEADER_CHUNK_TASK_NUM, HEADER_CORE_NUM, HEADER_MAGIC, HEADER_STATUS, HEADER_TEMPLATE, HEADER_WORDS, MAGIC, MAX_AIC_CORES, STATUS_OK, TEMPLATE_PERSISTENT, CHUNK_TASK_BATCH, CHUNK_TASK_LENGTH, CHUNK_TASK_NEXT, CHUNK_TASK_STORAGE_BATCH, CHUNK_TASK_TOKEN_START, CHUNK_TASK_VALUE_HEAD, CHUNK_TASK_WORDS
from .flash_kda_dev_metadata import (
    PERSISTENT_GROUP_WORDS, PERSISTENT_MQK, PERSISTENT_ONE_STATE,
    PERSISTENT_PLAN_OFFSET, PERSISTENT_TWO_STATES, PERSISTENT_VALUE_SLICED, PERSISTENT_WAVES, WORKSPACE_SLOTS,
)
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
CHUNK_SIZE = 64
HALF_CHUNK_SIZE = CHUNK_SIZE // 2
SUPPORTED_HEAD_DIM = 128
D_HALF = SUPPORTED_HEAD_DIM // 2
Q_DECAYED_OPERAND_INDEX = 0
K_RESTORED_OPERAND_INDEX = 1
K_DECAYED_BETA_OPERAND_INDEX = 2
V_BETA_OPERAND_INDEX = 3
DIAGONAL_BLOCK_SIZE = 16
DIAGONAL_BLOCK_COUNT = CHUNK_SIZE // DIAGONAL_BLOCK_SIZE
FRACTAL_ELEMENTS = DIAGONAL_BLOCK_SIZE * DIAGONAL_BLOCK_SIZE
INTERLEAVED_HEADS_PER_CORE = 3
compile_cache = getattr(aot, 'compile_cache', lru_cache(maxsize=1))

def cast_and_pack_bf16(value, lane_mask):
    value_bf16 = vcast(value, dtypes.bfloat16, mask=lane_mask)
    packed_value = vpack(vreinterpret_lanes(value_bf16, dtypes.uint32), dtypes.uint16)
    return vreinterpret(packed_value, dtypes.bfloat16)

@jit
def load_sequence_tile(dst, src, tile_idx, column_idx, sequence_length, has_tail):
    """Load one ND tile; explicitly zero invalid rows of a partial sequence."""
    rows, cols = dst.shape
    source_tile = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    if const_expr(has_tail):
        first_row = tile_idx * rows
        if first_row + rows <= sequence_length:
            mem_copy(dst, source_tile)
        else:
            with vf(mode='simd'):
                for offset in range(0, rows * cols, D_HALF):
                    lane_mask, _ = update_mask(rows * cols - offset, elem_bits=32)
                    zero_fp32 = vdups(0.0, dtypes.float32, mask=lane_mask)
                    zero_bf16 = vcast(zero_fp32, dtypes.bfloat16, mask=lane_mask)
                    vstore_pack(dst, offset, zero_bf16, lane_mask, pack_mode=PackMode.B32_TO_B16)
                vmem_bar('vst_vld')
            if first_row < sequence_length:
                valid_rows = sequence_length - first_row
                mem_copy(dst[:valid_rows, None], source_tile[:valid_rows, None])
    else:
        mem_copy(dst, source_tile)

@jit
def load_prepared_fp32_tile(dst, src, tile_idx, column_idx, sequence_length, has_tail):
    rows, cols = dst.shape
    source = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    if const_expr(has_tail):
        first = tile_idx * rows
        if first + rows <= sequence_length:
            mem_copy(dst, source)
        else:
            with vf(mode='simd'):
                for offset in range(0, rows * cols, 64):
                    mask, _ = update_mask(rows * cols - offset, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=mask)
                    vstore(dst, offset, zero, mask)
                vmem_bar('vst_vld')
            if first < sequence_length:
                valid = sequence_length - first
                mem_copy(dst[:valid, None], source[:valid, None])
    else:
        mem_copy(dst, source)


class L2NormAndActivate:
    """Exchange Q/K L2 norms, activate gate/beta, and publish recurrent operands."""

    def __init__(self, subblock_idx, fused_pack=False, interleaved=False, gate_slots=None,
                 weight_only=False, split_scores=False, qk_slots=1):
        self.subblock_idx = subblock_idx
        self.fused_pack = fused_pack
        self.interleaved = interleaved
        self.weight_only = weight_only
        self.qk_slots = qk_slots
        assert qk_slots in (1, 2)
        if qk_slots == 2:
            assert fused_pack and interleaved and not split_scores and not weight_only
            self.ub_q_whole = RingBuffer(MemLoc.UB, dtypes.bfloat16,
                                         make_layout((CHUNK_SIZE, D_HALF)), depth=2)
            self.ub_k_whole = RingBuffer(MemLoc.UB, dtypes.bfloat16,
                                         make_layout((CHUNK_SIZE, D_HALF)), depth=2)
        else:
            self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, D_HALF))) for _ in range(2)]
            self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, D_HALF))) for _ in range(2)]
        if gate_slots is None:
            gate_slots = 1 if interleaved else 2
        self.gate_prefix_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)), depth=gate_slots)
        self.ub_v_raw = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)))
        self.ub_beta_raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)))
        if not fused_pack:
            self.ub_q_norm = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)))
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE,)))
        self.ub_beta_neg = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE,)))
        # Shared references use eight Q/K left tiles and six K transpose tiles.
        if split_scores:
            assert fused_pack and interleaved and not weight_only
        score_tiles = 8 if split_scores else (14 if interleaved else 18)
        self.ub_operand_staging = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((score_tiles * 16, D_HALF)), depth=1,
            physical_layout=make_layout((D_HALF // 16, score_tiles, 16, 16),
                                        stride=(score_tiles * 256 + 16, 256, 16, 1)),
            data_format='nz').next_write()
        self.ub_recurrent_operands_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((4 * CHUNK_SIZE, D_HALF)), depth=1, physical_layout=make_layout(((D_HALF + 15) // 16, (4 * CHUNK_SIZE + 15) // 16, 16, 16), stride=((4 * CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz').next_write()
        recurrent_rows = CHUNK_SIZE if weight_only else 4 * CHUNK_SIZE
        self.l1_recurrent_operands = RingBuffer(MemLoc.L1, dtypes.bfloat16,
                                               make_layout((recurrent_rows, SUPPORTED_HEAD_DIM)),
                                               depth=1 if weight_only else 2)
        self.operand_tiles = None
        self.scale = None
        self.lower_bound = None
        if not fused_pack:
            self.ub_k_fp32_cache = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)))

    @jit
    def load_head(self, a_log, dt_bias, value_head_idx):
        pass

    @jit
    def load_chunk_inputs(self, q, k, v, g, beta, chunk_idx, raw_value, first_chunk=None):
        vec_sync_wait(PIPE.V, PIPE.MTE2, 6)
        if const_expr(first_chunk is None):
            first_chunk = chunk_idx == 0
        if first_chunk:
            self.prefetch_qk_front(q, k, chunk_idx)
            self.prefetch_qk_back(q, k, chunk_idx)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 6)
        if first_chunk:
            self.prefetch_gate_and_beta(g, beta, chunk_idx)
        if const_expr(self.interleaved and v.shape[1] == D_HALF):
            # Publish one complete recurrent operand packet. Both AIVs load
            # V64; Cube consumes its first 64 columns for a value slice.
            load_sequence_tile(raw_value, v, chunk_idx, 0, self.sequence_length, self.has_tail)
        else:
            load_sequence_tile(raw_value, v, chunk_idx, self.subblock_idx, self.sequence_length, self.has_tail)

    def prefetch_qk_front(self, q, k, chunk_idx):
        if const_expr(self.qk_slots == 2):
            load_sequence_tile(self.ub_q_whole.next_write(), q, chunk_idx,
                               self.subblock_idx, self.sequence_length, self.has_tail)
            load_sequence_tile(self.ub_k_whole.next_write(), k, chunk_idx,
                               self.subblock_idx, self.sequence_length, self.has_tail)
        else:
            load_sequence_tile(self.ub_q[0], q, chunk_idx * 2, self.subblock_idx, self.sequence_length, self.has_tail)
            load_sequence_tile(self.ub_k[0], k, chunk_idx * 2, self.subblock_idx, self.sequence_length, self.has_tail)

    def prefetch_qk_back(self, q, k, chunk_idx):
        if const_expr(self.qk_slots == 1):
            load_sequence_tile(self.ub_q[1], q, chunk_idx * 2 + 1, self.subblock_idx, self.sequence_length, self.has_tail)
            load_sequence_tile(self.ub_k[1], k, chunk_idx * 2 + 1, self.subblock_idx, self.sequence_length, self.has_tail)

    def score_q(self, panel):
        if const_expr(self.qk_slots == 2):
            return self.active_q[panel]
        return self.ub_q[panel]

    def score_k(self, panel):
        if const_expr(self.qk_slots == 2):
            return self.active_k[panel]
        return self.ub_k[panel]

    @jit
    def compute_norms_and_activations(self, bound, exchange, block_idx, chunk_idx):
        vec_sync_wait(PIPE.MTE2, PIPE.V, 6)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        valid_rows = CHUNK_SIZE
        if const_expr(self.has_tail):
            valid_rows = self.sequence_length - chunk_idx * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
        current_gate = self.gate_prefix_ub.next_read()
        with vf(mode='simd'):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            if const_expr(self.has_tail):
                if valid_rows < CHUNK_SIZE:
                    last = vload(current_gate, (valid_rows - 1) * D_HALF)
                    for row in dsl_range(valid_rows, CHUNK_SIZE, 1, unroll=2):
                        vstore(current_gate, row * D_HALF, last, mask)
            beta = vload(self.ub_beta_raw, 0)
            if const_expr(self.has_tail):
                valid, _ = update_mask(valid_rows, elem_bits=32)
                beta = vselect_raw(beta, vdups(0.0, dtypes.float32, mask=mask), cond_mask=valid)
            vstore(self.ub_beta, 0, beta, mask)
            vstore(self.ub_beta_neg, 0, vmuls(beta, -1.0, mask=mask), mask)
            vmem_bar('vst_vld')

        return current_gate

    @jit
    def prepare_recurrent_operands(self, scale, chunk_decay, current_gate, raw_value):
        value_half = raw_value.shape[1]
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            value_mask, _ = update_mask(value_half, elem_bits=32)
            value_store_mask, _ = update_mask(value_half, elem_bits=16)
            last_gate_cumsum = vload(current_gate, (CHUNK_SIZE - 1) * D_HALF)
            vstore(chunk_decay, 0, vexp(last_gate_cumsum, mask=lane_mask), lane_mask)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=2):
                element_offset = row * D_HALF
                gate_prefix_sum = vload(current_gate, element_offset)
                decay_scale = vexp(gate_prefix_sum, mask=lane_mask)
                restore_scale = vexp_sub(last_gate_cumsum, gate_prefix_sum, mask=lane_mask)
                q_value = vcast(vload_unpack(self.ub_q_norm, element_offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=lane_mask)
                k_value = vload(self.ub_k_fp32_cache, element_offset)
                v_value = vcast(vload_unpack(raw_value, row * value_half, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=value_mask)
                raw_beta = vload_broadcast(self.ub_beta, row)
                negative_beta = vload_broadcast(self.ub_beta_neg, row)
                operand_values = (vmuls(vmul(q_value, decay_scale, mask=lane_mask), scale, mask=lane_mask), vmul(k_value, restore_scale, mask=lane_mask), vmul(vmul(k_value, decay_scale, mask=lane_mask), negative_beta, mask=lane_mask), vmul(v_value, raw_beta, mask=value_mask))
                for operand_idx in (0, 1, 2, 3):
                    mask = value_mask if operand_idx == V_BETA_OPERAND_INDEX else lane_mask
                    store_mask = value_store_mask if operand_idx == V_BETA_OPERAND_INDEX else low_mask
                    self.store_recurrent_operand(operand_values[operand_idx], operand_idx, row, mask, store_mask)
        self.publish_recurrent_operands(value_half)

    def store_recurrent_operand(self, value, operand_idx, row, mask, store_mask):
        packed = cast_and_pack_bf16(value, mask)
        vstore_strided(self.ub_recurrent_operands_nz, (operand_idx * CHUNK_SIZE + row) * 16,
                       packed, store_mask, block_stride=self.ub_recurrent_operands_nz.physical_layout.stride[0] // 16)

    def pack_recurrent_row(self, row, q_value, k_value, gate, last_gate, mask, store_mask):
        decay = vexp(gate, mask=mask)
        q_decayed = vmuls(vmul(q_value, decay, mask=mask), self.scale, mask=mask)
        self.store_recurrent_operand(q_decayed, Q_DECAYED_OPERAND_INDEX, row, mask, store_mask)
        restore = vexp_sub(last_gate, gate, mask=mask)
        self.store_recurrent_operand(vmul(k_value, restore, mask=mask), K_RESTORED_OPERAND_INDEX,
                                     row, mask, store_mask)
        negative_beta = vload_broadcast(self.ub_beta_neg, row)
        k_beta = vmul(vmul(k_value, decay, mask=mask), negative_beta, mask=mask)
        self.store_recurrent_operand(k_beta, K_DECAYED_BETA_OPERAND_INDEX, row, mask, store_mask)

    @jit
    def prepare_value_operands(self):
        # Give Cube the score packet before the V times beta operand is ready.
        with vf(mode='simd'):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            store_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                value = vcast(vload_unpack(self.ub_v_raw, row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
                              dtypes.float32, mask=mask)
                beta = vload_broadcast(self.ub_beta, row)
                self.store_recurrent_operand(vmul(value, beta, mask=mask), V_BETA_OPERAND_INDEX,
                                             row, mask, store_mask)
        self.publish_recurrent_operands(D_HALF)

    def publish_recurrent_operands(self, value_half):
        packed = self.l1_recurrent_operands.next_write()
        copy_source = self.ub_recurrent_operands_nz
        if const_expr(self.weight_only):
            copy_destination = packed.partition(dim=1, part_id=self.subblock_idx)
            mem_copy(copy_destination, tile_slice(copy_source, (CHUNK_SIZE, D_HALF),
                                                 (K_DECAYED_BETA_OPERAND_INDEX, 0)))
        elif const_expr(value_half == D_HALF):
            copy_destination = packed.partition(dim=1, part_id=self.subblock_idx)
            mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])
        else:
            value_row = V_BETA_OPERAND_INDEX * CHUNK_SIZE
            operands = packed[:value_row, None].partition(dim=1, part_id=self.subblock_idx)
            mem_copy(operands, copy_source[:value_row, None])
            value = packed[value_row:4 * CHUNK_SIZE, :2 * value_half].partition(dim=1, part_id=self.subblock_idx)
            mem_copy(value, copy_source[value_row:4 * CHUNK_SIZE, :value_half])

    def acquire_recurrent_operands(self, value_width):
        operands_l1_read = self.l1_recurrent_operands.next_read()
        if const_expr(self.weight_only):
            self.operand_tiles = [None, None, operands_l1_read, None]
        else:
            self.operand_tiles = [tile_slice(operands_l1_read, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (operand_idx, 0)) for operand_idx in range(4)]
            if value_width != SUPPORTED_HEAD_DIM:
                self.operand_tiles[V_BETA_OPERAND_INDEX] = self.operand_tiles[V_BETA_OPERAND_INDEX][None, :value_width]

    @jit
    def prefetch_gate_and_beta(self, g, beta, chunk_idx):
        load_prepared_fp32_tile(self.gate_prefix_ub.next_write(), g, chunk_idx, self.subblock_idx, self.sequence_length, self.has_tail)
        load_prepared_fp32_tile(self.ub_beta_raw, beta, chunk_idx, 0, self.sequence_length, self.has_tail)
        vec_sync_notify(PIPE.MTE2, PIPE.V, 3)

class RecurrentStateUpdate:
    """Retain FP32 state in UB and publish BF16 snapshots for Cube products."""

    def __init__(self, subblock_idx, score_staging=None, resident_heads=INTERLEAVED_HEADS_PER_CORE):
        self.subblock_idx = subblock_idx
        self.interleaved = score_staging is not None
        state_rows = (resident_heads if self.interleaved else 1) * SUPPORTED_HEAD_DIM
        self.ub_state_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((state_rows, D_HALF)))
        delta = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, D_HALF)), depth=1)
        self.ub_state_delta = delta if self.interleaved else delta.next_write()
        state_blocks = SUPPORTED_HEAD_DIM // DIAGONAL_BLOCK_SIZE
        nz_layout = make_layout((SUPPORTED_HEAD_DIM, D_HALF))
        physical = make_layout((D_HALF // DIAGONAL_BLOCK_SIZE, state_blocks, 16, 16),
                               stride=(state_blocks * 256 + 16, 256, 16, 1))
        if self.interleaved:
            # The VEC update starts after MTE3 reads the score packet.
            self.ub_state_nz = reinterpret(score_staging, layout=nz_layout, data_format='nz',
                                           physical_layout=physical)
        else:
            self.ub_state_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, nz_layout, depth=1,
                                          physical_layout=physical, data_format='nz').next_write()
        state_slots = resident_heads if self.interleaved else 2
        self.state_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)), depth=state_slots)
        self.gamma_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((D_HALF,)),
                                   depth=4 if self.interleaved else 2)
        self.u_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=1)

    def state_rows(self, bank):
        if self.interleaved:
            return tile_slice(self.ub_state_fp32, (SUPPORTED_HEAD_DIM, D_HALF), (bank, 0))
        return self.ub_state_fp32

    def snapshot_buffer(self, value_width):
        snapshot = self.ub_state_nz
        if value_width != SUPPORTED_HEAD_DIM:
            state_blocks = value_width // DIAGONAL_BLOCK_SIZE
            snapshot = reinterpret(
                snapshot, layout=make_layout((value_width, D_HALF)), data_format='nz',
                physical_layout=make_layout((D_HALF // DIAGONAL_BLOCK_SIZE, state_blocks, 16, 16),
                                            stride=(state_blocks * 256 + 16, 256, 16, 1)))
        return snapshot

    def load(self, gm_state_rows, value_width, state_nz, bank=0):
        rows = self.state_rows(bank)
        mem_copy(rows[:value_width, None], tile_slice(gm_state_rows, (value_width, D_HALF), (0, self.subblock_idx)))
        vec_sync_notify(PIPE.MTE2, PIPE.V, 7)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 7)
        self.cast_state_snapshot_to_bf16_nz(rows, state_nz, value_width)
        self.publish_state_snapshot(state_nz, value_width)

    @jit
    def cast_state_snapshot_to_bf16_nz(self, rows, state_nz, value_width):
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, value_width, 1, unroll=4):
                state_bf16 = cast_and_pack_bf16(vload(rows, row * D_HALF), lane_mask)
                vstore_strided(state_nz, row * 16, state_bf16, low_mask, block_stride=state_nz.physical_layout.stride[0] // 16)

    def publish_state_snapshot(self, state_nz, value_width):
        snapshot = self.state_l1.next_write()
        if value_width != SUPPORTED_HEAD_DIM:
            snapshot = reinterpret(snapshot, layout=make_layout((value_width, SUPPORTED_HEAD_DIM)), data_format='nz')
        mem_copy(snapshot.partition(dim=1, part_id=self.subblock_idx), state_nz)

    @jit
    def update_recurrent_state(self, state_nz, value_width, bank=0):
        rows = self.state_rows(bank)
        if const_expr(self.interleaved):
            delta = self.ub_state_delta.next_read()
        else:
            delta = self.ub_state_delta
        chunk_decay = self.gamma_ub.next_read()
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            gamma_c = vload(chunk_decay, 0)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, value_width, 1, unroll=4):
                state_value = vload(rows, row * D_HALF)
                state_delta = vload(delta, row * D_HALF)
                state_next = vmadd(state_value, gamma_c, state_delta, mask=lane_mask)
                vstore(rows, row * D_HALF, state_next, lane_mask)
                state_bf16 = cast_and_pack_bf16(state_next, lane_mask)
                vstore_strided(state_nz, row * 16, state_bf16, low_mask, block_stride=state_nz.physical_layout.stride[0] // 16)

    def store(self, gm_state_rows, value_width, bank=0):
        vec_sync_notify(PIPE.V, PIPE.MTE3, 7)
        vec_sync_wait(PIPE.V, PIPE.MTE3, 7)
        rows = self.state_rows(bank)
        mem_copy(tile_slice(gm_state_rows, (value_width, D_HALF), (0, self.subblock_idx)), rows[:value_width, None])

class ChunkMatmul:
    """Compute chunk scores, compose the resident inverse, and update output/state products."""

    def __init__(self):
        self.tile_inv_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.packed_inv64_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.inverse_product_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.negative_kkt_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.packed_identity_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.zero_l1 = Buffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)))
        self.resident_inv_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.l0a_recurrent = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.l0b_recurrent = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, CHUNK_SIZE)), depth=2)
        self.l0b_state = Buffer(MemLoc.L0B, dtypes.bfloat16, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)))
        self.l0c_state = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)), depth=1).next_write()
        self.l0c_o = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=1).next_write()
        self.l0c_w = reinterpret(self.l0c_state, layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), data_format='nz')
        self.l0a_scores = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.raw_l0a_db = RingBuffer(MemLoc.L0A, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.raw_l0c_main = reinterpret(self.l0c_state, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz')
        self.raw_l0c_aux = reinterpret(self.l0c_o, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz')
        self.l0c_kkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.l0c_qkt = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.w_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=1)
        self.raw_l0b_pending = []
        self.raw_operand_layout = make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        l0b_cache_0 = self.l0b_recurrent.next_write()
        l0b_cache_1 = self.l0b_recurrent.next_write()
        l0b_cache_2 = self.l0b_state
        # Shared-reference scores need two right panels. Keep both in the
        # recurrent operand slots so the state projection retains its own L0B.
        self.score_panel_l0b = (
            reinterpret(l0b_cache_0, layout=make_layout((HALF_CHUNK_SIZE, SUPPORTED_HEAD_DIM)), data_format='nz'),
            reinterpret(l0b_cache_1, layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), data_format='nz'),
        )
        k_transpose_panels = []
        panel_layout = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
        for slot, panel in panel_layout:
            operand = reinterpret((l0b_cache_0, l0b_cache_1, l0b_cache_2)[slot], layout=make_layout((DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), offset=panel * DIAGONAL_BLOCK_SIZE * SUPPORTED_HEAD_DIM * 2, data_format='nz')
            k_transpose_panels.append(operand)
        self.k_transpose_l0b_cache = tuple(k_transpose_panels)
        fallback_panels = []
        fallback_layout = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1))
        for slot, panel in fallback_layout:
            operand = reinterpret((l0b_cache_0, l0b_cache_1, l0b_cache_2)[slot], layout=make_layout((DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), offset=panel * DIAGONAL_BLOCK_SIZE * SUPPORTED_HEAD_DIM * 2, data_format='nz')
            fallback_panels.append(operand)
        self.k_transpose_l0b_fallback_cache = tuple(fallback_panels)
        self.pair_cross_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 32)))

    @staticmethod
    def l0_matrix_block_offset_elems(row_block: int, col_block: int):
        return (row_block * DIAGONAL_BLOCK_COUNT + col_block) * FRACTAL_ELEMENTS

    @staticmethod
    def c64_diag_nz_offset_elems(diag_block: int):
        return diag_block * (DIAGONAL_BLOCK_COUNT + 1) * FRACTAL_ELEMENTS

    @staticmethod
    def zero_fp16_l1(l1):
        cube_fill_l1_zero(l1, repeat=256, blk_num=1, dst_gap=0)

    @staticmethod
    def publish_inverse_product_fp16_l1(dst_ring_buffer, c_tile):
        mem_copy(dst_ring_buffer, c_tile, options=copy_options(unit_flag=3))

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
        self.raw_l0b_pending.append(reinterpret(right, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format="nz"))
        # A1 keeps its zero background between chunks of the same head.
        self._initialize_inverse_l0a_background(left, first_chunk)
        for block in range_constexpr(DIAGONAL_BLOCK_COUNT):
            source = tile_slice(diagonal, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (block, block))
            target = reinterpret(left, layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(block, block) * 2, physical_layout=make_layout(((DIAGONAL_BLOCK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=left.physical_layout.stride))
            mem_copy(target, source)
        mem_copy(reinterpret(right, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format="nz"), (identity).permute(1, 0))
        # Keep the full64 second composition, including exact zero off-diagonals.
        # Persistent consumes the entire resident inverse, unlike staged pair-W/U.
        right_full = self._pair_inverse_compact_view(right, 64, 64)
        for pair in range_constexpr(2):
            mem_copy(self._pair_inverse_fractal_block(right_full, pair * 2, pair * 2 + 1), tile_slice(power, (16, 16), (pair, pair)).permute(1, 0))
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_main, init_c=True, unit_flag=3)
        # The BF16 resident publication below consumes the same completion last.
        mem_copy(self.packed_inv64_l1, self.raw_l0c_main, options=copy_options(unit_flag=2))
        self.compose_odd_even_lower32_to64_accum_full64(negative, self.packed_inv64_l1)

    def compute_kkt_and_qkt(self, scores_and_inverse, shared_references):
        if const_expr(shared_references):
            if const_expr(scores_and_inverse.interleaved):
                self.compute_shared_kkt_and_qkt_wide(scores_and_inverse)
            else:
                self.compute_shared_kkt_and_qkt(scores_and_inverse)
        else:
            self.compute_original_kkt_and_qkt(scores_and_inverse)

    def compute_weight(self, inverse_l0a, k_beta):
        k_beta_l0b = self._load_beta_to_l0b(k_beta)
        matmul(self.l0c_o, inverse_l0a, k_beta_l0b, init=True)

    def compute_u_pre(self, inverse_l0a, v_beta, value_width):
        v_beta_l0b = self._load_beta_to_l0b(v_beta)
        u_pre = self.l0c_w if value_width == SUPPORTED_HEAD_DIM else self.l0c_w[None, :value_width]
        matmul(u_pre, inverse_l0a, v_beta_l0b, init=True)

    def compute_u_pre_and_w(self, preprocessing, value_width):
        inverse_l0a = self.load_inverse_to_l0a(self.resident_inv_l1)
        self.compute_weight(inverse_l0a, preprocessing.operand_tiles[K_DECAYED_BETA_OPERAND_INDEX])
        mem_copy(self.w_l1.next_write(), self.l0c_o)
        self.compute_u_pre(inverse_l0a, preprocessing.operand_tiles[V_BETA_OPERAND_INDEX], value_width)

    def compute_w_state_and_q_state(self, preprocessing, recurrent_state, value_width):
        state_l0b = self.l0b_state
        state_l0b_source = recurrent_state.state_l1.next_read()
        if value_width != SUPPORTED_HEAD_DIM:
            state_l0b_source = reinterpret(state_l0b_source, layout=make_layout((value_width, SUPPORTED_HEAD_DIM)), data_format='nz')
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
        u = self.l0c_w if value_width == SUPPORTED_HEAD_DIM else self.l0c_w[None, :value_width]
        output = self.l0c_o if value_width == SUPPORTED_HEAD_DIM else self.l0c_o[None, :value_width]
        matmul(u, w_l0a, state_l0b, init=False)
        matmul(output, q_l0a, state_l0b, init=True)
        mem_copy(recurrent_state.u_l1.next_write()[None, :value_width], u)

    @jit
    def compute_output_and_state_delta(self, preprocessing, recurrent_state, mqk_l1, out, chunk_idx, value_width):
        k_l0b = self.l0b_recurrent.next_write()
        k_l0b_source = preprocessing.operand_tiles[K_RESTORED_OPERAND_INDEX].permute(1, 0)
        k_l0b = k_l0b.reinterpret(layout=make_layout(k_l0b_source.shape))
        mem_copy(k_l0b, k_l0b_source)
        causal_scores_l0a = self.l0a_recurrent.next_write()
        causal_scores_l0a_source = mqk_l1.next_read()
        causal_scores_l0a = causal_scores_l0a.reinterpret(layout=make_layout(causal_scores_l0a_source.shape))
        mem_copy(causal_scores_l0a, causal_scores_l0a_source)
        u_l1 = recurrent_state.u_l1.next_read()[None, :value_width]
        u_l0a = reinterpret(self.l0a_recurrent.next_write(), layout=make_layout((value_width, CHUNK_SIZE)), data_format='nz')
        u_l0a_source = u_l1.permute(1, 0)
        u_l0a = u_l0a[tuple(map(slice, u_l0a_source.shape))]
        mem_copy(u_l0a, u_l0a_source)
        state_delta = self.l0c_state
        if const_expr(value_width != SUPPORTED_HEAD_DIM):
            state_delta = reinterpret(state_delta, layout=make_layout((value_width, SUPPORTED_HEAD_DIM)), data_format='nz')
        matmul(state_delta, u_l0a, k_l0b, init=True)
        u_l0b = self.l0b_recurrent.next_write()
        u_l0b_source = u_l1.permute(1, 0)
        u_l0b = u_l0b.reinterpret(layout=make_layout(u_l0b_source.shape))
        mem_copy(u_l0b, u_l0b_source)
        output = self.l0c_o if value_width == SUPPORTED_HEAD_DIM else self.l0c_o[None, :value_width]
        matmul(output, causal_scores_l0a, u_l0b, init=False)
        if const_expr(recurrent_state.interleaved):
            delta = recurrent_state.ub_state_delta.next_write()[:value_width, None]
        else:
            delta = recurrent_state.ub_state_delta[:value_width, None]
        mem_copy(delta, state_delta.partition(dim=1))
        output_tile = tile_slice(out, (CHUNK_SIZE, value_width), (chunk_idx, 0))
        if const_expr(self.has_tail):
            valid_rows = self.sequence_length - chunk_idx * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
            mem_copy(output_tile[:valid_rows, None], output[:valid_rows, None], options=copy_options(l2_cache_ctl=4))
        else:
            mem_copy(output_tile, output, options=copy_options(l2_cache_ctl=4))

    def c64_odd_even_pair_dst_gap_fractals(self):
        return self.c64_diag_nz_offset_elems(2) // FRACTAL_ELEMENTS - 1

    def zero_packed64_l0_operands(self, l0a_slot, l0b_slot):
        mem_copy(l0a_slot, self.zero_l1)
        mem_copy(l0b_slot, self.zero_l1)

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
            mem_copy(tile_slice(identity_write, (16, 16), (diagonal_tile, diagonal_tile)), tile_slice(gm_identity16, (16, 16), (0, 0)))
        return self.packed_identity_l1

    def issue_odd_lower_even_inv_full64(self, scratch, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.l0b_recurrent.next_write().reinterpret(layout=self.raw_operand_layout, dtype=dtypes.float16, data_format='nz')
        self.raw_l0b_pending.append(reinterpret(l0b_write, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz'))
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        self._load_packed16_pair_to_full64_l0a_with_gap(scratch, l0a_write, src0_row_block=1, src0_col_block=0, src1_row_block=3, src1_col_block=2, dst_offset_elems=DIAGONAL_BLOCK_COUNT * FRACTAL_ELEMENTS, dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals())
        self._load_packed16_pair_to_full64_l0b_trans_with_gap(packed_inv, l0b_write, dst_offset_elems=self.c64_diag_nz_offset_elems(0), dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals())

    def issue_odd32_lower_even32_inv_full64(self, scratch, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.l0b_recurrent.next_write().reinterpret(layout=self.raw_operand_layout, dtype=dtypes.float16, data_format='nz')
        self.raw_l0b_pending.append(reinterpret(l0b_write, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz'))
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        mem_copy(l0a_write, scratch)
        self._load_packed32_block_to_full64_l0b(packed_inv, l0b_write, src_row=0, src_col=0, dst_row=0, dst_col=0, transpose=True)

    def prepare_odd32_inv_odd32_tmp_full64(self, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.l0b_recurrent.next_write().reinterpret(layout=self.raw_operand_layout, dtype=dtypes.float16, data_format='nz')
        self.raw_l0b_pending.append(reinterpret(l0b_write, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz'))
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        mem_copy(l0a_write, packed_inv)
        return l0b_write

    def complete_odd32_inv_odd32_tmp_full64(self, tmp64, l0b_write):
        self._load_packed32_block_to_full64_l0b(tmp64, l0b_write, src_row=HALF_CHUNK_SIZE, src_col=0, dst_row=HALF_CHUNK_SIZE, dst_col=0, transpose=True)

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

    def _load_beta_to_l0b(self, beta_read):
        destination_2 = self.l0b_recurrent.next_write()
        destination_2_source = beta_read.permute(1, 0)
        destination_2 = destination_2.reinterpret(layout=make_layout(destination_2_source.shape))
        mem_copy(destination_2, destination_2_source)
        return destination_2

    def _raw_l0b_block(self, l0b_slot, row_block: int, col_block: int):
        return reinterpret(l0b_slot, layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(row_block, col_block) * 2, physical_layout=make_layout(((DIAGONAL_BLOCK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0b_slot.physical_layout.stride))

    def _load_l1_block_to_l0b_block(self, l1_matrix, l0b_slot, row_block: int, col_block: int):
        """把一个 packed L1 16x16 fractal 转置装入 full64 L0B 的指定块位置。"""
        l0_tile = self._raw_l0b_block(l0b_slot, row_block, col_block)
        l1_tile = tile_slice(l1_matrix, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (row_block, col_block))
        mem_copy(l0_tile, l1_tile.permute(1, 0))

    def _load_packed32_block_to_full64_l0b(self, l1_matrix, l0b_slot, *, src_row: int, src_col: int, dst_row: int, dst_col: int, src_packed_size: int=CHUNK_SIZE, transpose: bool=True):
        for row_offset in (0, DIAGONAL_BLOCK_SIZE):
            l1_offset = src_col // DIAGONAL_BLOCK_SIZE * src_packed_size * DIAGONAL_BLOCK_SIZE
            l1_offset += (src_row + row_offset) * DIAGONAL_BLOCK_SIZE + src_col % DIAGONAL_BLOCK_SIZE
            l0_offset = self.l0_matrix_block_offset_elems((dst_row + row_offset) // DIAGONAL_BLOCK_SIZE, dst_col // DIAGONAL_BLOCK_SIZE)
            l1_tile = reinterpret(l1_matrix, layout=make_layout((DIAGONAL_BLOCK_SIZE, HALF_CHUNK_SIZE)), offset=l1_offset * 2, physical_layout=make_layout(((HALF_CHUNK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=l1_matrix.physical_layout.stride))
            if const_expr(transpose):
                mem_copy(reinterpret(l0b_slot, layout=make_layout((HALF_CHUNK_SIZE, DIAGONAL_BLOCK_SIZE)), offset=l0_offset * 2, data_format='nz'), l1_tile.permute(1, 0))
            else:
                l0_tile = reinterpret(l0b_slot, layout=make_layout((DIAGONAL_BLOCK_SIZE, HALF_CHUNK_SIZE)), offset=l0_offset * 2, physical_layout=make_layout(((HALF_CHUNK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0b_slot.physical_layout.stride))
                mem_copy(l0_tile, l1_tile)

    def _load_packed16_pair_to_full64_l0a_with_gap(self, l1_matrix, l0a_slot, *, src0_row_block: int, src0_col_block: int, src1_row_block: int, src1_col_block: int, dst_offset_elems: int, dst_gap_fractals: int):
        """把一对 packed16 L1 block 装入 full64 L0A，目标块之间保留 gap。"""
        dst0_block = dst_offset_elems // FRACTAL_ELEMENTS
        dst1_block = dst0_block + dst_gap_fractals + 1
        for src_row_block, src_col_block, dst_block in ((src0_row_block, src0_col_block, dst0_block), (src1_row_block, src1_col_block, dst1_block)):
            dst_offset = (dst_block - (DIAGONAL_BLOCK_COUNT - 1)) * FRACTAL_ELEMENTS
            l0_tile = reinterpret(l0a_slot, layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), offset=dst_offset * 2, physical_layout=make_layout(((DIAGONAL_BLOCK_SIZE + 15) // 16, (DIAGONAL_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0a_slot.physical_layout.stride))
            l1_tile = tile_slice(l1_matrix, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (src_row_block, src_col_block))
            mem_copy(l0_tile, l1_tile)

    def _load_packed16_pair_to_full64_l0b_trans_with_gap(self, l1_matrix, l0b_slot, *, dst_offset_elems: int, dst_gap_fractals: int):
        """把一对 packed16 L1 block 转置装入 full64 L0B，目标块之间保留 gap。"""
        dst0_block = dst_offset_elems // FRACTAL_ELEMENTS
        dst1_block = dst0_block + dst_gap_fractals + 1
        self._load_l1_block_to_l0b_block(l1_matrix, l0b_slot, dst0_block // DIAGONAL_BLOCK_COUNT, dst0_block % DIAGONAL_BLOCK_COUNT)
        self._load_l1_block_to_l0b_block(l1_matrix, l0b_slot, dst1_block // DIAGONAL_BLOCK_COUNT, dst1_block % DIAGONAL_BLOCK_COUNT)

    def load_inverse_to_l0a(self, inverse_l1):
        l0a_write = self.l0a_recurrent.next_write()
        mem_copy(l0a_write[0:CHUNK_SIZE, 0:CHUNK_SIZE], inverse_l1)
        return reinterpret(l0a_write, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz',
                           physical_layout=make_layout((DIAGONAL_BLOCK_COUNT, DIAGONAL_BLOCK_COUNT, 16, 16),
                                                       stride=l0a_write.physical_layout.stride))

    @jit
    def compute_shared_kkt_and_qkt_wide(self, scores_and_inverse):
        """Compute each causal half with one MMAD and publish it to its AIV."""
        operands = scores_and_inverse.l1_score_operands.next_read()
        for kind in range_constexpr(2):
            accumulator = self.l0c_kkt if kind == 0 else self.l0c_qkt
            vector_scores = scores_and_inverse.ub_kkt if kind == 0 else scores_and_inverse.ub_mqk
            for panel in range_constexpr(2):
                columns = (panel + 1) * HALF_CHUNK_SIZE
                qk_panel = 2 * kind + panel
                left = self.l0a_scores.next_write()
                mem_copy(left, tile_slice(operands, (HALF_CHUNK_SIZE, SUPPORTED_HEAD_DIM), (qk_panel, 0)))
                right = self.score_panel_l0b[panel]
                if const_expr(kind == 0):
                    begin = (8 + 2 * panel) * DIAGONAL_BLOCK_SIZE
                    mem_copy(right, operands[begin:begin + columns, None])
                result = reinterpret(accumulator, layout=make_layout((HALF_CHUNK_SIZE, columns)),
                                     offset=panel * HALF_CHUNK_SIZE * CHUNK_SIZE * 4,
                                     data_format='nz')
                matmul(result, left, right, init=True)
            # Issue both halves before FIX so publication does not serialize
            # their MMADs. The first AIV consumes only the causal 32-column prefix.
            for panel in range_constexpr(2):
                columns = (panel + 1) * HALF_CHUNK_SIZE
                result = reinterpret(accumulator, layout=make_layout((HALF_CHUNK_SIZE, columns)),
                                     offset=panel * HALF_CHUNK_SIZE * CHUNK_SIZE * 4,
                                     data_format='nz')
                mem_copy(vector_scores[None, :columns], result, copy_options(dst_subblock=panel))

    @jit
    def compute_shared_kkt_and_qkt(self, scores_and_inverse):
        main = scores_and_inverse.l1_score_operands.next_read()
        for kind in range_constexpr(2):
            destination = self.l0c_kkt if kind == 0 else self.l0c_qkt
            left = self.l0a_scores.next_write()
            left_source = tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (kind, 0))
            left = left.reinterpret(layout=make_layout(left_source.shape))
            mem_copy(left, left_source)
            next_left = left
            for row_block in range_constexpr(DIAGONAL_BLOCK_COUNT):
                if const_expr(row_block > 0):
                    left = next_left
                for col_block in range_constexpr(row_block + 1):
                    index = row_block * (row_block + 1) // 2 + col_block
                    right = self.k_transpose_l0b_cache[col_block if row_block < 2 else 2 + col_block]
                    if const_expr(kind == 0):
                        if const_expr(index == 0):
                            for cache_index in range_constexpr(0, 2):
                                mem_copy(self.k_transpose_l0b_cache[cache_index], tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + cache_index, 0)))
                    matmul(tile_slice(destination, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (row_block, col_block)).reinterpret(layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), data_format='nz'), left, right, init=True)
                    if const_expr(row_block + 1 < DIAGONAL_BLOCK_COUNT and col_block == 0):
                        next_left = self.l0a_scores.next_write()
                        next_left_source = tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (2 * (row_block + 1) + kind, 0))
                        next_left = next_left.reinterpret(layout=make_layout(next_left_source.shape))
                        mem_copy(next_left, next_left_source)
                    if const_expr(kind == 0 and index == 0):
                        for cache_index in range_constexpr(2, 4):
                            mem_copy(self.k_transpose_l0b_cache[cache_index], tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + cache_index, 0)))
                    if const_expr(kind == 0 and index == 1):
                        for cache_index in range_constexpr(4, 6):
                            mem_copy(self.k_transpose_l0b_cache[cache_index], tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + cache_index, 0)))
            if const_expr(kind == 0):
                mem_copy(scores_and_inverse.ub_kkt, self.l0c_kkt.partition(dim=0))
            else:
                mem_copy(scores_and_inverse.ub_mqk, self.l0c_qkt.partition(dim=0))

    @jit
    def compute_original_kkt_and_qkt(self, scores_and_inverse):
        """Use per-16 references when lower_bound < -5 or abs(scale) > 0.125."""
        main = scores_and_inverse.l1_score_operands.next_read()
        tail = tile_slice(main, (HALF_CHUNK_SIZE, SUPPORTED_HEAD_DIM), (8, 0))
        for kind in range_constexpr(2):
            destination = self.l0c_kkt if kind == 0 else self.l0c_qkt
            left = self.l0a_scores.next_write()
            left_source = tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (kind, 0))
            left = left.reinterpret(layout=make_layout(left_source.shape))
            mem_copy(left, left_source)
            next_left = left
            for row_block in range_constexpr(DIAGONAL_BLOCK_COUNT):
                if const_expr(row_block > 0):
                    left = next_left
                for col_block in range_constexpr(row_block + 1):
                    index = row_block * (row_block + 1) // 2 + col_block
                    right = self.k_transpose_l0b_fallback_cache[index]
                    if const_expr(kind == 0):
                        if const_expr(index == 0 or index == 2):
                            for cache_index in range_constexpr(index, index + 2):
                                mem_copy(self.k_transpose_l0b_fallback_cache[cache_index], tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + cache_index, 0)))
                        elif const_expr(index == 4 or index == 5):
                            mem_copy(right, tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + index, 0)))
                        elif const_expr(index == 6):
                            for cache_index in range_constexpr(6, 10):
                                if const_expr(cache_index < 8):
                                    mem_copy(self.k_transpose_l0b_fallback_cache[cache_index], tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (8 + cache_index, 0)))
                                else:
                                    mem_copy(self.k_transpose_l0b_fallback_cache[cache_index], tile_slice(tail, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (cache_index - 8, 0)))
                    matmul(tile_slice(destination, (DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE), (row_block, col_block)).reinterpret(layout=make_layout((DIAGONAL_BLOCK_SIZE, DIAGONAL_BLOCK_SIZE)), data_format='nz'), left, right, init=True)
                    if const_expr(row_block + 1 < DIAGONAL_BLOCK_COUNT and col_block == 0):
                        next_left = self.l0a_scores.next_write()
                        next_left_source = tile_slice(main, (DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM), (2 * (row_block + 1) + kind, 0))
                        next_left = next_left.reinterpret(layout=make_layout(next_left_source.shape))
                        mem_copy(next_left, next_left_source)
            if const_expr(kind == 0):
                mem_copy(scores_and_inverse.ub_kkt, self.l0c_kkt.partition(dim=0))
            else:
                mem_copy(scores_and_inverse.ub_mqk, self.l0c_qkt.partition(dim=0))

class GateWeightedScoresAndDiagonalInverse:
    """Prepare relative-decay score panels and solve four diagonal 16x16 blocks."""

    def __init__(self, subblock_idx, preprocessing, split_scores=False):
        self.subblock_idx = subblock_idx
        self.interleaved = preprocessing.interleaved
        self.split_scores = split_scores
        if split_scores:
            assert preprocessing.fused_pack and preprocessing.interleaved
        if preprocessing.fused_pack and not preprocessing.interleaved:
            self.ub_negative_kkt = Buffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)))
        elif not preprocessing.fused_pack:
            self.ub_negative_kkt = preprocessing.ub_q_norm.view(dtype=dtypes.float32).flatten()[0:32 * 64,].reshape((32, 64))
        self.ub_score_operands_nz = preprocessing.ub_operand_staging
        self.l1_score_operands = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((18 * DIAGONAL_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=1)
        self.ub_kkt = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        if preprocessing.interleaved:
            # Each row is consumed before being replaced with the rounded negative KKT.
            self.ub_negative_kkt = self.ub_kkt
        self.ub_mqk = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.ub_negative_kkt_nz = reinterpret(preprocessing.ub_recurrent_operands_nz, dtype=dtypes.float16, layout=make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), data_format='nz', physical_layout=make_layout(((CHUNK_SIZE + 15) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)))
        self.ub_mqk_nz = reinterpret(preprocessing.ub_recurrent_operands_nz, layout=make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), offset=33 * 16 * 4 * 2, data_format='nz', physical_layout=make_layout(((CHUNK_SIZE + 15) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)))
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                                 depth=2 if split_scores or preprocessing.qk_slots == 2 else 1)
        if split_scores:
            # Each AIV stores only its two 16x16 diagonal blocks. The first
            # 4 KiB of score staging can assemble their initial zero background
            # after Cube has consumed the first score packet.
            self.ub_diag_inv_nz = Buffer(MemLoc.UB, dtypes.float16,
                make_layout((HALF_CHUNK_SIZE, DIAGONAL_BLOCK_SIZE)),
                physical_layout=make_layout((1, 2, 16, 16)), data_format='nz')
            self.ub_inverse_zero_nz = reinterpret(preprocessing.ub_operand_staging,
                dtype=dtypes.float16, layout=make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)),
                physical_layout=make_layout((4, 2, 16, 16)), data_format='nz')
        else:
            self.ub_diag_inv_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout(((CHUNK_SIZE + 16 - 1) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz').next_write()
            self.ub_inverse_prefix = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 32)))
            self.ub_inverse_indices = reinterpret(self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32)

    @jit
    def prepare_score_operands(self, preprocessing, next_q, next_k, next_chunk, prefetch,
                               shared_references, current_gate, chunk_decay=None,
                               prefetch_gate=False, next_g=None, next_beta=None):
        if const_expr(preprocessing.qk_slots == 2):
            self.prepare_whole_qk_score_operands(preprocessing, next_q, next_k,
                next_chunk, prefetch, shared_references, current_gate, chunk_decay,
                prefetch_gate, next_g, next_beta)
        elif const_expr(self.split_scores):
            self.prepare_split_score_operands(preprocessing, next_q, next_k, next_chunk,
                prefetch, shared_references, current_gate, chunk_decay,
                prefetch_gate, next_g, next_beta)
        else:
            self.prepare_score_panel(preprocessing, 0, shared_references, current_gate, chunk_decay)
            if prefetch:
                preprocessing.prefetch_qk_front(next_q, next_k, next_chunk)
            self.prepare_score_panel(preprocessing, 1, shared_references, current_gate, chunk_decay)
            score_slot = self.l1_score_operands.next_write()
            if const_expr(preprocessing.fused_pack):
                score_slot = score_slot[:14 * DIAGONAL_BLOCK_SIZE, None]
            copy_destination = score_slot.partition(dim=1, part_id=self.subblock_idx)
            copy_source = self.ub_score_operands_nz
            mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])
            if prefetch:
                preprocessing.prefetch_qk_back(next_q, next_k, next_chunk)

    @jit
    def prepare_whole_qk_score_operands(self, preprocessing, next_q, next_k,
                                       next_chunk, prefetch, shared_references,
                                       current_gate, chunk_decay, prefetch_gate,
                                       next_g, next_beta):
        current_q = preprocessing.ub_q_whole.next_read()
        current_k = preprocessing.ub_k_whole.next_read()
        preprocessing.active_q = [current_q[:HALF_CHUNK_SIZE, None],
                                  current_q[HALF_CHUNK_SIZE:CHUNK_SIZE, None]]
        preprocessing.active_k = [current_k[:HALF_CHUNK_SIZE, None],
                                  current_k[HALF_CHUNK_SIZE:CHUNK_SIZE, None]]
        if prefetch:
            # Two input banks let both complete Q/K tiles load while Vector
            # still consumes the current tiles, using two DMAs instead of four.
            preprocessing.prefetch_qk_front(next_q, next_k, next_chunk)
            if const_expr(prefetch_gate):
                preprocessing.prefetch_gate_and_beta(next_g, next_beta, next_chunk)
        self.prepare_score_panel(preprocessing, 0, shared_references, current_gate, chunk_decay)
        self.prepare_score_panel(preprocessing, 1, shared_references, current_gate, chunk_decay)
        packet = self.l1_score_operands.next_write()[:14*DIAGONAL_BLOCK_SIZE, None]
        destination = packet.partition(dim=1, part_id=self.subblock_idx)
        mem_copy(destination, self.ub_score_operands_nz[:destination.shape[0], :destination.shape[1]])

    @jit
    def prepare_split_score_operands(self, preprocessing, next_q, next_k, next_chunk,
                                    prefetch, shared_references, current_gate, chunk_decay,
                                    prefetch_gate, next_g, next_beta):
        # One L1 writer epoch covers both panels. Reuse eight UB tiles only
        # after MTE3 has read the first panel, and publish ready after all seven
        # copies. This saves 12 KiB and permits a second gate tile in UB.
        score_slot = self.l1_score_operands.next_write()
        self.prepare_score_panel(preprocessing, 0, shared_references, current_gate, chunk_decay)
        if prefetch:
            preprocessing.prefetch_qk_front(next_q, next_k, next_chunk)
            if const_expr(prefetch_gate):
                preprocessing.prefetch_gate_and_beta(next_g, next_beta, next_chunk)
        for local_tile, target_tile in ((0, 0), (2, 4), (4, 8), (6, 10)):
            destination = score_slot[target_tile*16:(target_tile+2)*16, None].partition(dim=1, part_id=self.subblock_idx)
            source = tile_slice(self.ub_score_operands_nz, (32, D_HALF), (local_tile//2, 0))
            mem_copy(destination, source)
        self.prepare_score_panel(preprocessing, 1, shared_references, current_gate, chunk_decay)
        for local_tile, target_tile in ((0, 2), (2, 6), (4, 12)):
            destination = score_slot[target_tile*16:(target_tile+2)*16, None].partition(dim=1, part_id=self.subblock_idx)
            source = tile_slice(self.ub_score_operands_nz, (32, D_HALF), (local_tile//2, 0))
            mem_copy(destination, source)
        if prefetch:
            preprocessing.prefetch_qk_back(next_q, next_k, next_chunk)

    def prepare_score_panel(self, preprocessing, panel_idx, shared_references, current_gate, chunk_decay):
        if const_expr(shared_references):
            self.prepare_score_panel_shared(preprocessing, panel_idx, current_gate, chunk_decay)
        else:
            self.prepare_score_panel_original(preprocessing, panel_idx, current_gate)

    def store_score_operand16(self, value, tile, row, lane_mask):
        if const_expr(self.split_scores):
            if const_expr(tile < 4):
                tile = tile % 2
            elif const_expr(tile < 8):
                tile = 2 + tile % 2
            elif const_expr(tile < 10):
                tile = 4 + tile % 2
            elif const_expr(tile < 12):
                tile = 6 + tile % 2
            else:
                tile = 4 + tile % 2
        vstore_strided(self.ub_score_operands_nz, (tile * DIAGONAL_BLOCK_SIZE + row) * 16, value, lane_mask, block_stride=self.ub_score_operands_nz.physical_layout.stride[0] // 16)

    @jit
    def compute_diagonal_inverse16(self, matmul_stage, chunk_idx):
        if const_expr(self.split_scores):
            self.compute_compact_diagonal_inverse16(matmul_stage, chunk_idx)
        else:
            self.compute_full_diagonal_inverse16(matmul_stage, chunk_idx)

    @jit
    def compute_compact_diagonal_inverse16(self, matmul_stage, chunk_idx):
        # Keep all16 rows in registers, preserving the ascending FP32 FMA order.
        with vf(mode='simd'):
            self.solve_diagonal_inverse_rows(0, 16)
            vmem_bar('vst_vld')
        if chunk_idx == 0:
            with vf(mode='simd'):
                fp32_mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
                low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
                zero = vdups(0.0, dtypes.float32, mask=fp32_mask)
                rounded = vcast(zero, dtypes.float16, mask=fp32_mask)
                packed = vreinterpret(vpack(vreinterpret_lanes(rounded, dtypes.uint32),
                                            dtypes.uint16), dtypes.float16)
                for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                    vstore_strided(self.ub_inverse_zero_nz, row*16, packed, low,
                                   block_stride=self.ub_inverse_zero_nz.physical_layout.stride[0]//16)
                vmem_bar('vst_vld')
            for lane in range_constexpr(2):
                mem_copy(tile_slice(self.ub_inverse_zero_nz, (16, 16),
                                    (lane, self.subblock_idx*2+lane)),
                         tile_slice(self.ub_diag_inv_nz, (16, 16), (lane, 0)))
            mem_copy(matmul_stage.tile_inv_l1.partition(dim=0, part_id=self.subblock_idx),
                     self.ub_inverse_zero_nz)
        else:
            for lane in range_constexpr(2):
                diagonal = self.subblock_idx*2+lane
                mem_copy(tile_slice(matmul_stage.tile_inv_l1, (16, 16), (diagonal, diagonal)),
                         tile_slice(self.ub_diag_inv_nz, (16, 16), (lane, 0)))

    @jit
    def compute_full_diagonal_inverse16(self, matmul_stage, chunk_idx):
        if chunk_idx == 0:
            with vf(mode='simd'):
                inverse_fp32, _ = update_mask(CHUNK_SIZE, elem_bits=32)
                low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
                zero = vdups(0.0, dtypes.float32, mask=inverse_fp32)
                inverse_fp16 = vcast(zero, dtypes.float16, mask=inverse_fp32)
                packed_inverse = vreinterpret(vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16)
                for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                    vstore_strided(self.ub_diag_inv_nz, row * 16, packed_inverse, low, block_stride=self.ub_diag_inv_nz.physical_layout.stride[0] // 16)
                vmem_bar('vst_vld')
        for start, count in ((0, 11), (11, 5)):
            with vf(mode='simd'):
                self.solve_diagonal_inverse_rows(start, count)
                vmem_bar('vst_vld')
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
            if const_expr(not self.split_scores):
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
            if const_expr(start == 0 and not self.split_scores):
                vstore(self.ub_inverse_prefix, row * 32, acc, lane_mask)
            inverse_fp16 = vcast(acc, dtypes.float16, mask=lane_mask)
            packed_inverse = vreinterpret(vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16)
            if const_expr(self.split_scores):
                vstore_strided(self.ub_diag_inv_nz, row * 16, packed_inverse, mask_b16, block_stride=16)
            else:
                vstore_strided(self.ub_diag_inv_nz, self.subblock_idx * 2 * self.ub_diag_inv_nz.physical_layout.stride[0] + row * 16, packed_inverse, mask_b16, block_stride=16 + self.ub_diag_inv_nz.physical_layout.stride[0] // 16)

    @jit
    def apply_beta_and_mask_kkt(self, preprocessing, matmul_stage):
        with vf(mode='simd'):
            lane_mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
            low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=lane_mask)
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                row_offset = self.subblock_idx * HALF_CHUNK_SIZE + row
                strict_lower_mask, _ = update_mask(row_offset, elem_bits=32)
                raw_beta = vload_broadcast(preprocessing.ub_beta_neg, row_offset)
                kkt_value = vmul(vload(self.ub_kkt, row * CHUNK_SIZE), raw_beta, mask=lane_mask)
                kkt_value = vselect_raw(kkt_value, zero, cond_mask=strict_lower_mask)
                negative_kkt = kkt_value
                kkt_fp16 = vcast(negative_kkt, dtypes.float16, mask=lane_mask)
                vstore(self.ub_negative_kkt, row * CHUNK_SIZE, vcast(kkt_fp16, dtypes.float32, mask=lane_mask), lane_mask)
                packed_kkt = vreinterpret(vpack(vreinterpret_lanes(kkt_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16)
                vstore_strided(self.ub_negative_kkt_nz, row * 16, packed_kkt, low, block_stride=self.ub_negative_kkt_nz.physical_layout.stride[0] // 16)
            vmem_bar('vst_vld')
        copy_destination = matmul_stage.negative_kkt_l1.partition(dim=0, part_id=self.subblock_idx)
        copy_source = self.ub_negative_kkt_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    @jit
    def mask_and_publish_causal_qkt(self, publish=True):
        with vf(mode='simd'):
            lane_mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
            low_mask, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=lane_mask)
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                row_offset = self.subblock_idx * HALF_CHUNK_SIZE + row
                causal_mask, _ = update_mask(row_offset + 1, elem_bits=32)
                value_mask = vselect_raw(vload(self.ub_mqk, row * CHUNK_SIZE), zero, cond_mask=causal_mask)
                mqk_value = cast_and_pack_bf16(value_mask, lane_mask)
                vstore_strided(self.ub_mqk_nz, row * 16, mqk_value, low_mask, block_stride=self.ub_mqk_nz.physical_layout.stride[0] // 16)
        if const_expr(publish):
            copy_destination = self.mqk_l1.next_write().partition(dim=0, part_id=self.subblock_idx)
            copy_source = self.ub_mqk_nz
            mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    @jit
    def prepare_score_panel_shared(self, preprocessing, panel_idx, current_gate, chunk_decay):
        """Pack every causal score block using centered references shared by 32 rows."""
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            if const_expr(preprocessing.fused_pack):
                last_gate = vload(current_gate, (CHUNK_SIZE - 1) * D_HALF)
                if const_expr(panel_idx == 0):
                    vstore(chunk_decay, 0, vexp(last_gate, mask=lane_mask), lane_mask)
            reference_front = vload(current_gate, 16 * D_HALF)
            reference_back = vload(current_gate, 48 * D_HALF)
            if const_expr(panel_idx == 0):
                reference = reference_front
            else:
                reference = reference_back
            for qk_half_idx in range_constexpr(2):
                col_block = panel_idx * 2 + qk_half_idx
                for row in dsl_range(0, DIAGONAL_BLOCK_SIZE, 1, unroll=2):
                    panel_row = qk_half_idx * DIAGONAL_BLOCK_SIZE + row
                    logical_row = panel_idx * HALF_CHUNK_SIZE + panel_row
                    element_offset = logical_row * D_HALF
                    q_normalized = vload_unpack(preprocessing.score_q(panel_idx), panel_row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32)
                    k_normalized = vload_unpack(preprocessing.score_k(panel_idx), panel_row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32)
                    if const_expr(not preprocessing.fused_pack):
                        vstore_pack(preprocessing.ub_q_norm, element_offset, q_normalized, lane_mask, pack_mode=PackMode.B32_TO_B16)
                    q_value = vcast(q_normalized, dtypes.float32, mask=lane_mask)
                    k_value = vcast(k_normalized, dtypes.float32, mask=lane_mask)
                    if const_expr(not preprocessing.fused_pack):
                        vstore(preprocessing.ub_k_fp32_cache, element_offset, k_value, lane_mask)
                    gate = vload(current_gate, element_offset)
                    decay = vexp_sub(gate, reference, mask=lane_mask)
                    if const_expr(preprocessing.interleaved):
                        self.store_score_operand16(cast_and_pack_bf16(vmul(k_value, decay, mask=lane_mask), lane_mask), col_block, row, low_mask)
                        self.store_score_operand16(cast_and_pack_bf16(vmuls(vmul(q_value, decay, mask=lane_mask), preprocessing.scale, mask=lane_mask), lane_mask), DIAGONAL_BLOCK_COUNT + col_block, row, low_mask)
                    else:
                        self.store_score_operand16(cast_and_pack_bf16(vmul(k_value, decay, mask=lane_mask), lane_mask), 2 * col_block, row, low_mask)
                        self.store_score_operand16(cast_and_pack_bf16(vmuls(vmul(q_value, decay, mask=lane_mask), preprocessing.scale, mask=lane_mask), lane_mask), 2 * col_block + 1, row, low_mask)
                    for row_group in range_constexpr(2):
                        if const_expr(col_block < 2 * (row_group + 1)):
                            if const_expr(row_group == 0):
                                right_reference = reference_front
                            else:
                                right_reference = reference_back
                            right_decay = vexp_sub(right_reference, gate, mask=lane_mask)
                            right_tile = 8 + row_group * 2 + col_block
                            self.store_score_operand16(cast_and_pack_bf16(vmul(k_value, right_decay, mask=lane_mask), lane_mask), right_tile, row, low_mask)
                    if const_expr(preprocessing.fused_pack):
                        preprocessing.pack_recurrent_row(logical_row, q_value, k_value, gate, last_gate,
                                                         lane_mask, low_mask)

    @jit
    def prepare_score_panel_original(self, preprocessing, panel_idx, current_gate):
        """Keep the original 16-row references for scales outside the shared-reference range."""
        with vf(mode='simd'):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for qk_half_idx in range_constexpr(2):
                col_block = panel_idx * 2 + qk_half_idx
                reference = vload(current_gate, col_block * DIAGONAL_BLOCK_SIZE * D_HALF)
                right_reference_0 = vload(current_gate, 0 * DIAGONAL_BLOCK_SIZE * D_HALF)
                right_reference_1 = vload(current_gate, 1 * DIAGONAL_BLOCK_SIZE * D_HALF)
                right_reference_2 = vload(current_gate, 2 * DIAGONAL_BLOCK_SIZE * D_HALF)
                right_reference_3 = vload(current_gate, 3 * DIAGONAL_BLOCK_SIZE * D_HALF)
                for row in dsl_range(0, DIAGONAL_BLOCK_SIZE, 1, unroll=2):
                    panel_row = qk_half_idx * DIAGONAL_BLOCK_SIZE + row
                    logical_row = panel_idx * HALF_CHUNK_SIZE + panel_row
                    element_offset = logical_row * D_HALF
                    q_normalized = vload_unpack(preprocessing.score_q(panel_idx), panel_row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32)
                    k_normalized = vload_unpack(preprocessing.score_k(panel_idx), panel_row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32)
                    vstore_pack(preprocessing.ub_q_norm, element_offset, q_normalized, lane_mask, pack_mode=PackMode.B32_TO_B16)
                    q_value = vcast(q_normalized, dtypes.float32, mask=lane_mask)
                    k_value = vcast(k_normalized, dtypes.float32, mask=lane_mask)
                    vstore(preprocessing.ub_k_fp32_cache, element_offset, k_value, lane_mask)
                    gate = vload(current_gate, element_offset)
                    decay = vexp_sub(gate, reference, mask=lane_mask)
                    self.store_score_operand16(cast_and_pack_bf16(vmul(k_value, decay, mask=lane_mask), lane_mask), 2 * col_block, row, low_mask)
                    self.store_score_operand16(cast_and_pack_bf16(vmuls(vmul(q_value, decay, mask=lane_mask), preprocessing.scale, mask=lane_mask), lane_mask), 2 * col_block + 1, row, low_mask)
                    for row_block in range_constexpr(DIAGONAL_BLOCK_COUNT):
                        if const_expr(row_block >= col_block):
                            if const_expr(row_block == 0):
                                right_reference = right_reference_0
                            elif const_expr(row_block == 1):
                                right_reference = right_reference_1
                            elif const_expr(row_block == 2):
                                right_reference = right_reference_2
                            else:
                                right_reference = right_reference_3
                            right_decay = vexp_sub(right_reference, gate, mask=lane_mask)
                            right_tile = 8 + row_block * (row_block + 1) // 2 + col_block
                            self.store_score_operand16(cast_and_pack_bf16(vmul(k_value, right_decay, mask=lane_mask), lane_mask), right_tile, row, low_mask)

@jit
def run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, q, k, v, g, beta, state_in, state_out, out, a_log, bias, identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, has_tail, shared_references, value_width, score_lookahead=False):
    """Keep one head's state resident while processing every 64-token chunk."""
    preprocessing.has_tail = has_tail
    preprocessing.sequence_length = sequence_length
    matmul_stage.has_tail = has_tail
    matmul_stage.sequence_length = sequence_length
    raw_value = preprocessing.ub_v_raw
    state_nz = recurrent_state.snapshot_buffer(value_width)
    if const_expr(value_width != SUPPORTED_HEAD_DIM):
        # Both widths use the same allocations and synchronization IDs.
        # The unused half of raw_value also backs the final unpack load.
        raw_value = reinterpret(raw_value, layout=make_layout((CHUNK_SIZE, value_width // 2)), data_format='nd')
    chunk_num = (sequence_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    preprocessing.load_head(a_log, bias, value_head_idx)
    recurrent_state.load(state_in, value_width, state_nz)
    vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
    preprocessing.load_chunk_inputs(q, k, v, g, beta, 0, raw_value)
    current_gate = preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, 0)
    if chunk_num > 1:
        preprocessing.prefetch_gate_and_beta(g, beta, 1)
    scores_and_inverse.prepare_score_operands(preprocessing, q, k, 1, chunk_num > 1,
                                              shared_references, current_gate)
    preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), current_gate, raw_value)
    if const_expr(score_lookahead):
        matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
    for chunk_idx in range(chunk_num):
        preprocessing.acquire_recurrent_operands(value_width)
        if chunk_idx + 1 < chunk_num:
            vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
            preprocessing.load_chunk_inputs(q, k, v, g, beta, chunk_idx + 1, raw_value)
        if const_expr(not score_lookahead):
            matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
        scores_and_inverse.apply_beta_and_mask_kkt(preprocessing, matmul_stage)
        scores_and_inverse.compute_diagonal_inverse16(matmul_stage, chunk_idx)
        scores_and_inverse.mask_and_publish_causal_qkt()
        matmul_stage.compose_chunk_inverse64(identity, first_chunk=chunk_idx == 0)
        matmul_stage.compute_u_pre_and_w(preprocessing, value_width)
        if const_expr(not score_lookahead):
            matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state, value_width)
        if chunk_idx + 1 < chunk_num:
            current_gate = preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, chunk_idx + 1)
            if chunk_idx + 2 < chunk_num:
                preprocessing.prefetch_gate_and_beta(g, beta, chunk_idx + 2)
            scores_and_inverse.prepare_score_operands(preprocessing, q, k, chunk_idx + 2,
                                                      chunk_idx + 2 < chunk_num, shared_references, current_gate)
            if const_expr(score_lookahead):
                # The current inverse and W/U-pre have finished using the
                # L0B slots shared with the next chunk's score operands.
                matmul_stage.compute_kkt_and_qkt(scores_and_inverse, shared_references)
        if const_expr(score_lookahead):
            matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state, value_width)
        matmul_stage.compute_output_and_state_delta(preprocessing, recurrent_state, scores_and_inverse.mqk_l1, out, chunk_idx, value_width)
        if chunk_idx + 1 < chunk_num:
            preprocessing.prepare_recurrent_operands(scale, recurrent_state.gamma_ub.next_write(), current_gate, raw_value)
        recurrent_state.update_recurrent_state(state_nz, value_width)
        if chunk_idx + 1 < chunk_num:
            recurrent_state.publish_state_snapshot(state_nz, value_width)
    recurrent_state.store(state_out, value_width)

@jit
def run_persistent_tasks(preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                         q, k, v, g, beta, state_in, a_log, bias, packed_identity, norm_exchange,
                         out, state_out, metadata, scale, lower_bound, block_idx, task,
                         task_limit, value_width, value_start, lookahead_batch):
    qk_head_group_size = v.shape[1] // q.shape[1]
    while task != 0 and task_limit > 0:
        batch_idx = metadata[task + CHUNK_TASK_BATCH]
        storage_batch_idx = metadata[task + CHUNK_TASK_STORAGE_BATCH]
        token_start = metadata[task + CHUNK_TASK_TOKEN_START]
        sequence_length = dtypes.int64(metadata[task + CHUNK_TASK_LENGTH])
        value_head_idx = metadata[task + CHUNK_TASK_VALUE_HEAD]
        token_stop = token_start + sequence_length
        qk_head_idx = value_head_idx // qk_head_group_size
        sequence_q = q[storage_batch_idx, qk_head_idx, token_start:token_stop, None]
        sequence_k = k[storage_batch_idx, qk_head_idx, token_start:token_stop, None]
        sequence_g = g[storage_batch_idx, value_head_idx, token_start:token_stop, None]
        sequence_beta = beta[storage_batch_idx, value_head_idx, token_start:token_stop, None]
        if const_expr(value_width == SUPPORTED_HEAD_DIM):
            sequence_v = v[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            sequence_out = out[storage_batch_idx, value_head_idx, token_start:token_stop, None]
            initial_state = state_in[batch_idx, value_head_idx, None, None]
            final_state = state_out[batch_idx, value_head_idx, None, None]
        else:
            value_stop = value_start + value_width
            sequence_v = v[storage_batch_idx, value_head_idx, token_start:token_stop, value_start:value_stop]
            sequence_out = out[storage_batch_idx, value_head_idx, token_start:token_stop, value_start:value_stop]
            initial_state = state_in[batch_idx, value_head_idx, value_start:value_stop, None]
            final_state = state_out[batch_idx, value_head_idx, value_start:value_stop, None]
        if lower_bound >= -5.0 and scale >= -0.125 and (scale <= 0.125):
            if sequence_length % CHUNK_SIZE != 0:
                run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, True, True, value_width)
            elif lookahead_batch > 0 and sequence_length * lookahead_batch == v.shape[2]:
                run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, False, True, value_width, score_lookahead=True)
            else:
                run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, False, True, value_width)
        elif sequence_length % CHUNK_SIZE == 0:
            run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, False, False, value_width)
        else:
            run_persistent_sequence(preprocessing, recurrent_state, matmul_stage, scores_and_inverse, sequence_q, sequence_k, sequence_v, sequence_g, sequence_beta, initial_state, final_state, sequence_out, a_log, bias, packed_identity, norm_exchange, block_idx, value_head_idx, sequence_length, scale, lower_bound, True, False, value_width)
        task = metadata[task + CHUNK_TASK_NEXT]
        task_limit -= 1
    cube_sync_all()
    vec_sync_all()


@jit
def persistent_split_head_count(metadata, q, v, core_num):
    """Split the measured single-sequence, 12-head configuration."""
    split_heads = 0
    total_tokens = v.shape[2]
    heads = v.shape[1]
    if (core_num == 32 and q.shape[1] == heads and heads == 12 and v.shape[0] == 1
            and total_tokens >= 8192 and total_tokens <= 32768 and total_tokens % CHUNK_SIZE == 0
            and metadata[HEADER_BATCH] == 1 and metadata[HEADER_CHUNK_TASK_NUM] == heads):
        task_base = HEADER_WORDS + MAX_AIC_CORES
        if metadata.shape[0] >= task_base + heads * CHUNK_TASK_WORDS:
            if metadata[task_base + CHUNK_TASK_LENGTH] == total_tokens:
                split_heads = dtypes.int64(heads)
    return split_heads


@jit
def persistent_tail_head_count(q, v, state_in, metadata, scale, lower_bound, core_num, tail_batch,
                               workspace_slots):
    tail_heads = 0
    batch = state_in.shape[0]
    tasks = batch * 12
    task_base = HEADER_WORDS + MAX_AIC_CORES
    total = v.shape[2]
    if (core_num == 32 and metadata[HEADER_CORE_NUM] == core_num
            and metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI_VERSION] == ABI_VERSION
            and metadata[HEADER_STATUS] == STATUS_OK and metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT
            and batch == tail_batch and metadata[HEADER_BATCH] == batch
            and metadata[HEADER_CHUNK_TASK_NUM] == tasks
            and q.shape[1] == 12 and v.shape[1] == 12 and v.shape[0] == 1
            and scale >= -0.125 and scale <= 0.125 and lower_bound >= -5.0
            and metadata.shape[0] >= task_base + tasks * CHUNK_TASK_WORDS):
        # The metadata builder assigns whole heads round-robin when all
        # sequences have the same C64 chunk count. The last partial wave
        # then occupies consecutive records in the task table.
        tiles = (metadata[task_base + CHUNK_TASK_LENGTH] + CHUNK_SIZE - 1) // CHUNK_SIZE
        remainder = tasks % core_num
        uniform = tiles > 0 and tiles * remainder <= workspace_slots
        for sequence in range(1, batch):
            record = task_base + sequence * 12 * CHUNK_TASK_WORDS
            length = metadata[record + CHUNK_TASK_LENGTH]
            if (length + CHUNK_SIZE - 1) // CHUNK_SIZE != tiles:
                uniform = False
        if uniform:
            tail_heads = remainder
    return tail_heads


@jit
def run_persistent_flash_kda(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, state_in: Tensor, a_log: Tensor, bias: Tensor, identity: Tensor, norm_exchange: Tensor, out: Tensor, state_out: Tensor, metadata: Tensor, scale: float, lower_bound: float, tail_batch=0, workspace_slots=WORKSPACE_SLOTS):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    core_num = get_block_num()
    preprocessing = L2NormAndActivate(subblock_idx)
    preprocessing.scale = scale
    preprocessing.lower_bound = lower_bound
    recurrent_state = RecurrentStateUpdate(subblock_idx)
    matmul_stage = ChunkMatmul()
    scores_and_inverse = GateWeightedScoresAndDiagonalInverse(subblock_idx, preprocessing)
    packed_identity = matmul_stage.prepare_packed64_identity_l1(identity)
    matmul_stage.zero_fp16_l1(matmul_stage.zero_l1)
    if metadata[HEADER_STATUS] == STATUS_OK and metadata[HEADER_CORE_NUM] == core_num and (metadata[HEADER_MAGIC] == MAGIC) and (metadata[HEADER_ABI_VERSION] == ABI_VERSION) and (metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT):
        task_count = dtypes.int64(metadata[HEADER_CHUNK_TASK_NUM])
        split_heads = persistent_split_head_count(metadata, q, v, core_num)
        lookahead_batch = 0
        batch = metadata[HEADER_BATCH]
        total_tokens = v.shape[2]
        if (core_num == 32 and q.shape[1] == 12 and v.shape[1] == 12 and v.shape[0] == 1
                and (batch == 2 or batch == 4)
                and (total_tokens == 8192 or total_tokens == 16384 or total_tokens == 32768)):
            lookahead_batch = dtypes.int64(batch)
        whole_task_limit = task_count
        if split_heads > 0:
            whole_task_limit = task_count // core_num
        if const_expr(tail_batch > 0):
            if persistent_tail_head_count(q, v, state_in, metadata, scale, lower_bound,
                                          core_num, tail_batch, workspace_slots) > 0:
                whole_task_limit = task_count // core_num
        first_task = metadata[HEADER_WORDS + block_idx]
        if first_task != 0 and whole_task_limit > 0:
            run_persistent_tasks(preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                                 q, k, v, g, beta, state_in, a_log, bias, packed_identity, norm_exchange,
                                 out, state_out, metadata, scale, lower_bound, block_idx,
                                 first_task, whole_task_limit, SUPPORTED_HEAD_DIM, 0, lookahead_batch)
        if split_heads > 0 and block_idx < 2 * split_heads:
            task_base = HEADER_WORDS + MAX_AIC_CORES
            # One sequence assigns one head per record, in head order.
            # The two waves write disjoint value columns and state rows.
            head_index = task_count - split_heads + block_idx % split_heads
            half_task = dtypes.int32(task_base + head_index * CHUNK_TASK_WORDS)
            value_start = block_idx // split_heads * D_HALF
            run_persistent_tasks(preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                                 q, k, v, g, beta, state_in, a_log, bias, packed_identity, norm_exchange,
                                 out, state_out, metadata, scale, lower_bound, block_idx,
                                 half_task, 1, D_HALF, value_start, 0)


@jit
def run_interleaved_head_group(preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                               q, k, v, g, beta, initial, final, out, identity, norm_exchange,
                               block_idx, first_head, head_stride, sequence_length, lower_bound,
                               has_tail, value_width=SUPPORTED_HEAD_DIM,
                               heads=INTERLEAVED_HEADS_PER_CORE, early_gate=False,
                               gate_after_qk_front=False, inverse_ahead=False):
    """Pipeline up to three resident heads, preserving each recurrence's chunk order."""
    preprocessing.has_tail = has_tail
    preprocessing.sequence_length = sequence_length
    matmul_stage.has_tail = has_tail
    matmul_stage.sequence_length = sequence_length
    state_nz = recurrent_state.snapshot_buffer(value_width)
    chunks = (sequence_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    work = heads * chunks

    for bank in range_constexpr(heads):
        recurrent_state.load(initial[0, first_head + bank * head_stride, None, None],
                             value_width, state_nz, bank=bank)
    vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
    preprocessing.load_chunk_inputs(q[0, first_head, None, None], k[0, first_head, None, None],
                                    v[0, first_head, None, None], g[0, first_head, None, None],
                                    beta[0, first_head, None, None], 0, preprocessing.ub_v_raw, first_chunk=True)
    gate = preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, 0)
    next_head = first_head + (1 % heads) * head_stride
    prime_chunk = 1 // heads
    prefetch_first = True
    if const_expr(heads == 1):
        prefetch_first = work > 1
    if const_expr(early_gate and not gate_after_qk_front):
        if prefetch_first:
            preprocessing.prefetch_gate_and_beta(g[0, next_head, None, None], beta[0, next_head, None, None], prime_chunk)
    if const_expr(gate_after_qk_front):
        scores_and_inverse.prepare_score_operands(
            preprocessing, q[0, next_head, None, None], k[0, next_head, None, None], prime_chunk,
            prefetch_first, True, gate, recurrent_state.gamma_ub.next_write(),
            prefetch_gate=True, next_g=g[0, next_head, None, None],
            next_beta=beta[0, next_head, None, None])
    else:
        scores_and_inverse.prepare_score_operands(
            preprocessing, q[0, next_head, None, None], k[0, next_head, None, None], prime_chunk,
            prefetch_first, True, gate, recurrent_state.gamma_ub.next_write())
    if const_expr(not early_gate):
        # One gate slot is reused after both score panels have read it.
        if prefetch_first:
            preprocessing.prefetch_gate_and_beta(g[0, next_head, None, None], beta[0, next_head, None, None], prime_chunk)
    matmul_stage.compute_kkt_and_qkt(scores_and_inverse, True)
    preprocessing.prepare_value_operands()
    if const_expr(inverse_ahead):
        scores_and_inverse.apply_beta_and_mask_kkt(preprocessing, matmul_stage)
        scores_and_inverse.compute_diagonal_inverse16(matmul_stage, 0)
        scores_and_inverse.mask_and_publish_causal_qkt()

    for position in range(work):
        head = first_head + (position % heads) * head_stride
        chunk = position // heads
        preprocessing.acquire_recurrent_operands(value_width)
        next_head = first_head + ((position + 1) % heads) * head_stride
        next_chunk = (position + 1) // heads
        if position + 1 < work:
            vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
            preprocessing.load_chunk_inputs(
                q[0, next_head, None, None], k[0, next_head, None, None], v[0, next_head, None, None],
                g[0, next_head, None, None], beta[0, next_head, None, None], next_chunk,
                preprocessing.ub_v_raw, first_chunk=False)
        if const_expr(not inverse_ahead):
            scores_and_inverse.apply_beta_and_mask_kkt(preprocessing, matmul_stage)
            scores_and_inverse.compute_diagonal_inverse16(matmul_stage, position)
            scores_and_inverse.mask_and_publish_causal_qkt()
        matmul_stage.compose_chunk_inverse64(identity, first_chunk=position == 0)

        # Publish the next scores before projecting the current state.
        if position + 1 < work:
            gate = preprocessing.compute_norms_and_activations(lower_bound, norm_exchange, block_idx, next_chunk)
            ahead_head = first_head + ((position + 2) % heads) * head_stride
            ahead_chunk = (position + 2) // heads
            if const_expr(early_gate and not gate_after_qk_front):
                if position + 2 < work:
                    preprocessing.prefetch_gate_and_beta(g[0, ahead_head, None, None],
                                                         beta[0, ahead_head, None, None], ahead_chunk)
            if const_expr(gate_after_qk_front):
                scores_and_inverse.prepare_score_operands(
                    preprocessing, q[0, ahead_head, None, None], k[0, ahead_head, None, None],
                    ahead_chunk, position + 2 < work, True, gate, recurrent_state.gamma_ub.next_write(),
                    prefetch_gate=True, next_g=g[0, ahead_head, None, None],
                    next_beta=beta[0, ahead_head, None, None])
            else:
                scores_and_inverse.prepare_score_operands(
                    preprocessing, q[0, ahead_head, None, None], k[0, ahead_head, None, None],
                    ahead_chunk, position + 2 < work, True, gate, recurrent_state.gamma_ub.next_write())
            if const_expr(not early_gate):
                if position + 2 < work:
                    preprocessing.prefetch_gate_and_beta(g[0, ahead_head, None, None],
                                                         beta[0, ahead_head, None, None], ahead_chunk)
            matmul_stage.compute_kkt_and_qkt(scores_and_inverse, True)

        matmul_stage.compute_u_pre_and_w(preprocessing, value_width)
        if const_expr(heads == 1):
            # This head needs the preceding chunk's state before its projection.
            if position > 0:
                recurrent_state.update_recurrent_state(state_nz, value_width, bank=0)
                recurrent_state.publish_state_snapshot(state_nz, value_width)
        matmul_stage.compute_w_state_and_q_state(preprocessing, recurrent_state, value_width)
        if position + 1 < work:
            preprocessing.prepare_value_operands()
        if const_expr(heads > 1):
            if position > 0:
                # The previous head's update can overlap this head's Cube work.
                recurrent_state.update_recurrent_state(state_nz, value_width, bank=(position - 1) % heads)
                if position + heads - 1 < work:
                    recurrent_state.publish_state_snapshot(state_nz, value_width)
        sequence_out = out[0, head, None, None]
        matmul_stage.compute_output_and_state_delta(
            preprocessing, recurrent_state, scores_and_inverse.mqk_l1, sequence_out, chunk, value_width)
        if const_expr(inverse_ahead):
            # The current output has consumed its score packet. A second MQK
            # L1 slot lets Vector prepare the next inverse while Cube finishes
            # the current output and state delta.
            if position + 1 < work:
                scores_and_inverse.apply_beta_and_mask_kkt(preprocessing, matmul_stage)
                scores_and_inverse.compute_diagonal_inverse16(matmul_stage, position + 1)
                scores_and_inverse.mask_and_publish_causal_qkt()
    recurrent_state.update_recurrent_state(state_nz, value_width, bank=heads - 1)
    for step in range_constexpr(heads):
        bank = heads - 1 - step
        recurrent_state.store(final[0, first_head + bank * head_stride, None, None],
                              value_width, bank=bank)


@jit
def _run_interleaved_metadata_group(preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                                    group_q, group_k, group_v, group_g, group_beta, initial, final,
                                    group_out, packed_identity, norm_exchange, block_idx, head,
                                    head_stride, length, lower_bound, split_scores, *, heads: int):
    if length % CHUNK_SIZE == 0:
        run_interleaved_head_group(
            preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
            group_q, group_k, group_v, group_g, group_beta, initial, final, group_out,
            packed_identity, norm_exchange, block_idx, head, head_stride, length, lower_bound, False,
            early_gate=split_scores, gate_after_qk_front=split_scores,
            inverse_ahead=split_scores, heads=heads)
    else:
        run_interleaved_head_group(
            preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
            group_q, group_k, group_v, group_g, group_beta, initial, final, group_out,
            packed_identity, norm_exchange, block_idx, head, head_stride, length, lower_bound, True,
            early_gate=split_scores, gate_after_qk_front=split_scores,
            inverse_ahead=split_scores, heads=heads)


@jit
def run_persistent_interleaved(q, k, v, g, beta, state_in, identity, norm_exchange,
                                out, state_out, metadata, scale, lower_bound, split_scores=False):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    head_stride = get_block_num()
    preprocessing = L2NormAndActivate(subblock_idx, fused_pack=True, interleaved=True,
                                     gate_slots=2 if split_scores else None,
                                     split_scores=split_scores)
    preprocessing.scale = scale
    recurrent_state = RecurrentStateUpdate(subblock_idx, preprocessing.ub_operand_staging)
    matmul_stage = ChunkMatmul()
    scores_and_inverse = GateWeightedScoresAndDiagonalInverse(subblock_idx, preprocessing,
                                                              split_scores=split_scores)
    packed_identity = matmul_stage.prepare_packed64_identity_l1(identity)
    matmul_stage.zero_fp16_l1(matmul_stage.zero_l1)
    task = metadata[HEADER_WORDS + block_idx]
    contiguous_triples = q.shape[1] == 12 and metadata[HEADER_BATCH] * 4 <= head_stride
    if contiguous_triples:
        # Four AICs own consecutive triples in each packed sequence. Read the
        # batch from the record below because metadata orders sequences by cost.
        head_stride = 1
        task = dtypes.int32(0)
        if block_idx < metadata[HEADER_BATCH] * 4:
            head_index = block_idx // 4 * 12 + block_idx % 4 * INTERLEAVED_HEADS_PER_CORE
            task = dtypes.int32(HEADER_WORDS + MAX_AIC_CORES + head_index * CHUNK_TASK_WORDS)
    while task != 0:
        batch = metadata[task + CHUNK_TASK_BATCH]
        storage = metadata[task + CHUNK_TASK_STORAGE_BATCH]
        start = metadata[task + CHUNK_TASK_TOKEN_START]
        length = dtypes.int64(metadata[task + CHUNK_TASK_LENGTH])
        head = metadata[task + CHUNK_TASK_VALUE_HEAD]
        heads = INTERLEAVED_HEADS_PER_CORE
        stride = head_stride
        next_group = dtypes.int32(0)
        if not contiguous_triples:
            # Follow the actual metadata assignment. A resident group may contain
            # up to three heads from one sequence with a regular head stride.
            heads = 1
            next_group = metadata[task + CHUNK_TASK_NEXT]
            if next_group != 0:
                if metadata[next_group + CHUNK_TASK_BATCH] == batch:
                    second_head = metadata[next_group + CHUNK_TASK_VALUE_HEAD]
                    stride = second_head - head
                    if stride > 0:
                        heads = 2
                        next_group = metadata[next_group + CHUNK_TASK_NEXT]
                        if next_group != 0:
                            if (metadata[next_group + CHUNK_TASK_BATCH] == batch
                                    and metadata[next_group + CHUNK_TASK_VALUE_HEAD] == second_head + stride):
                                heads = INTERLEAVED_HEADS_PER_CORE
                                next_group = metadata[next_group + CHUNK_TASK_NEXT]

        stop = start + length
        group_q = q[storage, None, start:stop, None]
        group_k = k[storage, None, start:stop, None]
        group_v = v[storage, None, start:stop, None]
        group_g = g[storage, None, start:stop, None]
        group_beta = beta[storage, None, start:stop, None]
        group_out = out[storage, None, start:stop, None]
        initial = state_in[batch, None, None, None]
        final = state_out[batch, None, None, None]

        if heads == 1:
            _run_interleaved_metadata_group(
                preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                group_q, group_k, group_v, group_g, group_beta, initial, final, group_out,
                packed_identity, norm_exchange, block_idx, head, stride, length, lower_bound,
                split_scores, heads=1)
        elif heads == 2:
            _run_interleaved_metadata_group(
                preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                group_q, group_k, group_v, group_g, group_beta, initial, final, group_out,
                packed_identity, norm_exchange, block_idx, head, stride, length, lower_bound,
                split_scores, heads=2)
        else:
            _run_interleaved_metadata_group(
                preprocessing, recurrent_state, matmul_stage, scores_and_inverse,
                group_q, group_k, group_v, group_g, group_beta, initial, final, group_out,
                packed_identity, norm_exchange, block_idx, head, stride, length, lower_bound,
                split_scores, heads=INTERLEAVED_HEADS_PER_CORE)
        task = next_group
    cube_sync_all()
    vec_sync_all()


@jit
def _run_planned_group(pre, state, cube, score, identity, q, k, v, g, beta,
                       initial, final, out, exchange, metadata, group, block, bound,
                       value_width: int, heads: int, check_full: bool, inverse_ahead: bool):
    task = metadata[group]
    stride = dtypes.int64(metadata[group + 2])
    batch = metadata[task + CHUNK_TASK_BATCH]
    storage = metadata[task + CHUNK_TASK_STORAGE_BATCH]
    start = metadata[task + CHUNK_TASK_TOKEN_START]
    length = dtypes.int64(metadata[task + CHUNK_TASK_LENGTH])
    head = dtypes.int64(metadata[task + CHUNK_TASK_VALUE_HEAD])
    stop = start + length
    if const_expr(value_width == SUPPORTED_HEAD_DIM):
        values = v[storage, None, start:stop, None]
        initial_rows = initial[batch, None, None, None]
        final_rows = final[batch, None, None, None]
        output = out[storage, None, start:stop, None]
    else:
        value_start = dtypes.int64(metadata[group + 3])
        value_stop = value_start + value_width
        values = v[storage, None, start:stop, value_start:value_stop]
        initial_rows = initial[batch, None, value_start:value_stop, None]
        final_rows = final[batch, None, value_start:value_stop, None]
        output = out[storage, None, start:stop, value_start:value_stop]
    group_q = q[storage, None, start:stop, None]
    group_k = k[storage, None, start:stop, None]
    group_g = g[storage, None, start:stop, None]
    group_beta = beta[storage, None, start:stop, None]
    if const_expr(check_full):
        _run_interleaved_metadata_group(pre, state, cube, score, group_q, group_k, values, group_g, group_beta,
                                        initial_rows, final_rows, output, identity, exchange, block, head,
                                        stride, length, bound, True, heads=heads)
    else:
        run_interleaved_head_group(pre, state, cube, score, group_q, group_k, values, group_g, group_beta,
                                   initial_rows, final_rows, output, identity, exchange, block, head, stride,
                                   length, bound, True, value_width, heads=heads, early_gate=True,
                                   gate_after_qk_front=True, inverse_ahead=inverse_ahead)


@kernel(profile=ProfileSpec(name="flash_kda_dev_planned", op_type="FlashKDADev"))
class PlannedPersistent:
    def __init__(self, profile, wave=0):
        self.profile = profile
        self.wave = wave
        self.wave_width = SUPPORTED_HEAD_DIM if wave == 0 else D_HALF
        self.states = 1 if profile in (PERSISTENT_ONE_STATE, PERSISTENT_WAVES) else (2 if profile == PERSISTENT_TWO_STATES else 3)
        self.split_scores = self.states == 3
        self.qk_slots = 1 if self.split_scores else 2

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                 initial: Tensor, final: Tensor, out: Tensor, identity: Tensor,
                 exchange: Tensor, metadata: Tensor, scale: float, bound: float):
        if (metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI_VERSION] == ABI_VERSION
                and metadata[HEADER_STATUS] == STATUS_OK and metadata[HEADER_CORE_NUM] == get_block_num()
                and metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT):
            plan = dtypes.int64(metadata[PERSISTENT_PLAN_OFFSET])
            if const_expr(self.profile == PERSISTENT_WAVES):
                plan = -plan
            if plan > 0 and metadata[plan] == self.profile:
                block, lane = get_block_idx(), get_subblock_id()
                pre = L2NormAndActivate(lane, fused_pack=True, interleaved=True, gate_slots=2,
                                        qk_slots=self.qk_slots, split_scores=self.split_scores)
                pre.scale = scale
                state = RecurrentStateUpdate(lane, pre.ub_operand_staging, resident_heads=self.states)
                cube = ChunkMatmul()
                score = GateWeightedScoresAndDiagonalInverse(lane, pre, split_scores=self.split_scores)
                packed = cube.prepare_packed64_identity_l1(identity)
                cube.zero_fp16_l1(cube.zero_l1)
                table = plan + 1 + self.wave * (get_block_num() + 1)
                group = dtypes.int64(metadata[table + block])
                end = dtypes.int64(metadata[table + 1 + block])
                if const_expr(self.profile == PERSISTENT_MQK):
                    while group < end:
                        heads = metadata[group + 1]
                        if heads == 1:
                            _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                               final, out, exchange, metadata, group, block, bound, 128, 1, True, True)
                        elif heads == 2:
                            _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                               final, out, exchange, metadata, group, block, bound, 128, 2, True, True)
                        else:
                            _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                               final, out, exchange, metadata, group, block, bound, 128, 3, True, True)
                        group += PERSISTENT_GROUP_WORDS
                elif group < end:
                    if const_expr(self.profile == PERSISTENT_WAVES):
                        _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                           final, out, exchange, metadata, group, block, bound, self.wave_width, 1,
                                           False, False)
                    elif const_expr(self.profile == PERSISTENT_VALUE_SLICED):
                        if metadata[group + 4] == 64:
                            _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                               final, out, exchange, metadata, group, block, bound, 64, 3, False, True)
                        else:
                            _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                               final, out, exchange, metadata, group, block, bound, 128, 3, False, True)
                    else:
                        _run_planned_group(pre, state, cube, score, packed, q, k, v, g, beta, initial,
                                           final, out, exchange, metadata, group, block, bound, 128, self.states,
                                           self.states == 1, self.states == 1)
                cube_sync_all()
                vec_sync_all()


# Distributed tail preparation and consumption.
PLANE_ELEMENTS = CHUNK_SIZE * DIAGONAL_BLOCK_SIZE
HALF_PLANES = D_HALF // DIAGONAL_BLOCK_SIZE


def _tail_record(metadata, heads):
    return HEADER_WORDS + MAX_AIC_CORES + (metadata[HEADER_CHUNK_TASK_NUM] - heads) * CHUNK_TASK_WORDS


def _matrix_tile(workspace, slot, columns):
    return tile_slice(workspace, (CHUNK_SIZE, columns), (slot, 0))


def _workspace_planes(workspace, slot, columns):
    return _matrix_tile(workspace, slot, columns).view((columns // DIAGONAL_BLOCK_SIZE, PLANE_ELEMENTS))


def _l1_planes(tensor, columns):
    return reinterpret(tensor, layout=make_layout((columns // DIAGONAL_BLOCK_SIZE, PLANE_ELEMENTS)),
                       data_format='nd')


def _store_operand(workspace, slot, source, operand, subblock):
    local = reinterpret(source,
                        layout=make_layout((HALF_PLANES, PLANE_ELEMENTS),
                                           stride=(source.physical_layout.stride[0], 1)),
                        offset=operand * PLANE_ELEMENTS * 2, data_format='nd')
    dest = _workspace_planes(workspace, slot, SUPPORTED_HEAD_DIM)
    mem_copy(dest[subblock * HALF_PLANES:(subblock + 1) * HALF_PLANES, None], local)


def _store_scores(workspace, slot, source, subblock):
    # Scores are split by rows across the two AIVs.
    half_plane = PLANE_ELEMENTS // 2
    local = reinterpret(source,
                        layout=make_layout((CHUNK_SIZE // DIAGONAL_BLOCK_SIZE, half_plane),
                                           stride=(source.physical_layout.stride[0], 1)),
                        data_format='nd')
    dest = _workspace_planes(workspace, slot, CHUNK_SIZE)
    mem_copy(dest[None, subblock * half_plane:(subblock + 1) * half_plane], local)


@kernel(profile=ProfileSpec(name='flash_kda_dev_prepare_tail', op_type='FlashKDADev'))
class PreparePersistentTail:
    def __init__(self, batch):
        self.batch = batch

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, gate: Tensor, beta: Tensor,
                 state_in: Tensor, exchange: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor,
                 weights: Tensor, scores: Tensor, value: Tensor, inverse: Tensor,
                 identity: Tensor, metadata: Tensor, scale: float, lower_bound: float):
        core_num = get_block_num()
        heads = persistent_tail_head_count(q, v, state_in, metadata, scale, lower_bound,
                                           core_num, self.batch, kr.shape[0] // CHUNK_SIZE)
        if heads > 0:
            record = _tail_record(metadata, heads)
            block = get_block_idx()
            if const_expr(self.batch == 4):
                # Two producers per head own contiguous chunks. The 16-head
                # tail crosses a sequence boundary, so read each head's record.
                record += block // 2 * CHUNK_TASK_WORDS
            start = metadata[record + CHUNK_TASK_TOKEN_START]
            length = dtypes.int64(metadata[record + CHUNK_TASK_LENGTH])
            head_start = metadata[record + CHUNK_TASK_VALUE_HEAD]
            stop = start + length
            chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
            if const_expr(self.batch == 4):
                first_slot = block * chunks // 2
                last_slot = (block + 1) * chunks // 2
                slot_step = 1
            else:
                first_slot, last_slot, slot_step = block, heads * chunks, core_num
            subblock = get_subblock_id()
            preprocessing = L2NormAndActivate(
                subblock, fused_pack=True, interleaved=True, gate_slots=2, weight_only=True)
            preprocessing.scale = scale
            preprocessing.has_tail = True
            preprocessing.sequence_length = length
            cube = ChunkMatmul()
            score = GateWeightedScoresAndDiagonalInverse(subblock, preprocessing)
            gamma_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((D_HALF, 1)))
            inv_ub = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((2, PLANE_ELEMENTS)), depth=1)
            packed_identity = cube.prepare_packed64_identity_l1(identity)
            cube.zero_fp16_l1(cube.zero_l1)
            # Each core retains its existing head/slot assignment. The next slot
            # may advance by several chunks, so use the actual slot for prefetch.
            if first_slot < last_slot:
                if const_expr(self.batch == 4):
                    first_head, first_chunk = head_start, first_slot % chunks
                else:
                    first_head, first_chunk = head_start + first_slot % heads, first_slot // heads
                seq_q, seq_k = q[0, first_head, start:stop, None], k[0, first_head, start:stop, None]
                seq_v = v[0, first_head, start:stop, None]
                seq_g, seq_beta = gate[0, first_head, start:stop, None], beta[0, first_head, start:stop, None]
                vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
                preprocessing.load_chunk_inputs(seq_q, seq_k, seq_v, seq_g, seq_beta,
                    first_chunk, preprocessing.ub_v_raw, first_chunk=True)
                active_gate = preprocessing.compute_norms_and_activations(lower_bound, exchange, block, first_chunk)
                next_slot = first_slot + slot_step
                if const_expr(self.batch == 4):
                    next_head, next_chunk = head_start, next_slot % chunks
                else:
                    next_head, next_chunk = head_start + next_slot % heads, next_slot // heads
                if next_slot < last_slot:
                    preprocessing.prefetch_gate_and_beta(gate[0, next_head, start:stop, None],
                        beta[0, next_head, start:stop, None], next_chunk)
                score.prepare_score_operands(preprocessing, q[0, next_head, start:stop, None],
                    k[0, next_head, start:stop, None], next_chunk, next_slot < last_slot,
                    True, active_gate, gamma_ub)
                cube.compute_kkt_and_qkt(score, True)
                preprocessing.prepare_value_operands()
            for slot in range(first_slot, last_slot, slot_step):
                preprocessing.acquire_recurrent_operands(SUPPORTED_HEAD_DIM)
                next_slot = slot + slot_step
                if const_expr(self.batch == 4):
                    next_head, next_chunk = head_start, next_slot % chunks
                else:
                    next_head, next_chunk = head_start + next_slot % heads, next_slot // heads
                if next_slot < last_slot:
                    vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
                    preprocessing.load_chunk_inputs(q[0, next_head, start:stop, None],
                        k[0, next_head, start:stop, None], v[0, next_head, start:stop, None],
                        gate[0, next_head, start:stop, None], beta[0, next_head, start:stop, None],
                        next_chunk, preprocessing.ub_v_raw, first_chunk=False)
                packet = preprocessing.ub_recurrent_operands_nz
                _store_operand(qd, slot, packet, Q_DECAYED_OPERAND_INDEX, subblock)
                _store_operand(kr, slot, packet, K_RESTORED_OPERAND_INDEX, subblock)
                _store_operand(value, slot, packet, V_BETA_OPERAND_INDEX, subblock)
                mem_copy(tile_slice(gamma, (D_HALF, 1), (slot*2+subblock, 0)), gamma_ub)
                score.apply_beta_and_mask_kkt(preprocessing, cube)
                score.compute_diagonal_inverse16(cube, slot-first_slot)
                score.mask_and_publish_causal_qkt(publish=False)
                _store_scores(scores, slot, score.ub_mqk_nz, subblock)
                cube.compose_chunk_inverse64(packed_identity, first_chunk=slot == first_slot)
                if next_slot < last_slot:
                    active_gate = preprocessing.compute_norms_and_activations(lower_bound, exchange, block, next_chunk)
                    ahead_slot = next_slot + slot_step
                    if const_expr(self.batch == 4):
                        ahead_head, ahead_chunk = head_start, ahead_slot % chunks
                    else:
                        ahead_head, ahead_chunk = head_start + ahead_slot % heads, ahead_slot // heads
                    if ahead_slot < last_slot:
                        preprocessing.prefetch_gate_and_beta(gate[0, ahead_head, start:stop, None],
                            beta[0, ahead_head, start:stop, None], ahead_chunk)
                    score.prepare_score_operands(preprocessing, q[0, ahead_head, start:stop, None],
                        k[0, ahead_head, start:stop, None], ahead_chunk, ahead_slot < last_slot,
                        True, active_gate, gamma_ub)
                    cube.compute_kkt_and_qkt(score, True)
                inv_write = inv_ub.next_write()
                for lane in range_constexpr(2):
                    source = reinterpret(cube.resident_inv_l1,
                        layout=make_layout((2, PLANE_ELEMENTS)),
                        offset=lane*2*PLANE_ELEMENTS*2, data_format='nd')
                    mem_copy(inv_write, source, copy_options(dst_subblock=lane))
                dest = _workspace_planes(inverse, slot, CHUNK_SIZE)
                mem_copy(dest[subblock*2:(subblock+1)*2, None], inv_ub.next_read())
                inv_l0a = cube.load_inverse_to_l0a(cube.resident_inv_l1)
                cube.compute_weight(inv_l0a, preprocessing.operand_tiles[K_DECAYED_BETA_OPERAND_INDEX])
                mem_copy(_matrix_tile(weights, slot, SUPPORTED_HEAD_DIM), cube.l0c_o)
                if next_slot < last_slot:
                    preprocessing.prepare_value_operands()
            cube_sync_all()
            vec_sync_all()


class _TailOperands:
    def __init__(self, value_width):
        self.value_width = value_width
        self.q_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.k_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.value_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, value_width)), depth=2)
        self.inv_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.weights_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.operand_tiles = None

    def load(self, slot, qd, kr, value, inverse, weights, scores, value_start, gamma, gamma_ub, subblock):
        width = self.value_width
        mem_copy(_l1_planes(self.q_l1.next_write(), SUPPORTED_HEAD_DIM),
                 _workspace_planes(qd, slot, SUPPORTED_HEAD_DIM))
        mem_copy(_l1_planes(self.k_l1.next_write(), SUPPORTED_HEAD_DIM),
                 _workspace_planes(kr, slot, SUPPORTED_HEAD_DIM))
        value_planes = _workspace_planes(value, slot, SUPPORTED_HEAD_DIM)
        begin = value_start // DIAGONAL_BLOCK_SIZE
        mem_copy(_l1_planes(self.value_l1.next_write(), width),
                 value_planes[begin:begin + width // DIAGONAL_BLOCK_SIZE, None])
        mem_copy(_l1_planes(self.inv_l1.next_write(), CHUNK_SIZE), _workspace_planes(inverse, slot, CHUNK_SIZE))
        mem_copy(self.weights_l1.next_write(), _matrix_tile(weights, slot, SUPPORTED_HEAD_DIM))
        mem_copy(_l1_planes(self.mqk_l1.next_write(), CHUNK_SIZE), _workspace_planes(scores, slot, CHUNK_SIZE))
        gamma_column = reinterpret(gamma_ub.next_write(), layout=make_layout((D_HALF, 1)), data_format='nd')
        mem_copy(gamma_column, tile_slice(gamma, (D_HALF, 1), (slot * 2 + subblock, 0)))

    def acquire(self):
        self.operand_tiles = [self.q_l1.next_read(), self.k_l1.next_read(), None, self.value_l1.next_read()]


@kernel(profile=ProfileSpec(name='flash_kda_dev_consume_tail', op_type='FlashKDADev'))
class ConsumePersistentTail:
    def __init__(self, batch):
        self.batch = batch
        self.value_width = {3: 16, 4: 64, 6: 32}[batch]

    def __call__(self, q: Tensor, v: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, weights: Tensor,
                 scores: Tensor, value: Tensor, inverse: Tensor, out: Tensor,
                 initial: Tensor, final: Tensor, metadata: Tensor, scale: float, lower_bound: float):
        heads = persistent_tail_head_count(q, v, initial, metadata, scale, lower_bound,
                                           get_block_num(), self.batch, kr.shape[0] // CHUNK_SIZE)
        if heads > 0:
            width = self.value_width
            splits = SUPPORTED_HEAD_DIM // width
            block = get_block_idx()
            subblock = get_subblock_id()
            head_slot = block // splits
            record = _tail_record(metadata, heads)
            if const_expr(self.batch == 4):
                record += head_slot * CHUNK_TASK_WORDS
            start = metadata[record + CHUNK_TASK_TOKEN_START]
            length = dtypes.int64(metadata[record + CHUNK_TASK_LENGTH])
            batch = metadata[record + CHUNK_TASK_BATCH]
            chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
            head = metadata[record + CHUNK_TASK_VALUE_HEAD]
            if const_expr(self.batch == 4):
                first_slot = head_slot * chunks
                slot_step = 1
            else:
                head += head_slot
                first_slot = head_slot
                slot_step = heads
            value_start = block % splits * width
            value_stop = value_start + width
            seq_out = out[0, head, start:start + length, value_start:value_stop]
            operands = _TailOperands(width)
            cube = ChunkMatmul()
            cube.w_l1 = operands.weights_l1
            cube.has_tail = True
            cube.sequence_length = length
            state = RecurrentStateUpdate(subblock)
            state_nz = state.snapshot_buffer(width)
            state.load(initial[batch, head, value_start:value_stop, None], width, state_nz)
            operands.load(first_slot, qd, kr, value, inverse, weights, scores,
                          value_start, gamma, state.gamma_ub, subblock)
            for chunk in range(chunks):
                if chunk + 1 < chunks:
                    operands.load(first_slot + (chunk + 1) * slot_step, qd, kr, value, inverse,
                                  weights, scores, value_start, gamma, state.gamma_ub, subblock)
                operands.acquire()
                inv_l0a = cube.load_inverse_to_l0a(operands.inv_l1.next_read())
                cube.compute_u_pre(inv_l0a, operands.operand_tiles[V_BETA_OPERAND_INDEX], width)
                cube.compute_w_state_and_q_state(operands, state, width)
                cube.compute_output_and_state_delta(operands, state, operands.mqk_l1, seq_out, chunk, width)
                state.update_recurrent_state(state_nz, width)
                if chunk + 1 < chunks:
                    state.publish_state_snapshot(state_nz, width)
            state.store(final[batch, head, value_start:value_stop, None], width)
            cube_sync_all()
            vec_sync_all()
