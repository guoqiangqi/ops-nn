# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Distribute the last partial wave of persistent head tasks."""

from cannbotdsl import Buffer, MemLoc, PIPE, ProfileSpec, Tensor, dtypes, make_layout
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import cube_sync_all, vec_sync_all, vec_sync_notify
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import reinterpret, tile_slice

from .flash_kda_dev_metadata import (
    CHUNK_TASK_BATCH, CHUNK_TASK_LENGTH, CHUNK_TASK_TOKEN_START, CHUNK_TASK_VALUE_HEAD,
    CHUNK_TASK_WORDS, HEADER_CHUNK_TASK_NUM, HEADER_WORDS, MAX_AIC_CORES,
)
from .flash_kda_dev_persistent import (
    CHUNK_SIZE, DIAGONAL_BLOCK_SIZE, D_HALF, SUPPORTED_HEAD_DIM,
    K_DECAYED_BETA_OPERAND_INDEX, K_RESTORED_OPERAND_INDEX, Q_DECAYED_OPERAND_INDEX,
    V_BETA_OPERAND_INDEX, ChunkMatmul, GateWeightedScoresAndDiagonalInverse,
    L2NormAndActivate, RecurrentStateUpdate, persistent_tail_head_count,
)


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
