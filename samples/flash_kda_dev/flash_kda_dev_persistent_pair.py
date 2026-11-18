# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Interleave two resident heads per AIC for packed four- or five-sequence cases."""

from cannbotdsl import ProfileSpec, Tensor, dtypes
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.sync import cube_sync_all, vec_sync_all

from .flash_kda_dev_metadata import (
    ABI_VERSION, CHUNK_TASK_BATCH, CHUNK_TASK_LENGTH, CHUNK_TASK_TOKEN_START,
    CHUNK_TASK_WORDS, HEADER_ABI_VERSION, HEADER_BATCH, HEADER_CHUNK_TASK_NUM,
    HEADER_CORE_NUM, HEADER_MAGIC, HEADER_STATUS, HEADER_TEMPLATE, HEADER_WORDS,
    MAGIC, MAX_AIC_CORES, STATUS_OK, TEMPLATE_PERSISTENT,
)
from .flash_kda_dev_persistent import (
    ChunkMatmul, GateWeightedScoresAndDiagonalInverse, L2NormAndActivate,
    RecurrentStateUpdate, run_interleaved_head_group,
)


@kernel(profile=ProfileSpec(name='flash_kda_dev_pair', op_type='FlashKDADev'))
class PairPersistent:
    def __init__(self, batch=5):
        assert batch in (4, 5)
        self.batch = batch

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, gate: Tensor, beta: Tensor,
                 initial: Tensor, final: Tensor, out: Tensor, identity: Tensor,
                 exchange: Tensor, metadata: Tensor, scale: float, bound: float):
        if (get_block_num() == 32 and metadata[HEADER_CORE_NUM] == 32
                and metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI_VERSION] == ABI_VERSION
                and metadata[HEADER_STATUS] == STATUS_OK
                and metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT
                and metadata[HEADER_BATCH] == self.batch and metadata[HEADER_CHUNK_TASK_NUM] == self.batch * 12
                and q.shape[1] == 12 and v.shape[0] == 1 and v.shape[1] == 12):
            block, lane = get_block_idx(), get_subblock_id()
            pre = L2NormAndActivate(lane, fused_pack=True, interleaved=True,
                                   gate_slots=2, qk_slots=2)
            pre.scale = scale
            state = RecurrentStateUpdate(lane, pre.ub_operand_staging, resident_heads=2)
            cube = ChunkMatmul()
            score = GateWeightedScoresAndDiagonalInverse(lane, pre)
            packed = cube.prepare_packed64_identity_l1(identity)
            cube.zero_fp16_l1(cube.zero_l1)
            if block < self.batch * 6:
                # Each sequence has six pairs. Metadata is ordered by sequence
                # cost, so load its actual storage position and state batch.
                sequence = block // 6
                record = HEADER_WORDS + MAX_AIC_CORES + sequence * 12 * CHUNK_TASK_WORDS
                start = metadata[record + CHUNK_TASK_TOKEN_START]
                length = dtypes.int64(metadata[record + CHUNK_TASK_LENGTH])
                batch = metadata[record + CHUNK_TASK_BATCH]
                stop = start + length
                run_interleaved_head_group(
                    pre, state, cube, score,
                    q[0, None, start:stop, None], k[0, None, start:stop, None],
                    v[0, None, start:stop, None], gate[0, None, start:stop, None],
                    beta[0, None, start:stop, None], initial[batch, None, None, None],
                    final[batch, None, None, None], out[0, None, start:stop, None],
                    packed, exchange, block, block % 6 * 2, 1, length, bound, True,
                    heads=2, early_gate=True, gate_after_qk_front=True)
            cube_sync_all()
            vec_sync_all()
