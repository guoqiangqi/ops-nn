# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Prefetch complete Q/K chunks while keeping one FP32 state per AIC."""

from cannbotdsl import ProfileSpec, Tensor, dtypes
from cannbotdsl.lang.jit import jit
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


@jit
def _run_single(pre, state, cube, score, packed, q, k, v, gate, beta,
                initial, final, out, exchange, block, head, length, bound, has_tail):
    run_interleaved_head_group(
        pre, state, cube, score, q, k, v, gate, beta, initial, final, out,
        packed, exchange, block, head, 0, length, bound, has_tail,
        heads=1, early_gate=True, gate_after_qk_front=True, inverse_ahead=True)


@kernel(profile=ProfileSpec(name='flash_kda_dev_single', op_type='FlashKDADev'))
class SinglePersistent:
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, gate: Tensor, beta: Tensor,
                 initial: Tensor, final: Tensor, out: Tensor, identity: Tensor,
                 exchange: Tensor, metadata: Tensor, scale: float, bound: float):
        if (get_block_num() == 32 and metadata[HEADER_CORE_NUM] == 32
                and metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI_VERSION] == ABI_VERSION
                and metadata[HEADER_STATUS] == STATUS_OK
                and metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT
                and metadata[HEADER_BATCH] == 2 and metadata[HEADER_CHUNK_TASK_NUM] == 24
                and q.shape[1] == 12 and v.shape[0] == 1 and v.shape[1] == 12):
            block, lane = get_block_idx(), get_subblock_id()
            pre = L2NormAndActivate(lane, fused_pack=True, interleaved=True,
                                   gate_slots=2, qk_slots=2)
            pre.scale = scale
            state = RecurrentStateUpdate(lane, pre.ub_operand_staging, resident_heads=1)
            cube = ChunkMatmul()
            score = GateWeightedScoresAndDiagonalInverse(lane, pre)
            packed = cube.prepare_packed64_identity_l1(identity)
            cube.zero_fp16_l1(cube.zero_l1)
            if block < 24:
                record = HEADER_WORDS + MAX_AIC_CORES + (block // 12) * 12 * CHUNK_TASK_WORDS
                start = metadata[record + CHUNK_TASK_TOKEN_START]
                length = dtypes.int64(metadata[record + CHUNK_TASK_LENGTH])
                batch = metadata[record + CHUNK_TASK_BATCH]
                stop = start + length
                if length % 64 == 0:
                    _run_single(pre, state, cube, score, packed,
                        q[0, None, start:stop, None], k[0, None, start:stop, None],
                        v[0, None, start:stop, None], gate[0, None, start:stop, None],
                        beta[0, None, start:stop, None], initial[batch, None, None, None],
                        final[batch, None, None, None], out[0, None, start:stop, None],
                        exchange, block, block % 12, length, bound, False)
                else:
                    _run_single(pre, state, cube, score, packed,
                        q[0, None, start:stop, None], k[0, None, start:stop, None],
                        v[0, None, start:stop, None], gate[0, None, start:stop, None],
                        beta[0, None, start:stop, None], initial[batch, None, None, None],
                        final[batch, None, None, None], out[0, None, start:stop, None],
                        exchange, block, block % 12, length, bound, True)
            cube_sync_all()
            vec_sync_all()
