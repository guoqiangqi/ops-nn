# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Balance the packed seven-sequence schedule across all 32 AICs."""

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
def _run_group(pre, state, cube, score, packed, sequence, group, value_start, width,
               q, k, v, gate, beta, initial, final, out, exchange, metadata, bound, block):
    record = HEADER_WORDS + MAX_AIC_CORES + sequence * 12 * CHUNK_TASK_WORDS
    start = metadata[record + CHUNK_TASK_TOKEN_START]
    length = dtypes.int64(metadata[record + CHUNK_TASK_LENGTH])
    batch = metadata[record + CHUNK_TASK_BATCH]
    stop = start + length
    run_interleaved_head_group(
        pre, state, cube, score, q[0, None, start:stop, None], k[0, None, start:stop, None],
        v[0, None, start:stop, value_start:value_start + width],
        gate[0, None, start:stop, None], beta[0, None, start:stop, None],
        initial[batch, None, value_start:value_start + width, None],
        final[batch, None, value_start:value_start + width, None],
        out[0, None, start:stop, value_start:value_start + width],
        packed, exchange, block, group * 3, 1, length, bound, True, width,
        early_gate=True, gate_after_qk_front=True, inverse_ahead=True)


@kernel(profile=ProfileSpec(name='flash_kda_dev_balanced', op_type='FlashKDADev'))
class BalancedPersistent:
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, gate: Tensor, beta: Tensor,
                 initial: Tensor, final: Tensor, out: Tensor, identity: Tensor,
                 exchange: Tensor, metadata: Tensor, scale: float, bound: float):
        if (get_block_num() == 32 and metadata[HEADER_CORE_NUM] == 32
                and metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI_VERSION] == ABI_VERSION
                and metadata[HEADER_STATUS] == STATUS_OK
                and metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT
                and metadata[HEADER_BATCH] == 7 and metadata[HEADER_CHUNK_TASK_NUM] == 84
                and q.shape[1] == 12 and v.shape[0] == 1 and v.shape[1] == 12):
            block, lane = get_block_idx(), get_subblock_id()
            pre = L2NormAndActivate(lane, fused_pack=True, interleaved=True,
                                    gate_slots=2, split_scores=True)
            pre.scale = scale
            state = RecurrentStateUpdate(lane, pre.ub_operand_staging)
            cube = ChunkMatmul()
            score = GateWeightedScoresAndDiagonalInverse(lane, pre, split_scores=True)
            packed = cube.prepare_packed64_identity_l1(identity)
            cube.zero_fp16_l1(cube.zero_l1)
            # Metadata stores heads in sequence-cost order. Six sequences use
            # four AICs each; the last sequence uses eight value-sliced AICs.
            if block < 24:
                _run_group(pre, state, cube, score, packed, block // 4, block % 4, 0, 128,
                           q, k, v, gate, beta, initial, final, out, exchange, metadata, bound, block)
            else:
                offset = block - 24
                _run_group(pre, state, cube, score, packed, 6, offset // 2, offset % 2 * 64, 64,
                           q, k, v, gate, beta, initial, final, out, exchange, metadata, bound, block)
            cube_sync_all()
            vec_sync_all()
