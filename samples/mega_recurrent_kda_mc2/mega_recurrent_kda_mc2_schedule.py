# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TP 调度、流水编排与内核定义。"""

from __future__ import annotations
import cannbotdsl
import math
from cannbotdsl import MemLoc, PIPE, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import cube_sync_all, cube_sync_block_arrive, cube_sync_block_wait, global_sync_all, onchip_rewind, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, reinterpret, tile_slice
from typing import NamedTuple
if __package__:
    from .mega_recurrent_kda_mc2_backend import PartialWindowGateProjection, PartialWindowHeadStreamOutput, KDA_STATE_KEY_UNROLL, KDA_STATE_UPDATE_UNROLL, GridScheduleBackendOperations, OutputGateStage, OutputProjectionStage, RecurrentKDAStage, RecurrentStage, S4PipelinedBackendSchedule, SequenceRecurrentStage, TP16S4BackendSchedule, TP4BackendSchedule, TP4HeadPanelBackend, TP4S4BackendSchedule, TP4TPScheduleBackendOperations, TP8BackendSchedule, TP8HeadPanelBackend, TP8TPScheduleBackendOperations, _DelayedGateProjection, _HeadStreamOutput, _RawGateContext, _RawRecurrentContext, _TiledOutputProjectionStage, _head_stream_persistent_raw_round, _run_raw_recurrent_item, _store_raw_gated_item, publish_batch_group_vector_grid_to_cube, publish_vector_grid_to_cube, run_recurrent_wave, run_s4_raw_item
    from .mega_recurrent_kda_mc2_common import BETA_TILE, BATCH_TILE, CONV_KERNEL, D, HIDDEN_SIZE, MODEL_HEAD_COUNT, OPROJ_KC, OPROJ_KS, QKV_PANEL_COUNT, ReplayPool, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, Schedule, _DecayWorkspace, _decay_data, _QKWorkspace, _qk_data, _qk_tile, _qk_view, TILE, TP16_HEADS, TP16_TP_DEGREE, TP4_HEADS, TP4_TP_DEGREE, TP8_HEADS, TP8_TP_DEGREE, _CheckpointPool, _ConvPool, _checkpoint_batches, _checkpoint_head, replay_batches
    from .mega_recurrent_kda_mc2_frontend import PartialWindowProjectionScheduleMXFP8Dequant, PartialWindowProjectionSchedule, TP8PairHeadWaveMXFP8Dequant, TP8PairHeadWaveBF16, Core32ProjectionSchedule, MultiCoreProjectionSchedule, ProjectionScheduleOperationsFrontendOperations, S4ProjectionScheduleFrontendOperations, S4ProjectionStage, SequenceConvStage, SequenceProjectionStage, TP16GridScheduleFrontendOperations, TP16S4AuxiliarySchedule, TP4AuxiliaryScheduleFrontendOperations, TP4GridScheduleFrontendOperations, TP4S4AuxiliarySchedule, TP8AuxiliaryScheduleFrontendOperations, TP8S4AuxiliarySchedule, TPScheduleFrontendOperations, TailMaskedCore32ProjectionSchedule
else:
    from mega_recurrent_kda_mc2_backend import PartialWindowGateProjection, PartialWindowHeadStreamOutput, KDA_STATE_KEY_UNROLL, KDA_STATE_UPDATE_UNROLL, GridScheduleBackendOperations, OutputGateStage, OutputProjectionStage, RecurrentKDAStage, RecurrentStage, S4PipelinedBackendSchedule, SequenceRecurrentStage, TP16S4BackendSchedule, TP4BackendSchedule, TP4HeadPanelBackend, TP4S4BackendSchedule, TP4TPScheduleBackendOperations, TP8BackendSchedule, TP8HeadPanelBackend, TP8TPScheduleBackendOperations, _DelayedGateProjection, _HeadStreamOutput, _RawGateContext, _RawRecurrentContext, _TiledOutputProjectionStage, _head_stream_persistent_raw_round, _run_raw_recurrent_item, _store_raw_gated_item, publish_batch_group_vector_grid_to_cube, publish_vector_grid_to_cube, run_recurrent_wave, run_s4_raw_item
    from mega_recurrent_kda_mc2_common import BETA_TILE, BATCH_TILE, CONV_KERNEL, D, HIDDEN_SIZE, MODEL_HEAD_COUNT, OPROJ_KC, OPROJ_KS, QKV_PANEL_COUNT, ReplayPool, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, Schedule, _DecayWorkspace, _decay_data, _QKWorkspace, _qk_data, _qk_tile, _qk_view, TILE, TP16_HEADS, TP16_TP_DEGREE, TP4_HEADS, TP4_TP_DEGREE, TP8_HEADS, TP8_TP_DEGREE, _CheckpointPool, _ConvPool, _checkpoint_batches, _checkpoint_head, replay_batches
    from mega_recurrent_kda_mc2_frontend import PartialWindowProjectionScheduleMXFP8Dequant, PartialWindowProjectionSchedule, TP8PairHeadWaveMXFP8Dequant, TP8PairHeadWaveBF16, Core32ProjectionSchedule, MultiCoreProjectionSchedule, ProjectionScheduleOperationsFrontendOperations, S4ProjectionScheduleFrontendOperations, S4ProjectionStage, SequenceConvStage, SequenceProjectionStage, TP16GridScheduleFrontendOperations, TP16S4AuxiliarySchedule, TP4AuxiliaryScheduleFrontendOperations, TP4GridScheduleFrontendOperations, TP4S4AuxiliarySchedule, TP8AuxiliaryScheduleFrontendOperations, TP8S4AuxiliarySchedule, TPScheduleFrontendOperations, TailMaskedCore32ProjectionSchedule
if __package__:
    from .mega_recurrent_kda_mc2_frontend import S4Auxiliary, S4Projection
    from .mega_recurrent_kda_mc2_common import _AIVBF16QKVWeight, _MXQKVWeight
else:
    from mega_recurrent_kda_mc2_frontend import S4Auxiliary, S4Projection
    from mega_recurrent_kda_mc2_common import _AIVBF16QKVWeight, _MXQKVWeight
if __package__:
    from .mega_recurrent_kda_mc2_backend import _recurrent_logical_batch, _s4_head_backend, _s4_prefetch_backend
else:
    from mega_recurrent_kda_mc2_backend import _recurrent_logical_batch, _s4_head_backend, _s4_prefetch_backend


VALID_CORES = (8, 16, 24, 28, 32)
MAIN_TEMPLATES = ((32, 384), (64, 384), (128, 384), (32, 256), (128, 256), (256, 256), (64, 256))

S4_DELAYED_ITEMS_PER_LANE = 6
S4_DELAYED_RAW_ROW_COUNT = S4_DELAYED_ITEMS_PER_LANE * S4_SEQUENCE_LENGTH
S4_GATE_PROJECTION_READY_FLAG = 6

HEAD_STREAM_BATCH_COUNT = 32
HEAD_STREAM_ROWS = HEAD_STREAM_BATCH_COUNT * S8_SEQUENCE_LENGTH
HEAD_STREAM_MIN_ROWS = 4 * HEAD_STREAM_ROWS
HEAD_STREAM_LANE_COUNT = 64
HEAD_STREAM_ROUNDS = TP8_HEADS * HEAD_STREAM_BATCH_COUNT // HEAD_STREAM_LANE_COUNT
GATE_PROJECTION_TASK_COUNT = 2 * TP8_HEADS

RECURRENT_CORES_PER_CORE_GROUP = 12
COMPACT_RECURRENT_CORE_COUNT = 2 * RECURRENT_CORES_PER_CORE_GROUP
COMPACT_CORES_PER_MODEL_BATCH = 24
DELAYED_GATE_TASK_COUNT = 4 * TP16_HEADS


class S4ShortRowConcurrentProjection:
    """Use one N256 wave and reserve two cores for Beta and fused Fa/Fb."""
    def __init__(self):
        self.bf16 = S4Projection(12, 256, short_row_buffers=True)
        self.dequant = S4Projection(12, 256, short_row_buffers=True, packed_dequant=True)
        self.auxiliary = TP8S4AuxiliarySchedule(12)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,packed_gated=None,publication=None):
        rows = x.shape[0]
        if const_expr(isinstance(wqkv, _MXQKVWeight)):
            self.dequant.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,rows,4)
        else:
            self.bf16.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,rows,4)
        if get_block_idx() == 30:
            self.auxiliary.beta_panel(beta,x,wbeta,0,rows,4)
        if get_block_idx() == 31:
            self.auxiliary.decay_panel(decay,x,wa,wb,0,rows,4)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        _s4_head_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps, packed_gated=packed_gated, publication=publication)


class S4TP8Stage:
    def __init__(self):
        self.main384 = S4Projection(12,384)
        self.main256 = S4Projection(12,256)
        self.aux = S4Auxiliary(12)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,main_rows,width,policy,aux_rows,publish_rows,
        packed_gated=None,publication=None):
        policy = dtypes.int32(policy)
        if width == 384:
            self.main384.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,main_rows,policy)
        else:
            self.main256.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,main_rows,policy)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0]//main_rows
        if x.shape[0]%main_rows != 0:
            groups = 1
        tasks = groups*12
        if width == 256:
            tasks = groups*18
        self.aux.rotate = dtypes.int32(1)
        self.aux.offset = tasks%get_block_num()
        self.aux.execute(decay,beta,fa,x,wa,wb,wbeta,aux_rows)
        onchip_rewind(reset_sync_id=True)
        if x.shape[0] <= 256:
            _s4_head_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,
                             packed_gated=packed_gated,publication=publication)
        elif publish_rows == 256:
            _s4_prefetch_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,256,
                                 packed_gated=packed_gated,publication=publication)
        else:
            _s4_prefetch_backend(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,128,
                                 packed_gated=packed_gated,publication=publication)


class _MainGeometry(NamedTuple):
    cost: int
    jobs: int
    rounds: int
    input_bytes: int
    weight_bytes: int
    padded_rows: int


def main_geometry(rows, heads, cores, tile_m, tile_n):
    """平衡各核的行计算量与重复投影准备开销。

    每个波次按一个 head 宽度计入准备开销。N384 要求完整的行分块；
    N256 对最后一个行分块使用掩码。字节数表示逻辑搬运量的估计值。
    """
    groups = (rows + tile_m - 1) // tile_m
    jobs = groups * (4 * heads * D // tile_n)
    rounds = (jobs + cores - 1) // cores
    a_bytes = jobs * tile_m * HIDDEN_SIZE * 2
    w_bytes = groups * 4 * heads * D * HIDDEN_SIZE * 2
    cost = rounds * (tile_m + D)
    if tile_n == 384 and rows % tile_m:
        cost = 1 << 60
    return _MainGeometry(cost, jobs, rounds, a_bytes, w_bytes, groups * tile_m)


def _tile_rows(rows, tile_rows, ragged):
    return min(tile_rows, 1 << (rows - 1).bit_length()) if ragged else math.gcd(rows, tile_rows)


class _S4StagedPipeline:
    """三个阶段对象由各 TP 创建，统一维护阶段间的同步边界。"""

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, rows, width, policy, output_rows):
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc, rows, width, policy)
        if const_expr(self.main.num_heads == TP8_HEADS):
            global_sync_all()
        else:
            cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, fa, x, wa, wb, wbeta, output_rows, policy)
        self.backend.execute(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias,
            initial, replay_u, replay_k, replay_decay, scale, lower, eps, output_rows, policy)


TP4_SHORT_SCHEDULE = {
    'main_rows': 32,
    'main_width': 384,
    'auxiliary_rows': 32,
    'main_weight_l2_cache_ctl': 4,
    'state_store_l2_cache_ctl': 0,
    'state_load_l2_cache_ctl': 2,
    'fa_width': 64,
}


TP4_LARGE_SCHEDULE = {
    'ragged_output': True,
    'ragged_main': True,
    'main_rows': 256,
    'auxiliary_rows': 0,
    'main_width': 256,
    'split_fb': True,
    'publish_rows': 128,
    'resident_output_weight': True,
    'state_update_unroll': 2,
    'main_weight_l2_cache_ctl': 0,
    'state_store_l2_cache_ctl': 4,
    'state_load_l2_cache_ctl': 2,
}


class TP4GridSchedule(TP4GridScheduleFrontendOperations):
    """使用编译期分支配置，并共用一套 KDA 波次调度。"""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes <= cannbotdsl.get_mem_size('l1')
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object


class TP4TPSchedule(TPScheduleFrontendOperations, TP4TPScheduleBackendOperations, TP4GridSchedule):
    def __init__(
        self,
        num_heads,
        rows,
        auxiliary_rows,
        publish_rows,
        config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = S8_SEQUENCE_LENGTH


class TP4ProjectionScheduleOperations(ProjectionScheduleOperationsFrontendOperations, TP4TPSchedule):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""

    def __init__(
        self,
        heads,
        rows,
        width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows


class TP4AuxiliarySchedule(TP4AuxiliaryScheduleFrontendOperations, TP4TPSchedule):
    def __init__(
        self,
        heads,
        rows):
        super().__init__(heads, 32, rows, 64, Schedule(split_fb=True))
        self.heads = heads


class TP4S4ProjectionSchedule(S4ProjectionScheduleFrontendOperations, TP4ProjectionScheduleOperations):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        super().__init__(heads, 128, 384)
        self.seq_len = S4_SEQUENCE_LENGTH


class TP4S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads):
        self.main = TP4S4ProjectionSchedule(heads)
        self.auxiliary = TP4S4AuxiliarySchedule(heads)
        self.backend = TP4S4BackendSchedule(heads)


class TP4PhaseSchedule(TP4TPSchedule):
    """保留经过实测的输出分块几何，并共用运行时缓存控制。"""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy


class _TP4S8Core32Stage:
    def __init__(self):
        self.head_backend = TP4HeadPanelBackend(TP4_HEADS)
        self.main384 = Core32ProjectionSchedule(TP4_HEADS, 128, 384)
        self.main256 = Core32ProjectionSchedule(TP4_HEADS, 256, 256)
        self.aux0 = TP4TPSchedule(TP4_HEADS, 128, 32, 64, Schedule(fa_width=64))
        self.aux1 = TP4TPSchedule(TP4_HEADS, 128, 32, 64, Schedule(fa_width=128))
        self.back0 = TP4PhaseSchedule(
            TP4_HEADS, 128, 64, 32, Schedule(publish_rows=32, ragged_output=False))
        self.back1 = TP4PhaseSchedule(
            TP4_HEADS, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back2 = TP4PhaseSchedule(
            TP4_HEADS, 128, 64, 128, Schedule(publish_rows=128, ragged_output=True))
        self.back3 = TP4PhaseSchedule(
            TP4_HEADS, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps):
        mb = replay_decay.indices.shape[0] // 4
        main_policy = dtypes.int32(4)
        if mb > 8:
            main_policy = dtypes.int32(0)
        store_policy = dtypes.int32(0)
        if mb >= 4:
            store_policy = dtypes.int32(4)
        load_policy = dtypes.int32(2)
        main_rows = 256
        if mb == 1:
            main_rows = 32
        elif mb == 2:
            main_rows = 64
        elif mb == 3 or mb == 4:
            main_rows = 128
        use384 = mb == 1 or mb == 2 or mb == 4
        # 对齐的 M128/N384 分块能够形成完整的投影波次。
        if mb >= 8 and out.shape[0] % 128 == 0:
            main_rows = 128
            use384 = True
        self.main256.main_policy = main_policy
        self.main256.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, TP4_HEADS, main_rows, not use384)
        self.main384.main_policy = main_policy
        self.main384.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, TP4_HEADS, main_rows, use384)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux0.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
                replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb == 2 or mb == 4:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)
        elif mb == 3 or mb >= 16:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)
        else:
            self.back3.store_policy = store_policy
            self.back3.load_policy = load_policy
            self.back3.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)


class TP4DelayedProjectionSchedule:
    """对完整的大行块重叠执行门控投影与递推。"""

    def __init__(self, heads):
        self.heads = heads
        self.zrows = 128
        self.publish_rows = 128
        self.window_rows = self.publish_rows
        self.minimum_rows = 4 * self.publish_rows
        self.main = Core32ProjectionSchedule(heads, 128, 384)
        self.main.projection_groups = heads
        self.aux = TP4TPSchedule(heads, 128, 32, 128, Schedule(publish_rows=128))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.main.main_policy = dtypes.int32(0)
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, self.heads, 128)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        for chunk in range(x.shape[0] // self.publish_rows):
            config = Schedule(state_load_l2_cache_ctl=2)
            recurrent = RecurrentStage(128, self.heads, config, state_buffer_depth=1, preactivated_beta=beta.dtype == dtypes.float32, preactivated_decay=_decay_data(decay).dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
            output_gate = OutputGateStage()
            raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((ceil_div(self.publish_rows // 8 * self.heads, 64) * 8, 128)))
            gate_context = _RawGateContext(q, gate, raw, eps)
            zstage = _DelayedGateProjection(self.zrows, 0, 0, row_capacity=self.zrows)
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
            for ztask in range(get_block_idx(), self.publish_rows // self.zrows * self.heads, get_block_num()):
                head = ztask // (self.publish_rows // self.zrows)
                rowpart = ztask % (self.publish_rows // self.zrows)
                zstage.project_to_gm(tile_slice(x, (self.zrows, HIDDEN_SIZE), (chunk * (self.publish_rows // self.zrows) + rowpart, 0)), wz, tile_slice(gate, (self.zrows, 128), (chunk * (self.publish_rows // self.zrows) + rowpart, head)), head, 56)
            first = get_block_idx() * 2 + get_subblock_id()
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            onchip_rewind(reset_sync_id=True)
            output = OutputProjectionStage(256, self.publish_rows, kc=256, tiles_per_core=1, resident_weight=False, row_capacity=self.publish_rows, num_heads=self.heads)
            output.project(out, q, wo, self.heads, chunk)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)


class S4GateProjection(_DelayedGateProjection):
    """仅计算逻辑有效 M48/M64 行的 Z 投影，不分配仅用于类型转换的 Vector 缓冲区。"""

    matmul_hidden = S4ProjectionStage.matmul_hidden
    accumulate_panel = S4ProjectionStage.accumulate_panel


class S4DelayedGateSchedule:
    """TP4 模型 batch 为 3/4、使用 32 AIC 时，在 UB 中重叠执行 Z 投影与递推。"""

    def __init__(self):
        self.main = TP4S4ProjectionSchedule(TP4_HEADS)
        self.auxiliary = TP4S4AuxiliarySchedule(TP4_HEADS)
        self.backend = TP4S4BackendSchedule(TP4_HEADS)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, rows, width, policy, output_rows):
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc,
            rows, width, policy, qkv_only=True)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, fa, x, wa, wb, wbeta, output_rows, policy)
        # Cube 生成 Z 时，配对 Vector 引擎保留 KDA 的 FP32 原始输出。
        # B12/B16、N24 时，每个 AIV 最多处理六个任务，即 24 行。
        projection = S4GateProjection(x.shape[0], 0, 4, row_capacity=64)
        for head in range(get_block_idx(), TP4_HEADS, get_block_num()):
            projection.project_to_gm(x, wz, gate[None, head * 128:(head + 1) * 128], head, 56)
        raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((S4_DELAYED_RAW_ROW_COUNT, 128)))
        recurrent = RecurrentStage(128, TP4_HEADS, Schedule(state_load_l2_cache_ctl=4), preactivated_beta=beta.dtype == dtypes.float32, preactivated_decay=_decay_data(decay).dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
        output_gate = OutputGateStage()
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial,
            replay_u, replay_k, replay_decay, scale, lower)
        first = get_block_idx() * 2 + get_subblock_id()
        for item in range(first, replay_u.indices.shape[0] * TP4_HEADS, 64):
            run_s4_raw_item(recurrent, context, item // TP4_HEADS, item % TP4_HEADS, raw, item)
        # 配对 Vector 加载门控数据前，先完成全部 Cube Z 写入。
        # 这些标志仅用于 S4 分支，不改变 S8 的同步协议。
        cube_sync_block_arrive(PIPE.FIXPIPE, S4_GATE_PROJECTION_READY_FLAG, mode=0)
        cube_sync_block_wait(PIPE.S, S4_GATE_PROJECTION_READY_FLAG, mode=0)
        cube_sync_block_arrive(PIPE.FIXPIPE, 7, mode=2)
        vec_sync_block_wait(PIPE.S, 7, mode=2)
        for item in range(first, replay_u.indices.shape[0] * TP4_HEADS, 64):
            batch = item // TP4_HEADS
            head = item % TP4_HEADS
            output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 4, head)))
            for token in range(4):
                if token + 1 < 4:
                    output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 4 + token + 1, head)))
                output_gate.apply_and_store(_qk_tile(q, (1, 128), (batch * 4 + token, head), 1, 128),
                    eps, tile_slice(raw, (1, 128), (item // 64 * 4 + token, 0)))
        publish_vector_grid_to_cube(3, 4, ack_flag=5)
        onchip_rewind(reset_sync_id=True)
        self.backend.project_output(out, q, wo, output_rows, policy)
        global_sync_all()


def _tp4_intermediate_schedule(num_heads, model_batch):
    rows = model_batch * (MODEL_HEAD_COUNT // num_heads) * S8_SEQUENCE_LENGTH
    if rows <= 128 and rows & (rows - 1) == 0:
        options = dict(main_rows=128, main_width=384)
    else:
        # 递推工作占主导时，TP8 按较小的数据块发布结果。
        publish_rows = 256
        options = dict(main_rows=256, main_width=256, ragged_main=True, ragged_output=True,
            publish_rows=publish_rows)
    physical_rows = _tile_rows(rows, options["main_rows"], options.get("ragged_main"))
    options["main_weight_l2_cache_ctl"] = 0 if rows > physical_rows else 4
    options["state_store_l2_cache_ctl"] = 4 if model_batch >= 4 else 0
    return Schedule(**options)


def _tp4_default_schedule(num_heads, model_batch):
    """根据 TP 和模型 batch 选择分块与缓存策略。"""
    if num_heads != TP4_HEADS or not 1 <= model_batch <= 32:
        raise ValueError(f"requires N={TP4_HEADS} and model_batch=1..32")
    if model_batch > 16:
        return Schedule(**TP4_LARGE_SCHEDULE)
    if model_batch in (1, 16):
        options = TP4_SHORT_SCHEDULE if model_batch == 1 else TP4_LARGE_SCHEDULE
        return Schedule(**options)
    return _tp4_intermediate_schedule(num_heads, model_batch)


def _tp4_select_main(rows, heads, cores):
    if heads != TP4_HEADS or cores not in VALID_CORES:
        raise ValueError("unsupported heads or AIC quota")
    return min(range(len(MAIN_TEMPLATES)), key=lambda i: main_geometry(rows, heads, cores, *MAIN_TEMPLATES[i]).cost)


def _tp4_core32_geometry(model_batch, heads, rows):
    config = _tp4_default_schedule(heads, model_batch)
    aligned = model_batch >= 8 and rows % 128 == 0
    return dict(main_m=128 if aligned else _tile_rows(rows, config.main_rows, config.ragged_main),
        main_n=384 if aligned else config.main_width,
        auxiliary_rows=math.gcd(rows, config.auxiliary_rows or (MODEL_HEAD_COUNT // heads) * S8_SEQUENCE_LENGTH),
        publish_rows=_tile_rows(rows, config.publish_rows, config.ragged_output))


def _tp4_core32_plan(model_batch, tp):
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    geometry = _tp4_core32_geometry(model_batch, heads, rows)
    lanes = 64
    return dict(model_batch=model_batch, tp=tp, cores=32, rows=rows, heads=heads, main_id=-1, **geometry,
        main_geometry=main_geometry(rows, heads, 32, geometry["main_m"], geometry["main_n"]),
        kda_waves=(MODEL_HEAD_COUNT * model_batch + lanes - 1) // lanes, vector_lanes=lanes, output_width=256,
        output="nb_head_panels" if model_batch == 1 else (
            "measured32_stream"),
        mode="specialized32")


def _tp4_output_policy(rows, heads, cores):
    if rows * heads == 768:
        return "nb_head_panels"
    if rows in (32, 64):
        return "short32" if rows == 32 else "short64"
    return "stream256_r128"


def _tp4_plan(model_batch, tp, cores):
    if tp != TP4_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError("requires TP4, model batch 1..32, AIC 8/16/24/28/32")
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    if cores == 32:
        return _tp4_core32_plan(model_batch, tp)
    i = _tp4_select_main(rows, heads, cores)
    m, n = MAIN_TEMPLATES[i]
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_id=i, main_m=m, main_n=n,
        main_geometry=main_geometry(rows, heads, cores, m, n),
        kda_waves=(MODEL_HEAD_COUNT * model_batch + 2 * cores - 1) // (2 * cores), auxiliary_rows=math.gcd(rows, 128),
        output=_tp4_output_policy(rows, heads, cores), weight_policy=0 if rows > m else 4)


class TP4S8DefaultStage:

    def __init__(self, heads):
        self.heads = heads
        self.main384 = MultiCoreProjectionSchedule(heads, 128, 384)
        self.main256 = MultiCoreProjectionSchedule(heads, 256, 256)
        self.aux32 = TP4AuxiliarySchedule(heads, 32)
        self.aux64 = TP4AuxiliarySchedule(heads, 64)
        self.aux128 = TP4AuxiliarySchedule(heads, 128)
        self.backend = TP4BackendSchedule(heads)
        self.head_backend = TP4HeadPanelBackend(heads)
        self.fast32 = _TP4S8Core32Stage()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        if get_block_num() == 32:
            self.fast32.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps)
        else:
            n = self.heads
            logical_rows = plan_rows
            if plan_width == 384:
                self.main384.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            else:
                self.main256.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if x.shape[0] % 128 == 0:
                self.aux128.execute(decay, beta, fa, x, wa, wb, wbeta)
            elif x.shape[0] % 64 == 0:
                self.aux64.execute(decay, beta, fa, x, wa, wb, wbeta)
            else:
                self.aux32.execute(decay, beta, fa, x, wa, wb, wbeta)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if replay_decay.indices.shape[0] * n == MODEL_HEAD_COUNT:
                self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog[0:n,], bias[0:n, None], initial, replay_u, replay_k, replay_decay, scale, lower, eps)
            else:
                self.backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps, wbeta)
        global_sync_all()


class TP4S8Dispatch(TP4S8DefaultStage):

    def __init__(self, heads):
        super().__init__(heads)
        self.delayed = TP4DelayedProjectionSchedule(heads)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream):
        q = q.view((q.shape[0], self.heads * TILE))
        k = k.view((k.shape[0], self.heads * TILE))
        v = v.view((v.shape[0], self.heads * TILE))
        decay = decay.view((decay.shape[0], self.heads * TILE))
        gate = gate.view((gate.shape[0], self.heads * TILE))
        beta = beta.view((beta.shape[0], ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE))
        alog = alog.view((self.heads,))
        bias = bias.view((self.heads, TILE))
        conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
        wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
        if get_block_num() == 32 and x.shape[0] % self.delayed.window_rows == 0 and (x.shape[0] >= self.delayed.minimum_rows):
            self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            global_sync_all()
        else:
            TP4S8DefaultStage.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)


def _tp4_plan_s4(model_batch, tp, cores):
    """采用保守的源码调度策略，不依赖实测性能查找表。"""
    if tp != TP4_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError('S4 requires TP4, model batch 1..32, AIC 8/16/24/28/32')
    total_rows = model_batch * tp * S4_SEQUENCE_LENGTH
    main_rows = math.gcd(total_rows, 128)
    width = 384
    if total_rows >= 512 and total_rows % 256 == 0:
        main_rows, width = 256, 256
    template = 0
    if cores == 32 and model_batch in (3, 4):
        template = 2
    return dict(main_rows=main_rows, width=width,
        policy=4 if total_rows <= 128 else 0, template=template)


class TP4TPOptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence):
        self.sequence = sequence
        if sequence == S8_SEQUENCE_LENGTH:
            self.stage = TP4S8Dispatch(TP4_HEADS)
        else:
            self.stage = TP4S4MultiCoreSchedule(TP4_HEADS)
            self.delayed = S4DelayedGateSchedule()

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp4',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector):
        if const_expr(self.sequence == S4_SEQUENCE_LENGTH):
            decay = _DecayWorkspace(decay, alog, bias, lower, 0)
        sequence = self.sequence
        if const_expr(sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP4_HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, TP4_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP4_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP4_HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                scale,lower,eps,main_rows,width,policy,selector)
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            if selector == 2:
                self.delayed.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)
            else:
                self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)

    @host
    def run(self, out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps,main_rows,width,policy,selector,cores):
        self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
            alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
            checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps,main_rows,width,policy,selector)


class TP4VariableLengthKDAKernel:
    """当前 TP 的变长兜底内核，PA 记录池使用各自独立的步长。"""

    @kernel
    def project(self,out,x,weight):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceProjectionStage()
        stage.project(out,x,weight)

    @kernel
    def convolve(self,out,raw,conv,indices,accepted,cu,weight,conv_stride0):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceConvStage()
        stage.convolve(out,raw,conv,indices,accepted,cu,weight,conv_stride0)

    @kernel
    def recurrent(self,out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
        replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps):
        onchip_rewind(reset_sync_id=True)
        u = ReplayPool(replay_u,indices,u_stride0,TP4_HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,TP4_HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,TP4_HEADS,record_s)
        stage = SequenceRecurrentStage(TP4_HEADS)
        stage.replay(out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            u,rk,rd,checkpoint_stride0,scale,lower,eps)

    @host
    def run(self,out,x,wqkv,wa,wb,wbeta,wz,gamma,wo,wc,conv,checkpoint,indices,accepted,cu,
        alog,bias,replay_u,replay_k,replay_decay,raw,fa,decay,beta,z,convolved,gated,
        conv_stride0,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,cores):
        self.project[cores](raw,x,wqkv)
        self.project[cores](fa,x,wa)
        self.project[cores](decay,fa,wb)
        self.project[cores](beta,x,wbeta)
        self.project[cores](z,x,wz)
        self.convolve[2*cores](convolved,raw,conv,indices,accepted,cu,wc,conv_stride0)
        self.recurrent[2*cores](gated,convolved,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps)
        self.project[cores](out,gated,wo)


TP8_SHORT_SCHEDULE = {
    'main_rows': 128,
    'main_width': 384,
    'auxiliary_rows': 32,
    'main_weight_l2_cache_ctl': 4,
    'state_store_l2_cache_ctl': 0,
    'state_load_l2_cache_ctl': 2,
    'fa_width': 32,
}


TP8_LARGE_SCHEDULE = {
    'ragged_output': True,
    'ragged_main': True,
    'main_rows': 256,
    'auxiliary_rows': 0,
    'main_width': 256,
    'split_fb': True,
    'publish_rows': 128,
    'resident_output_weight': True,
    'state_update_unroll': 2,
    'main_weight_l2_cache_ctl': 0,
    'state_store_l2_cache_ctl': 4,
    'state_load_l2_cache_ctl': 4,
}


class TP8TPSchedule(TPScheduleFrontendOperations, TP8TPScheduleBackendOperations, TP4GridSchedule):
    def __init__(
        self,
        num_heads,
        rows,
        auxiliary_rows,
        publish_rows,
        config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = S8_SEQUENCE_LENGTH


class TP8ProjectionScheduleOperations(ProjectionScheduleOperationsFrontendOperations, TP8TPSchedule):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""

    def __init__(
        self,
        heads,
        rows,
        width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows


class TP8AuxiliarySchedule(TP8AuxiliaryScheduleFrontendOperations, TP8TPSchedule):
    def __init__(
        self,
        heads,
        rows):
        super().__init__(heads, 32, rows, 64, Schedule(split_fb=True))
        self.heads = heads


class TP8S4ProjectionSchedule(S4ProjectionScheduleFrontendOperations, TP8ProjectionScheduleOperations):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        super().__init__(heads, 128, 384)
        self.seq_len = S4_SEQUENCE_LENGTH


class TP8S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads, pipelined=False):
        self.main = TP8S4ProjectionSchedule(heads)
        self.auxiliary = TP8S4AuxiliarySchedule(heads, pipelined=pipelined)
        self.backend = S4PipelinedBackendSchedule(heads) if pipelined else TP4S4BackendSchedule(heads)


class TP8PhaseSchedule(TP8TPSchedule):
    """保留经过实测的输出分块几何，并共用运行时缓存控制。"""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy


class QKVProjectionBF16:
    """Load BF16 weights directly and distribute partial M tiles across Cube waves."""

    def __init__(self):
        self.n384_projection = Core32ProjectionSchedule(TP8_HEADS, TILE, 384)
        self.n256_projection = Core32ProjectionSchedule(TP8_HEADS, 2 * TILE, 256)
        self.tail_n384_projection = TailMaskedCore32ProjectionSchedule(TP8_HEADS, TILE, 384)

    @jit
    def execute(self, q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc,
        model_batch, total_rows, weight_l2):
        use_aligned_n384 = total_rows <= TILE or (model_batch >= 8 and total_rows % TILE == 0)
        use_tail_n384 = not use_aligned_n384 and total_rows % (2 * TILE) != 0
        use_n256 = not use_aligned_n384 and not use_tail_n384
        self.n256_projection.main_policy = weight_l2
        self.n256_projection.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted,
            wc, TP8_HEADS, 2 * TILE, use_n256)
        self.n384_projection.main_policy = weight_l2
        self.n384_projection.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted,
            wc, TP8_HEADS, min(total_rows, TILE), use_aligned_n384)

        tail_tile_rows = TILE
        if use_tail_n384:
            row_groups = ceil_div(total_rows, TILE)
            # Preserve the number of row groups and align each tile for two AIV subblocks.
            tail_tile_rows = ceil_div(total_rows, row_groups * 16) * 16
        self.tail_n384_projection.main_policy = weight_l2
        self.tail_n384_projection.main(q, k, v, gate, x, wqkv, wz, conv,
            state_indices, conv_accepted, wc, TP8_HEADS, tail_tile_rows, use_tail_n384)


class QKVProjectionShortBF16:
    """One N256 row group, with M128 storage capacity and direct BF16 weights."""
    def __init__(self):
        self.projection = Core32ProjectionSchedule(TP8_HEADS, TILE, 256,
            projection_row_capacity=TILE, projection_k_slice=128)

    @jit
    def execute(self, q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc,
        model_batch, total_rows, weight_l2):
        self.projection.main_policy = weight_l2
        self.projection.main(q, k, v, gate, x, wqkv, wz, conv, indices, accepted,
            wc, TP8_HEADS, total_rows)


class QKVProjectionMXFP8Dequant:
    """Decode N256 QKV weights on AIV and hand them to Cube through two L1 slots."""

    def __init__(self, projection_row_capacity=2 * TILE, decode_panel_rows=32, packed_mxfp8_decode=False):
        self.n256_projection = Core32ProjectionSchedule(
            TP8_HEADS, 2 * TILE, 256, projection_row_capacity, decode_panel_rows, packed_mxfp8_decode)

    @jit
    def execute(self, q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc,
        total_rows, weight_l2):
        # Keep the M-group count for weight reuse, then distribute active rows across groups.
        max_tile_rows = 2 * TILE
        groups = ceil_div(total_rows, max_tile_rows)
        tile_rows = ceil_div(total_rows, groups * 16) * 16
        self.n256_projection.main_policy = weight_l2
        # The single-group and reuse policies are 4 and 1. The AIV DMA uses 4 and 0.
        self.n256_projection.mxfp8_l2_cache_ctl = weight_l2 // 4 * 4
        self.n256_projection.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted,
            wc, TP8_HEADS, tile_rows)


class QKVProjectionAlignedMXFP8Dequant:
    """Balance N384 waves with complete M128 row tiles."""

    def __init__(self):
        self.n384_projection = Core32ProjectionSchedule(
            TP8_HEADS, TILE, 384, TILE, 64, True)

    @jit
    def execute(self, q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc,
        total_rows, weight_l2):
        self.n384_projection.main_policy = weight_l2
        self.n384_projection.mxfp8_l2_cache_ctl = weight_l2 // 4 * 4
        self.n384_projection.main(q, k, v, gate, x, wqkv, wz, conv, state_indices,
            conv_accepted, wc, TP8_HEADS, TILE)


class _TP8S8Core32Stage:
    def __init__(self, projection_row_capacity=2 * TILE, decode_panel_rows=32, packed_mxfp8_decode=False,
                 overlap_auxiliary=False):
        self.head_backend = TP8HeadPanelBackend(TP8_HEADS)
        self.bf16_qkv_projection = QKVProjectionBF16()
        self.mxfp8_qkv_projection = QKVProjectionMXFP8Dequant(projection_row_capacity, decode_panel_rows, packed_mxfp8_decode)
        self.aux0 = TP8TPSchedule(TP8_HEADS, 128, 32, 64, Schedule(fa_width=32))
        self.aux1 = TP8TPSchedule(TP8_HEADS, 128, 64, 64, Schedule(fa_width=128, auxiliary_weight_l2_cache_ctl=0))
        self.aux64 = TP8TPSchedule(TP8_HEADS, 128, 64, 64, Schedule(fa_width=64))
        self.overlap_auxiliary = overlap_auxiliary
        self.back0 = TP8PhaseSchedule(
            TP8_HEADS, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back1 = TP8PhaseSchedule(
            TP8_HEADS, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))
        self.back2 = TP8PhaseSchedule(
            TP8_HEADS, 128, 64, 64, Schedule(publish_rows=64, ragged_output=True, output_kc=256))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, packed_gated=None, publication=None, mc2_publish_rows=0):
        model_batch = replay_decay.indices.shape[0] // TP8_TP_DEGREE
        total_rows = x.shape[0]
        single_model_batch = model_batch == 1
        use_narrow_fa = total_rows // 64 * 3 <= get_block_num()

        projection_weight_l2 = dtypes.int32(4 if model_batch <= 4 else 1)
        state_store_l2 = dtypes.int32(4 if model_batch >= 4 else 0)
        state_load_l2 = dtypes.int32(4 if model_batch >= 16 else 2)

        if const_expr(isinstance(wqkv, _MXQKVWeight)):
            self.mxfp8_qkv_projection.execute(q, k, v, gate, x, wqkv, wz, conv,
                state_indices, conv_accepted, wc, total_rows, projection_weight_l2)
        else:
            self.bf16_qkv_projection.execute(q, k, v, gate, x, wqkv, wz, conv,
                state_indices, conv_accepted, wc, model_batch, total_rows, projection_weight_l2)
        if const_expr(self.overlap_auxiliary):
            # Use the remaining Cube cores without changing either weight producer's tile geometry.
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)
            first_auxiliary_core = 4 * TP8_HEADS * TILE // 256
            local_decay_tasks = total_rows // 64 * (1 + TP8_HEADS // 2)
            use_local_decay = first_auxiliary_core + local_decay_tasks <= get_block_num()
            if use_local_decay:
                self.aux64.frontend_auxiliary_local_decay(
                    decay, beta, x, wa, wb, wbeta, first_auxiliary_core)
            else:
                self.aux64.frontend_auxiliary_on_spare_cores(
                    decay, beta, fa, x, wa, wb, wbeta, first_auxiliary_core)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if not use_local_decay:
                self.aux64.frontend_fb(decay, fa, wb)
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
        else:
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            if single_model_batch:
                self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
            elif use_narrow_fa:
                self.aux64.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
            else:
                self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if single_model_batch:
                self.aux0.frontend_fb(decay, fa, wb)
            elif use_narrow_fa:
                self.aux64.frontend_fb(decay, fa, wb)
            else:
                self.aux1.frontend_fb(decay, fa, wb)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
        self._run_backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
            replay_u, replay_k, replay_decay, scale, lower, eps, model_batch, single_model_batch,
            state_store_l2, state_load_l2, packed_gated=packed_gated,
            publication=publication, mc2_publish_rows=mc2_publish_rows)

    @jit
    def _run_backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
            replay_u, replay_k, replay_decay, scale, lower, eps, model_batch, single_model_batch,
            state_store_l2, state_load_l2, packed_gated=None, publication=None, mc2_publish_rows=0):
            pack_world = 1 if const_expr(packed_gated is None) else TP8_TP_DEGREE
            if single_model_batch:
                self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
                    replay_u, replay_k, replay_decay, scale, lower, eps, publication=publication)
            elif model_batch == 2 or model_batch == 5:
                self.back0.store_policy = state_store_l2
                self.back0.load_policy = state_load_l2
                self.back0.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                    replay_decay, scale, lower, eps, pack_world=pack_world, packed_gated=packed_gated, publication=publication)
            # The compact producer keeps its original geometry. Staged MC2 uses
            # the OProj tile corresponding to the readiness interval sent to CCU.
            elif model_batch < 8 and (mc2_publish_rows == 0 or mc2_publish_rows == 256):
                self.back1.store_policy = state_store_l2
                self.back1.load_policy = state_load_l2
                self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                    replay_decay, scale, lower, eps, pack_world=pack_world, packed_gated=packed_gated, publication=publication)
            else:
                self.back2.store_policy = state_store_l2
                self.back2.load_policy = state_load_l2
                self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                    replay_decay, scale, lower, eps, pack_world=pack_world, packed_gated=packed_gated, publication=publication)


class TP8S8TailAuxiliaryStage(_TP8S8Core32Stage):
    """Use a Host-selected spare-core suffix without adding work to the original device path."""

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps,
        auxiliary_first_core):
        model_batch = replay_decay.indices.shape[0] // TP8_TP_DEGREE
        total_rows = x.shape[0]
        projection_weight_l2 = dtypes.int32(4 if model_batch <= 4 else 1)
        state_store_l2 = dtypes.int32(4 if model_batch >= 4 else 0)
        state_load_l2 = dtypes.int32(4 if model_batch >= 16 else 2)
        if const_expr(isinstance(wqkv, _MXQKVWeight)):
            self.mxfp8_qkv_projection.execute(q, k, v, gate, x, wqkv, wz, conv,
                state_indices, conv_accepted, wc, total_rows, projection_weight_l2)
        else:
            self.bf16_qkv_projection.execute(q, k, v, gate, x, wqkv, wz, conv,
                state_indices, conv_accepted, wc, model_batch, total_rows, projection_weight_l2)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux64.frontend_auxiliary_after_main_tail(
            decay, beta, fa, x, wa, wb, wbeta, auxiliary_first_core)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux64.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
            replay_u, replay_k, replay_decay, scale, lower, eps, model_batch, False,
            state_store_l2, state_load_l2)


class _TP8S8Core32TailStage(_TP8S8Core32Stage):
    def __init__(self):
        super().__init__()
        self.heads = TP8_HEADS
        self.n384_projection = TailMaskedCore32ProjectionSchedule(TP8_HEADS, 128, 384)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps):
        mb = replay_decay.indices.shape[0] // 8
        store_policy = dtypes.int32(0)
        load_policy = dtypes.int32(2)
        # TP8 的 N384 投影有 16 个列任务，两个 M 组占满一个 32 Cube 波次；
        # 将每组的有效行数向上对齐到 64。
        target_m_groups = 32 // (4 * self.heads // 3)
        main_rows = ceil_div(x.shape[0], target_m_groups * 64) * 64
        self.n384_projection.main_policy = dtypes.int32(4)
        self.n384_projection.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc,
            TP8_HEADS, main_rows)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        elif x.shape[0] // 64 * 3 <= get_block_num():
            # 每个核只保留一种 Beta/Fa 分块几何；N64 能占满更多波次位置。
            self.aux64.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_fb(decay, fa, wb)
        elif x.shape[0] // 64 * 3 <= get_block_num():
            self.aux64.frontend_fb(decay, fa, wb)
        else:
            self.aux1.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
                replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb == 2 or mb == 5:
            self.back0.store_policy = store_policy
            self.back0.load_policy = load_policy
            self.back0.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)
        # 前面的分支已处理 1、2、5，因此这里只剩 3、4、6、7。
        elif mb < 8:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)
        else:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k,
                replay_decay, scale, lower, eps)


class S4ParallelSchedule:
    """TP8、B8/B16、32 AIC：30 个 QKV/Z 执行核，另两个核分别计算 beta 和融合的 Fa/Fb。"""

    def __init__(self):
        self.main = TP8S4ProjectionSchedule(TP8_HEADS)
        self.auxiliary = TP8S4AuxiliarySchedule(TP8_HEADS)
        self.backend = TP4S4BackendSchedule(TP8_HEADS)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, rows, width, policy, output_rows,
        packed_gated=None, publication=None):
        if get_block_idx() < 30:
            for head in range(get_block_idx(), 48, 30):
                self.main.panel(q, k, v, gate, x, wqkv, wz, conv, indices,
                    accepted, wc, 0, head, rows, policy)
        cube_sync_all()
        vec_sync_all()
        if get_block_idx() == 30:
            self.auxiliary.beta_panel(beta, x, wbeta, 0, rows, policy)
        if get_block_idx() == 31:
            self.auxiliary.decay_panel(decay, x, wa, wb, 0, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.backend.execute(out, q, k, v, decay, gate, beta, gamma, wo, alog,
            bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps,
            output_rows, policy, packed_gated=packed_gated, publication=publication)


class TP8DelayedProjectionSchedule:
    """对完整的大行块重叠执行门控投影与递推。"""

    def __init__(self, heads, main_rows=TILE, main_width=3 * TILE):
            self.heads = heads
            self.zrows = 128
            self.publish_rows = 256
            self.window_rows = self.publish_rows
            self.minimum_rows = 4 * self.publish_rows
            self.main_rows = main_rows
            self.main = Core32ProjectionSchedule(heads, main_rows, main_width)
            self.main.projection_groups = 3 * heads * TILE // main_width
            self.aux = TP8TPSchedule(heads, 128, 64, 128, Schedule(publish_rows=128))
            self.aux64 = TP8TPSchedule(heads, 128, 128, 128, Schedule(publish_rows=128, fa_width=64))
            self.aux128 = TP8TPSchedule(heads, 128, 128, 128, Schedule(publish_rows=128, auxiliary_weight_l2_cache_ctl=0))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.main.main_policy = dtypes.int32(1)
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, self.heads, 128)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        if x.shape[0] // 128 * 3 <= get_block_num():
            self.aux64.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux128.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if x.shape[0] // 128 * 3 <= get_block_num():
            self.aux64.frontend_fb(decay, fa, wb)
        else:
            self.aux128.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        for chunk in range(x.shape[0] // self.publish_rows):
            config = Schedule(state_load_l2_cache_ctl=4)
            recurrent = RecurrentStage(128, self.heads, config, state_buffer_depth=2, preactivated_beta=beta.dtype == dtypes.float32, preactivated_decay=_decay_data(decay).dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
            output_gate = OutputGateStage()
            raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((ceil_div(self.publish_rows // 8 * self.heads, 64) * 8, 128)))
            gate_context = _RawGateContext(q, gate, raw, eps)
            zstage = _DelayedGateProjection(self.zrows, 0, 0, row_capacity=self.zrows)
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
            for ztask in range(get_block_idx(), self.publish_rows // self.zrows * self.heads, get_block_num()):
                head = ztask // (self.publish_rows // self.zrows)
                rowpart = ztask % (self.publish_rows // self.zrows)
                zstage.project_to_gm(tile_slice(x, (self.zrows, HIDDEN_SIZE), (chunk * (self.publish_rows // self.zrows) + rowpart, 0)), wz, tile_slice(gate, (self.zrows, 128), (chunk * (self.publish_rows // self.zrows) + rowpart, head)), head, 56)
            first = get_block_idx() * 2 + get_subblock_id()
            if first < self.publish_rows // 8 * self.heads:
                first_batch = chunk * (self.publish_rows // 8) + first % (self.publish_rows // 8)
                first_head = first // (self.publish_rows // 8)
                recurrent.load_state(tile_slice(_checkpoint_head(initial, first_batch, first_head), (128, 128), (0, 0)))
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                next_item = item + 64
                next_batch = chunk * (self.publish_rows // 8) + next_item % (self.publish_rows // 8)
                next_head = next_item // (self.publish_rows // 8)
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item, checkpoint_prefetched=True, next_batch=next_batch, next_head=next_head, next_valid=next_item < self.publish_rows // 8 * self.heads)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            onchip_rewind(reset_sync_id=True)
            output = OutputProjectionStage(224, self.publish_rows, kc=256, tiles_per_core=1, resident_weight=False, row_capacity=self.publish_rows, num_heads=self.heads)
            output.project(out, q, wo, self.heads, chunk)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)


class _HeadStreamSchedule(TP8DelayedProjectionSchedule):
    def __init__(self, warmup):
        super().__init__(TP8_HEADS)
        self.warmup = warmup
        self.overlap_auxiliary = False
        self.main_policy = 1
        # Full windows retain sequence-wise Conv; the overlapped schedule batches a panel.
        self.main.panel_convolution = False

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps,
        plan_rows, plan_width, plan_policy, packed_gated=None, publication=None):
        self.main.main_policy = dtypes.int32(1)
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, self.heads, 128)
        # Fa/Beta 读取 X，并通过 Fixpipe 发布结果，不复用 Conv 的 UB。
        # 在此处排空 Cube 存储；辅助计算后的网格屏障
        # 还会确保 Conv 完成，后端才能消费 Q/K/V。
        cube_sync_all()
        if const_expr(self.overlap_auxiliary):
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if const_expr(self.overlap_auxiliary):
            main_tasks = x.shape[0] // self.main_rows * self.main.projection_groups
            self.aux64.frontend_auxiliary_on_spare_cores(decay, beta, fa, x, wa, wb, wbeta, main_tasks)
        elif x.shape[0] // 128 * 3 <= get_block_num():
            self.aux64.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux128.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if x.shape[0] // 128 * 3 <= get_block_num():
            self.aux64.frontend_fb(decay, fa, wb)
        else:
            self.aux128.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        recurrent = RecurrentStage(128, TP8_HEADS, Schedule(state_load_l2_cache_ctl=4), state_buffer_depth=2, preactivated_beta=beta.dtype == dtypes.float32, preactivated_decay=_decay_data(decay).dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
        output_gate = OutputGateStage()
        raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 128)))
        gate_context = _RawGateContext(q, gate, raw, eps)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        pack_world = 1 if const_expr(packed_gated is None) else TP8_TP_DEGREE
        batch_size = initial.indices.shape[0]
        first_batch = _recurrent_logical_batch(first % 32, batch_size, pack_world)
        recurrent.load_state(tile_slice(_checkpoint_head(initial, first_batch, first // 32), (128, 128), (0, 0)))
        for chunk in range(x.shape[0] // 256):
            # 持久 UB 对象保持有效。Z 和 OProj 仅复用 Cube 存储，
            # 并在每次重置前沿用原有的显式排空操作。
            zstage = _DelayedGateProjection(128, 0, 0, row_capacity=128)
            for ztask in range(get_block_idx(), GATE_PROJECTION_TASK_COUNT, 32):
                head = ztask // 2
                rowpart = ztask % 2
                zstage.project_to_gm(tile_slice(x, (128, HIDDEN_SIZE), (chunk * 2 + rowpart, 0)), wz,
                    tile_slice(gate, (128, 128), (chunk * 2 + rowpart, head)), head, 56)
            for row in range(self.warmup):
                _head_stream_persistent_raw_round(recurrent, context, raw, first, row, chunk, pack_world)
            # 输出缓冲区取得 Z 的 Cube 地址前，Z 存储的生命周期已经结束。
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            output = _HeadStreamOutput()
            output.prefetch_panel(wo, 0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 15, mode=2)
            vec_sync_block_wait(PIPE.S, 15, mode=2)
            for row in range(HEAD_STREAM_ROUNDS):
                if row >= self.warmup:
                    _head_stream_persistent_raw_round(recurrent, context, raw, first, row, chunk, pack_world)
                item = first + row * 64
                packed_batch = chunk * 32 + item % 32
                batch = _recurrent_logical_batch(packed_batch, batch_size, pack_world)
                head = item // 32
                _store_raw_gated_item(output_gate, gate_context, batch, head, item, packed_gated, packed_batch)
                # 使用独立标志，避免在同一个数据块内执行反向确认。
                vec_sync_block_arrive(PIPE.MTE3, 2 + row, mode=2)
                cube_sync_block_wait(PIPE.S, 2 + row, mode=2)
                cube_sync_block_arrive(PIPE.FIXPIPE, 8 + row, mode=0)
                cube_sync_block_wait(PIPE.S, 8 + row, mode=0)
                if const_expr(packed_gated is None):
                    output.accumulate_panel(q, row, chunk)
                else:
                    output.accumulate_panel(packed_gated, row, chunk)
                if row + 1 < HEAD_STREAM_ROUNDS:
                    output.prefetch_panel(wo, row + 1)
            output.finish(out, chunk)
            if const_expr(publication is not None):
                publication.publish(chunk)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)


class HeadStreamScheduleOverlapped(_HeadStreamSchedule):
    """Overlap Beta/Fa with a main wave that leaves enough Cube cores available."""

    def __init__(self, warmup):
        super().__init__(warmup)
        self.overlap_auxiliary = True
        self.main.panel_convolution = True


class HeadStreamScheduleMXFP8Dequant(HeadStreamScheduleOverlapped):
    """Prefetch N64 FP32 dequant panels for M128/N384 and fill the spare Cube cores."""

    def __init__(self, warmup):
        super().__init__(warmup)
        self.main.mxfp8_l2_cache_ctl = 0
        self.main.decode_panel_rows = 64
        self.main.packed_mxfp8_decode = True


@jit
def _execute_stream_prefix_tail(stages, out, q, k, v, decay, gate, beta, fa, norm, x,
    wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
    conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
    prefix_rows = x.shape[0] // 256 * 256
    prefix_batch = prefix_rows // 8
    total_rows = x.shape[0]
    total_batch = initial.indices.shape[0]
    stages.delayed.execute(out[0:prefix_rows, None], _qk_view(q, 0, prefix_rows, 0, _qk_data(q).shape[1]), _qk_view(k, 0, prefix_rows, 0, _qk_data(k).shape[1]),
        v[0:prefix_rows, None], decay[0:prefix_rows, None], gate[0:prefix_rows, None],
        beta[0:prefix_rows, None], fa[0:prefix_rows, None], norm, x[0:prefix_rows, None],
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, _checkpoint_batches(initial, 0, prefix_batch),
        replay_batches(replay_u, 0, prefix_batch), replay_batches(replay_k, 0, prefix_batch),
        replay_batches(replay_decay, 0, prefix_batch), conv, state_indices[0:prefix_batch,],
        conv_accepted[0:prefix_batch,], wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
    # 必须先完成前缀的全部发布与消费，尾部存储或同步标识
    # 才能复用任何片上地址或通道。
    global_sync_all(flag_ids=(1, 14, 0))
    cube_sync_all()
    vec_sync_all()
    onchip_rewind(reset_sync_id=True)
    # Conv 池始终使用全局坐标。只有 batch 索引向量以及
    # 互不重叠的状态、replay 和行视图会偏移到尾部。
    stages.tail32.execute(out[prefix_rows:total_rows, None], _qk_view(q, prefix_rows, total_rows, 0, _qk_data(q).shape[1]),
        _qk_view(k, prefix_rows, total_rows, 0, _qk_data(k).shape[1]), v[prefix_rows:total_rows, None], decay[prefix_rows:total_rows, None],
        gate[prefix_rows:total_rows, None], beta[prefix_rows:total_rows, None], fa[prefix_rows:total_rows, None],
        norm, x[prefix_rows:total_rows, None], wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        _checkpoint_batches(initial, prefix_batch, total_batch), replay_batches(replay_u, prefix_batch, total_batch),
        replay_batches(replay_k, prefix_batch, total_batch), replay_batches(replay_decay, prefix_batch, total_batch),
        conv, state_indices[prefix_batch:total_batch,], conv_accepted[prefix_batch:total_batch,], wc,
        scale, lower, eps)
    global_sync_all()


def _tp8_intermediate_schedule(num_heads, model_batch):
    rows = model_batch * (MODEL_HEAD_COUNT // num_heads) * S8_SEQUENCE_LENGTH
    if rows <= 128 and rows & (rows - 1) == 0:
        options = dict(main_rows=128, main_width=384)
    else:
        # 递推工作占主导时，TP8 按较小的数据块发布结果。
        publish_rows = 256
        publish_rows = 128 if model_batch >= 8 else (64 if model_batch == 5 else 256)
        options = dict(main_rows=256, main_width=256, ragged_main=True, ragged_output=True,
            publish_rows=publish_rows)
    physical_rows = _tile_rows(rows, options["main_rows"], options.get("ragged_main"))
    options["main_weight_l2_cache_ctl"] = 0 if rows > physical_rows else 4
    options["state_store_l2_cache_ctl"] = 4 if model_batch >= 4 else 0
    return Schedule(**options)


def _tp8_default_schedule(num_heads, model_batch):
    """根据 TP 和模型 batch 选择分块与缓存策略。"""
    if num_heads != TP8_HEADS or not 1 <= model_batch <= 32:
        raise ValueError(f"requires N={TP8_HEADS} and model_batch=1..32")
    if model_batch > 16:
        return Schedule(**TP8_LARGE_SCHEDULE)
    if model_batch in (1, 16):
        options = TP8_SHORT_SCHEDULE if model_batch == 1 else TP8_LARGE_SCHEDULE
        return Schedule(**options)
    return _tp8_intermediate_schedule(num_heads, model_batch)


def _tp8_select_main(rows, heads, cores):
    if heads != TP8_HEADS or cores not in VALID_CORES:
        raise ValueError("unsupported heads or AIC quota")
    return min(range(len(MAIN_TEMPLATES)), key=lambda i: main_geometry(rows, heads, cores, *MAIN_TEMPLATES[i]).cost)


def _tp8_core32_geometry(model_batch, heads, rows):
    config = _tp8_default_schedule(heads, model_batch)
    aligned = model_batch >= 8 and rows % 128 == 0
    return dict(main_m=128 if aligned else _tile_rows(rows, config.main_rows, config.ragged_main),
        main_n=384 if aligned else config.main_width,
        auxiliary_rows=math.gcd(rows, config.auxiliary_rows or (MODEL_HEAD_COUNT // heads) * S8_SEQUENCE_LENGTH),
        publish_rows=_tile_rows(rows, config.publish_rows, config.ragged_output))


def _tp8_core32_plan(model_batch, tp):
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    geometry = _tp8_core32_geometry(model_batch, heads, rows)
    lanes = 64
    return dict(model_batch=model_batch, tp=tp, cores=32, rows=rows, heads=heads, main_id=-1, **geometry,
        main_geometry=main_geometry(rows, heads, 32, geometry["main_m"], geometry["main_n"]),
        kda_waves=(MODEL_HEAD_COUNT * model_batch + lanes - 1) // lanes, vector_lanes=lanes, output_width=256,
        output="nb_head_panels" if model_batch == 1 else (
            "measured32_stream"),
        mode="specialized32")


def _tp8_output_policy(rows, heads, cores):
    if rows * heads == 768:
        return "nb_head_panels"
    if rows in (32, 64):
        return "short32" if rows == 32 else "short64"
    return "input128_r128"


def _tp8_plan(model_batch, tp, cores):
    if tp != TP8_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError("requires TP8, model batch 1..32, AIC 8/16/24/28/32")
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    if cores == 32:
        return _tp8_core32_plan(model_batch, tp)
    i = _tp8_select_main(rows, heads, cores)
    m, n = MAIN_TEMPLATES[i]
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_id=i, main_m=m, main_n=n,
        main_geometry=main_geometry(rows, heads, cores, m, n),
        kda_waves=(MODEL_HEAD_COUNT * model_batch + 2 * cores - 1) // (2 * cores), auxiliary_rows=math.gcd(rows, 128),
        output=_tp8_output_policy(rows, heads, cores), weight_policy=0 if rows > m else 4)


class TP8S8DefaultStage:

    def __init__(self, heads):
        self.heads = heads
        self.main384 = MultiCoreProjectionSchedule(heads, 128, 384)
        self.main256 = MultiCoreProjectionSchedule(heads, 256, 256)
        self.aux32 = TP8AuxiliarySchedule(heads, 32)
        self.aux64 = TP8AuxiliarySchedule(heads, 64)
        self.aux128 = TP8AuxiliarySchedule(heads, 128)
        self.backend = TP8BackendSchedule(heads)
        self.head_backend = TP8HeadPanelBackend(heads)
        self.fast32 = _TP8S8Core32Stage()
        # Smaller result slots leave room for a double-buffered N64 decoded panel.
        self.fast32_small_rows = _TP8S8Core32Stage(
            projection_row_capacity=3 * TILE // 2, decode_panel_rows=64, packed_mxfp8_decode=True,
            overlap_auxiliary=True)
        self.fast32_small_rows.bf16_qkv_projection = QKVProjectionShortBF16()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, packed_gated=None, publication=None, mc2_publish_rows=0):
            if get_block_num() == 32:
                if const_expr(isinstance(wqkv, _MXQKVWeight)):
                    if x.shape[0] > TILE:
                        self.fast32.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, packed_gated=packed_gated, publication=publication, mc2_publish_rows=mc2_publish_rows)
                    else:
                        self.fast32_small_rows.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, packed_gated=packed_gated, publication=publication, mc2_publish_rows=mc2_publish_rows)
                elif x.shape[0] > TILE:
                    self.fast32.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, packed_gated=packed_gated, publication=publication, mc2_publish_rows=mc2_publish_rows)
                else:
                    self.fast32_small_rows.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, packed_gated=packed_gated, publication=publication, mc2_publish_rows=mc2_publish_rows)
            else:
                n = self.heads
                logical_rows = plan_rows
                if plan_width == 384:
                    self.main384.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, n, logical_rows, plan_policy)
                else:
                    self.main256.main(q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc, n, logical_rows, plan_policy)
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
                if x.shape[0] % 128 == 0:
                    self.aux128.execute(decay, beta, fa, x, wa, wb, wbeta)
                elif x.shape[0] % 64 == 0:
                    self.aux64.execute(decay, beta, fa, x, wa, wb, wbeta)
                else:
                    self.aux32.execute(decay, beta, fa, x, wa, wb, wbeta)
                global_sync_all()
                onchip_rewind(reset_sync_id=True)
                if replay_decay.indices.shape[0] * n == MODEL_HEAD_COUNT:
                    self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog[0:n,], bias[0:n, None], initial, replay_u, replay_k, replay_decay, scale, lower, eps)
                else:
                    self.backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps, wbeta)
            global_sync_all()


class TP8S8Dispatch(TP8S8DefaultStage):

    def __init__(self, heads):
        super().__init__(heads)
        self.delayed = _HeadStreamSchedule(5)
        self.parallel_delayed = HeadStreamScheduleOverlapped(5)
        self.dequantized_delayed = HeadStreamScheduleMXFP8Dequant(5)
        self.tail32 = _TP8S8Core32TailStage()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream, packed_gated=None, publication=None, mc2_publish_rows=0):
        if const_expr(packed_gated is not None):
            q = q.view((q.shape[0], self.heads * TILE))
            k = k.view((k.shape[0], self.heads * TILE))
            v = v.view((v.shape[0], self.heads * TILE))
            decay = decay.view((decay.shape[0], self.heads * TILE))
            gate = gate.view((gate.shape[0], self.heads * TILE))
            beta = beta.view((beta.shape[0], ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE))
            alog = alog.view((self.heads,))
            bias = bias.view((self.heads, TILE))
            conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
            wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
            head_stream_publish = mc2_publish_rows == 0 or mc2_publish_rows == self.delayed.window_rows
            if get_block_num() == 32 and head_stream_publish and x.shape[0] % self.delayed.window_rows == 0 and (x.shape[0] >= self.delayed.minimum_rows or (prefer_stream != 0)):
                self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, packed_gated=packed_gated, publication=publication)
                global_sync_all(flag_ids=(1, 14, 0))
            elif get_block_num() == 32 and x.shape[0] >= self.delayed.minimum_rows and (x.shape[0] % 256 != 0):
                _execute_stream_prefix_tail(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            else:
                TP8S8DefaultStage.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, packed_gated=packed_gated, publication=publication, mc2_publish_rows=mc2_publish_rows)

        else:
            q = q.view((q.shape[0], self.heads * TILE))
            k = k.view((k.shape[0], self.heads * TILE))
            v = v.view((v.shape[0], self.heads * TILE))
            decay = decay.view((decay.shape[0], self.heads * TILE))
            gate = gate.view((gate.shape[0], self.heads * TILE))
            beta = beta.view((beta.shape[0], ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE))
            alog = alog.view((self.heads,))
            bias = bias.view((self.heads, TILE))
            conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
            wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
            if const_expr(isinstance(wqkv, _MXQKVWeight)):
                self._execute_dequantized_schedule(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream)
            elif get_block_num() == 32 and x.shape[0] % self.delayed.window_rows == 0 and (x.shape[0] >= self.delayed.minimum_rows or (prefer_stream != 0)):
                if x.shape[0] <= self.delayed.window_rows:
                    self.parallel_delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
                else:
                    self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
                global_sync_all(flag_ids=(1, 14, 0))
            elif get_block_num() == 32 and x.shape[0] >= self.delayed.minimum_rows and (x.shape[0] % 256 != 0):
                _execute_stream_prefix_tail(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            else:
                TP8S8DefaultStage.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)


    @jit
    def _execute_dequantized_schedule(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream):
        use_default = get_block_num() != 32 or (x.shape[0] < self.delayed.minimum_rows
            and (prefer_stream == 0 or x.shape[0] % self.delayed.window_rows != 0))
        if use_default:
            TP8S8DefaultStage.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        elif x.shape[0] % self.delayed.window_rows == 0:
            if x.shape[0] <= self.delayed.window_rows:
                self.dequantized_delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            else:
                self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            global_sync_all(flag_ids=(1, 14, 0))
        else:
            _execute_stream_prefix_tail(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)


def _tp8_prefer_streamed_main(rows, heads, cores, normal_m, normal_n):
    """比较完整主投影波次的开销；此结果用于运行时选择，不作为编译缓存键。"""
    if cores != 32 or rows % 256:
        return 0
    normal_jobs = ((rows + normal_m - 1) // normal_m) * (4 * heads * TILE // normal_n)
    delayed_jobs = rows // 128 * heads
    normal_work = ((normal_jobs + cores - 1) // cores) * normal_m * normal_n
    delayed_work = ((delayed_jobs + cores - 1) // cores) * 128 * 384
    return int(delayed_work < normal_work)


def _tp8_s8_schedule_selector(rows, heads, cores, normal_m, normal_n, mxfp8=False):
    """0/1 retain the original schedules; a negative value supplies the tail entry's first spare core."""
    original = _tp8_prefer_streamed_main(rows, heads, cores, normal_m, normal_n)
    # Keep the existing short-row, streamed-window and multiwave auxiliary schedules.
    if heads != TP8_HEADS or cores != 32 or rows <= TILE or rows >= 4 * 256:
        return original
    if rows % 256 == 0 and original:
        return original
    if rows // 64 * 3 > cores:
        return original
    if mxfp8:
        groups = (rows + 2 * TILE - 1) // (2 * TILE)
        qkv_jobs = 3 * heads // 2 * groups
        gate_jobs = heads // 2 * groups
        overflow = qkv_jobs - cores
        if groups == 2 and overflow > 0 and 2 * overflow + gate_jobs <= cores:
            busy_cores = gate_jobs + 2 * overflow
        else:
            busy_cores = (groups * (4 * heads * TILE // 256) - 1) % cores + 1
    else:
        if rows % (2 * TILE):
            groups = (rows + TILE - 1) // TILE
            projection_groups = 4 * heads * TILE // 384
        elif rows >= 4 * TILE and rows % TILE == 0:
            groups = rows // TILE
            projection_groups = 4 * heads * TILE // 384
        else:
            groups = rows // (2 * TILE)
            projection_groups = 4 * heads * TILE // 256
        busy_cores = (groups * projection_groups - 1) % cores + 1
    return -busy_cores if busy_cores < cores else original


_TP8_S4_SCALAR_PLANS = {1: (32, 128, 32, 256, 4), 2: (64, 128, 64, 128, 4), 3: (128, 384, 16, 128, 4), 4: (128, 256, 32, 128, 4), 5: (256, 256, 32, 128, 4), 6: (96, 384, 64, 128, 2), 7: (112, 384, 64, 128, 2), 8: (128, 384, 64, 128, 2), 9: (96, 384, 32, 128, 1), 10: (80, 384, 64, 128, 1), 11: (176, 256, 32, 128, 2), 12: (96, 384, 64, 256, 1), 13: (208, 256, 64, 128, 2), 14: (112, 384, 64, 128, 1), 15: (80, 384, 64, 128, 1), 16: (128, 384, 64, 128, 0)}

def _tp8_plan_s4(model_batch, tp, cores):
    """采用保守的源码调度策略，不依赖实测性能查找表。"""
    if tp != TP8_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError('S4 requires TP8, model batch 1..32, AIC 8/16/24/28/32')
    total_rows = model_batch * tp * S4_SEQUENCE_LENGTH
    if cores == 32 and total_rows <= 128:
        return dict(main_rows=total_rows, width=256, policy=4, template=4,
                    auxiliary_rows=32, publish_rows=128)
    if cores == 32 and model_batch <= 16:
        m, n, auxiliary_rows, publish_rows, policy = _TP8_S4_SCALAR_PLANS[model_batch]
        return dict(main_rows=min(m,total_rows), width=n, policy=policy, template=1 if model_batch<=2 else 3,
                    auxiliary_rows=auxiliary_rows, publish_rows=publish_rows)
    main_rows = math.gcd(total_rows, 128)
    width = 384
    if total_rows >= 512 and total_rows % 256 == 0:
        main_rows, width = 256, 256
    template = 0
    if cores == 32:
        if model_batch <= 2:
            main_rows, width, template = total_rows, 128, 1
        elif model_batch in (8, 16):
            main_rows, width, template = 128, 384, 2

    return dict(main_rows=main_rows, width=width,
        policy=4 if total_rows <= 128 else 0, template=template)


class TP8S4OptimizedKernel:
    """All TP8 S4 batches/quotas share this entry; PA and arithmetic stay current."""
    def __init__(self, fp8_type=None, aiv_bf16=False):
        self.target = S4TP8Stage()
        self.fp8_type = fp8_type
        self.aiv_bf16 = aiv_bf16

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp8',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def device(self,out,q,k,v,decay,gate,beta,fa,norm,x,
        wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
        replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
        u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
        main_rows,width,policy,selector,auxiliary_rows,publish_rows,mx_scale=0):
        out = out.view((out.shape[0]*out.shape[1],HIDDEN_SIZE))
        x = x.view((x.shape[0]*x.shape[1],HIDDEN_SIZE))
        if const_expr(self.aiv_bf16):
            wqkv = _AIVBF16QKVWeight(wqkv)
        elif const_expr(self.fp8_type is not None):
            wqkv = _MXQKVWeight(wqkv, mx_scale, self.fp8_type)
        initial = _CheckpointPool(checkpoint,indices,checkpoint_stride0)
        conv = _ConvPool(conv,conv_stride0,conv_length,3*TP8_HEADS*TILE)
        u = ReplayPool(replay_u,indices,u_stride0,TP8_HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,TP8_HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,TP8_HEADS,record_s)
        self.target.execute(out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,
            gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,
            main_rows,width,policy,auxiliary_rows,publish_rows)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp8',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def short_device(self,out,q,k,v,decay,gate,beta,fa,norm,x,
        wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
        replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
        u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
        main_rows,width,policy,selector,auxiliary_rows,publish_rows,mx_scale=0):
        out = out.view((out.shape[0]*out.shape[1],HIDDEN_SIZE))
        x = x.view((x.shape[0]*x.shape[1],HIDDEN_SIZE))
        if const_expr(self.aiv_bf16):
            wqkv = _AIVBF16QKVWeight(wqkv)
        elif const_expr(self.fp8_type is not None):
            wqkv = _MXQKVWeight(wqkv, mx_scale, self.fp8_type)
        initial = _CheckpointPool(checkpoint,indices,checkpoint_stride0)
        conv = _ConvPool(conv,conv_stride0,conv_length,3*TP8_HEADS*TILE)
        u = ReplayPool(replay_u,indices,u_stride0,TP8_HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,TP8_HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,TP8_HEADS,record_s)
        short_target = S4ShortRowConcurrentProjection()
        short_target.execute(out,q,k,v,decay,gate,beta,fa,x,wqkv,wz,wa,wb,wbeta,
            gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps)

    @host
    def run(self,out,q,k,v,decay,gate,beta,fa,norm,x,
        wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
        replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
        u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
        main_rows,width,policy,selector,auxiliary_rows,publish_rows,cores,raw_beta,mx_scale=0):
        if selector == 4:
            self.short_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,
                wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
                replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
                u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
                main_rows,width,policy,selector,auxiliary_rows,publish_rows,mx_scale)
        elif selector != 3:
            raw_projection = MC2CompactTP8Kernel(S4_SEQUENCE_LENGTH, self.fp8_type, self.aiv_bf16)
            raw_projection.device[cores](out,q,k,v,decay,gate,raw_beta,fa,norm,x,
                wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
                replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
                u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
                main_rows,width,policy,selector,mx_scale)
        else:
            self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,
                wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,checkpoint,conv,indices,accepted,wc,
                replay_u,replay_k,replay_decay,checkpoint_stride0,conv_stride0,conv_length,
                u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,
                main_rows,width,policy,selector,auxiliary_rows,publish_rows,mx_scale)


class MC2CompactTP8Kernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence, fp8_type=None, aiv_bf16=False):
        self.sequence = sequence
        self.fp8_type = fp8_type
        self.aiv_bf16 = aiv_bf16
        if sequence == S8_SEQUENCE_LENGTH:
            self.stage = TP8S8Dispatch(TP8_HEADS)
        else:
            self.stage = TP8S4MultiCoreSchedule(TP8_HEADS)
            self.parallel = S4ParallelSchedule()
            self.pipelined = TP8S4MultiCoreSchedule(TP8_HEADS, pipelined=True)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_compact_tp8',
        op_type='MegaRecurrentKDAMC2', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, mx_scale=0):
        self._execute_device(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
            alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
            checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale, False)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp8_tail_auxiliary',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def tail_device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, mx_scale=0):
        self._execute_device(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
            alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
            checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale, True)

    @jit
    def _execute_device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, mx_scale, tail_auxiliary):
        sequence = self.sequence
        if const_expr(self.aiv_bf16):
            wqkv = _AIVBF16QKVWeight(wqkv)
        elif const_expr(self.fp8_type is not None):
            wqkv = _MXQKVWeight(wqkv, mx_scale, self.fp8_type)
        if const_expr(sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        if const_expr(self.sequence == S4_SEQUENCE_LENGTH):
            out = out.view((out.shape[0]*out.shape[1],HIDDEN_SIZE))
            x = x.view((x.shape[0]*x.shape[1],HIDDEN_SIZE))
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP8_HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, TP8_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP8_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP8_HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            if const_expr(tail_auxiliary):
                self.tail_auxiliary.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,-selector)
            else:
                self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,selector)
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            if selector == 1:
                self.parallel.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)
            elif selector == 2:
                self.pipelined.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)
            else:
                self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)

    @host
    def run(self, out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps,main_rows,width,policy,selector,cores,mx_scale=0):
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            use_aligned_projection = False
            if const_expr(self.fp8_type is not None):
                rows = x.shape[0]
                narrow_groups = ceil_div(rows, 2 * TILE)
                narrow_rows = ceil_div(rows, narrow_groups * 16) * 16
                wide_groups = rows // TILE
                narrow_jobs = narrow_groups * (4 * TP8_HEADS * TILE // 256)
                wide_jobs = wide_groups * (4 * TP8_HEADS * TILE // 384)
                narrow_wave_work = ceil_div(narrow_jobs, cores) * narrow_rows * 256
                wide_wave_work = ceil_div(wide_jobs, cores) * TILE * 384
                # Retain existing entries unless every row is covered and full-wave work decreases.
                use_aligned_projection = (cores == 32 and selector < 0 and narrow_groups > 1
                    and rows % TILE == 0 and wide_wave_work < narrow_wave_work)
            if use_aligned_projection:
                projection_groups = ceil_div(x.shape[0], TILE)
                projection_jobs = projection_groups * (4 * TP8_HEADS * TILE // 384)
                last_wave_begin = (projection_jobs - 1) // cores * cores
                main_tail_cores = projection_jobs - last_wave_begin
                if main_tail_cores == cores:
                    # A full wave has no empty cores; prefer Z cores over QKV decoding cores.
                    main_tail_cores = projection_groups * TP8_HEADS - last_wave_begin
                    if main_tail_cores < 0:
                        main_tail_cores = 0
                    if main_tail_cores > cores:
                        main_tail_cores = cores
                projection_auxiliary_selector = -main_tail_cores
                aligned_kernel = TP8AlignedProjectionMXFP8DequantKernel(self.fp8_type, self.aiv_bf16)
                aligned_kernel.tail_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,projection_auxiliary_selector,mx_scale)
            elif selector < 0:
                tail_kernel = TP8TailAuxiliaryKernel(self.fp8_type, self.aiv_bf16)
                tail_kernel.tail_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
            else:
                self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
        else:
            self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)


class TP8TailAuxiliaryKernel(MC2CompactTP8Kernel):
    """Separate staging receiver for the tail entry in the same compiled Host callable."""

    def __init__(self, fp8_type=None, aiv_bf16=False):
        self.sequence = S8_SEQUENCE_LENGTH
        self.fp8_type = fp8_type
        self.aiv_bf16 = aiv_bf16
        self.tail_auxiliary = TP8S8TailAuxiliaryStage()


class TP8S8AlignedProjectionMXFP8DequantStage(TP8S8TailAuxiliaryStage):
    """Keep the auxiliary and backend protocols while aligning QKV/Z tiles."""

    def __init__(self):
        super().__init__()
        self.mxfp8_qkv_projection = QKVProjectionAlignedMXFP8Dequant()


class TP8AlignedProjectionMXFP8DequantKernel(MC2CompactTP8Kernel):
    """Independent staging receiver in the same compiled Host callable."""

    def __init__(self, fp8_type, aiv_bf16=False):
        self.sequence = S8_SEQUENCE_LENGTH
        self.fp8_type = fp8_type
        self.aiv_bf16 = aiv_bf16
        self.tail_auxiliary = TP8S8AlignedProjectionMXFP8DequantStage()


class TP8VariableLengthKDAKernel:
    """当前 TP 的变长兜底内核，PA 记录池使用各自独立的步长。"""

    @kernel
    def project(self,out,x,weight):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceProjectionStage()
        stage.project(out,x,weight)

    @kernel
    def convolve(self,out,raw,conv,indices,accepted,cu,weight,conv_stride0):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceConvStage()
        stage.convolve(out,raw,conv,indices,accepted,cu,weight,conv_stride0)

    @kernel
    def recurrent(self,out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
        replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps):
        onchip_rewind(reset_sync_id=True)
        u = ReplayPool(replay_u,indices,u_stride0,TP8_HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,TP8_HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,TP8_HEADS,record_s)
        stage = SequenceRecurrentStage(TP8_HEADS)
        stage.replay(out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            u,rk,rd,checkpoint_stride0,scale,lower,eps)

    @host
    def run(self,out,x,wqkv,wa,wb,wbeta,wz,gamma,wo,wc,conv,checkpoint,indices,accepted,cu,
        alog,bias,replay_u,replay_k,replay_decay,raw,fa,decay,beta,z,convolved,gated,
        conv_stride0,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,cores):
        self.project[cores](raw,x,wqkv)
        self.project[cores](fa,x,wa)
        self.project[cores](decay,fa,wb)
        self.project[cores](beta,x,wbeta)
        self.project[cores](z,x,wz)
        self.convolve[2*cores](convolved,raw,conv,indices,accepted,cu,wc,conv_stride0)
        self.recurrent[2*cores](gated,convolved,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps)
        self.project[cores](out,gated,wo)


class TP16GridSchedule(TP16GridScheduleFrontendOperations, GridScheduleBackendOperations):
    """使用编译期分支配置，并共用一套 KDA 波次调度。"""

    def __init__(
        self,
        block_num: int,
        hidden_size: int,
        num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = (
            self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes
            <= cannbotdsl.get_mem_size("l1"))
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object












    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: ReplayPool, replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool, conv_state_gm, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.indices.shape[0] // BATCH_TILE
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = replay_decay_gm.indices.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.indices.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm,
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm,
                conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm,
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm,
                output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm,
                replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm,
                scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * RECURRENT_CORES_PER_CORE_GROUP + local_idx if local_idx < RECURRENT_CORES_PER_CORE_GROUP else COMPACT_RECURRENT_CORE_COUNT + group_idx * 4 + local_idx - RECURRENT_CORES_PER_CORE_GROUP
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL, preactivated_beta=beta_workspace_gm.dtype == dtypes.float32, precomputed_qk_norms=isinstance(q_workspace_gm, _QKWorkspace))
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, self.recurrent_wave_rows,
            kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core,
            resident_input=False, resident_weight=self.output_weight_resident,
            tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm,
                    replay_k_gm, replay_decay_gm, item_start, item_start + item_count, replay_decay_gm.indices.shape[0],
                    self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps,
                        nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)


    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, state_gm: Tensor, replay_u_gm: ReplayPool, replay_k_gm: ReplayPool, replay_decay_gm: ReplayPool,
        conv_state_gm, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.indices.shape[0] // BATCH_TILE
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        # 一个 N384 任务包含三个 N128 数据面板；当每个 batch 组的八个任务
        # 至少能占满启动网格的四分之三时，选择此任务布局。
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32

        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm,
                conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            # 在重置通道标识并转入辅助任务前，必须排空 Cube 流水线。
            # 此时 Vector 侧已没有尚未结束的生产者或消费者。
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm,
                beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm,
                conv_accepted_gm, conv_weight_gm)
        else:
            onchip_rewind(reset_sync_id=True)
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm,
                beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm,
                conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
            output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm,
            fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm,
            a_log_gm, dt_bias_gm, state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm,
            conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, replay_u_gm: ReplayPool, replay_k_gm: ReplayPool, replay_decay_gm: ReplayPool,
        conv_state_gm, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (
            out_gm,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            decay_workspace_gm,
            output_gate_workspace_gm,
            beta_workspace_gm,
            fa_workspace_gm,
            norm_exchange_gm,
            hidden_gm,
            qkv_weight_gm,
            fa_weight_gm,
            fb_weight_gm,
            beta_weight_gm,
            output_gate_weight_gm,
            output_norm_weight_gm,
            o_proj_weight_gm,
            a_log_gm,
            dt_bias_gm,
            initial_state_gm,
            replay_u_gm,
            replay_k_gm,
            replay_decay_gm,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            scale_value,
            lower_bound,
            rms_norm_eps,)
        batch_groups = replay_decay_gm.indices.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)


@jit
def _run_tp16_grid(grid, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo,
    alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps):
    """B16 的紧凑缓冲区保持静态形状，更大的 batch 沿用原有任务池。"""
    if replay_decay.indices.shape[0] == 16:
        grid.execute(out[0:128, None], _qk_view(q, 0, 128, 0, _qk_data(q).shape[1]), _qk_view(k, 0, 128, 0, _qk_data(k).shape[1]), v[0:128, None], decay[0:128, None],
            gate[0:128, None], beta[0:128, None], fa[0:128, None], norm, x[0:128, None], wqkv, wa, wb, wbeta, wz,
            gamma, wo, alog, bias, initial, replay_batches(replay_u, 0, 16),
            replay_batches(replay_k, 0, 16), replay_batches(replay_decay, 0, 16), conv, state_indices[0:16,],
            conv_accepted[0:16,], wc, scale, lower, eps)
    else:
        grid._execute_task_pool_s8(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma,
            wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc,
            scale, lower, eps)


class TP16TPSchedule(TP16GridSchedule):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = S8_SEQUENCE_LENGTH


class TP16ProjectionScheduleOperations(ProjectionScheduleOperationsFrontendOperations, TP16TPSchedule):
    """为两种投影调度共用构造逻辑和 Conv 预取操作。"""

    def __init__(
        self,
        heads,
        rows,
        width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows


class TP16S4ProjectionSchedule(S4ProjectionScheduleFrontendOperations, TP16ProjectionScheduleOperations):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        super().__init__(heads, 128, 384)
        self.seq_len = S4_SEQUENCE_LENGTH


class TP16S4ConcurrentShortRows:
    """Keep a single N128 wave while spare cores compute Beta and fused Fa/Fb."""
    def __init__(self):
        self.main = TP16S4ProjectionSchedule(TP16_HEADS)
        self.auxiliary = TP16S4AuxiliarySchedule(TP16_HEADS)
        self.backend = TP16S4BackendSchedule(TP16_HEADS)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,rows,width,policy,output_rows):
        self.main.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,rows,128,policy)
        if get_block_idx() == 30:
            self.auxiliary.beta_panel(beta,x,wbeta,0,rows,policy)
        if get_block_idx() == 31:
            self.auxiliary.decay_panel(decay,x,wa,wb,0,rows,policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.backend.execute(out,q,k,v,decay,gate,beta,gamma,wo,alog,bias,initial,u,rk,rd,scale,lower,eps,rows,policy)


class TP16S4ConcurrentProjection(TP16GridSchedule):
    """Overlap fused auxiliary row groups with the main projection tail."""
    def __init__(self):
        super().__init__(32, HIDDEN_SIZE, TP16_HEADS)
        self.seq_len = S4_SEQUENCE_LENGTH
        self.output_row_capacity = 32
        self.main = TP16S4ProjectionSchedule(TP16_HEADS)
        self.auxiliary = TP16S4AuxiliarySchedule(TP16_HEADS)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,rows,width,policy,auxiliary_core_start):
        self.main.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,rows,width,policy)
        cube_sync_all()
        vec_sync_all()
        groups = x.shape[0] // rows
        auxiliary_rank = (get_block_idx() - auxiliary_core_start + get_block_num()) % get_block_num()
        for task in range(auxiliary_rank,2 * groups,get_block_num()):
            if task < groups:
                self.auxiliary.beta_panel(beta,x,wbeta,task,rows,policy)
            else:
                self.auxiliary.decay_panel(decay,x,wa,wb,task-groups,rows,policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps)


class TP16S4MultiCoreSchedule(_S4StagedPipeline):
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads):
        self.main = TP16S4ProjectionSchedule(heads)
        self.auxiliary = TP16S4AuxiliarySchedule(heads)
        self.backend = TP16S4BackendSchedule(heads)


class _ResidentDelayedZResources:
    """复用 OProj 临时空间，同时将完整 Wo 分片保留在 L1。"""

    def __init__(
        self):
        self.output = _TiledOutputProjectionStage(256, 64, kc=256, tiles_per_core=1,
            row_capacity=64, resident_input=False, resident_weight=True, l0c_depth=1)
        self.z_weight = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=2)
        self.z_l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, 128)), depth=1)

    @jit
    def project_z(self, gate, x, weight, row, head):
        accumulator = reinterpret(self.output.l0c.next_write().reinterpret(layout=make_layout(self.output.l0c_shape), data_format="nz"), layout=make_layout((128, 128)), data_format="nz")
        for kc in range(56):
            a = reinterpret(self.output.a_l1.next_write().reinterpret(layout=make_layout(self.output.a_l1_shape), data_format="nz"), layout=make_layout((128, 128)), data_format="nz")
            b = self.z_weight.next_write()
            mem_copy(a, tile_slice(x, (128, 128), (row, kc)), options=copy_options(l2_cache_ctl=0))
            mem_copy(b, tile_slice(weight, (128, 128), (head, kc)), options=copy_options(l2_cache_ctl=1))
            l0a = self.z_l0a.next_write()
            l0a = l0a[tuple(map(slice, a.shape))]
            mem_copy(l0a, a)
            l0b = reinterpret(self.output.l0b.next_write(), layout=make_layout((128, 128)), data_format="nz")
            mem_copy(l0b, b)
            matmul(accumulator, l0a, l0b, init=kc == 0)
        mem_copy(tile_slice(gate, (128, 128), (row, head)), accumulator)


class _ResidentDelayedZSchedule(TP16GridSchedule):
    def __init__(
        self,
        block_num,
        hidden_size,
        num_heads):
        super().__init__(block_num, hidden_size, num_heads)
        self.projection_groups = QKV_PANEL_COUNT
        self.window_rows = 512
        self.minimum_rows = 8 * self.window_rows
        self.projection_weight_l2_cache_ctl = 1

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz,
        gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices,
        conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.batch_groups = replay_decay.indices.shape[0] // 16
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        self._frontend_adaptive_n384(q, k, v, decay, gate, x, wqkv, wa, wb, wz, conv,
            state_indices, conv_accepted, wc)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._frontend_adaptive_auxiliary(decay, beta, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        resources = _ResidentDelayedZResources()
        recurrent = RecurrentKDAStage(128, TP16_HEADS, state_key_unroll=4, state_update_unroll=2, preactivated_beta=beta.dtype == dtypes.float32, precomputed_qk_norms=isinstance(q, _QKWorkspace))
        output_gate = OutputGateStage()
        raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 128)))
        resources.output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        gate_context = _RawGateContext(q, gate, raw, eps)
        for chunk in range(x.shape[0] // 512):
            for ztask in range(get_block_idx(), DELAYED_GATE_TASK_COUNT, get_block_num()):
                resources.project_z(gate, x, wz, chunk * 4 + ztask // TP16_HEADS, ztask % TP16_HEADS)
            for item in range(first, 384, 64):
                batch = chunk * 64 + item % 64
                head = item // 64
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, 384, 64):
                batch = chunk * 64 + item % 64
                head = item // 64
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for piece in range(8):
                resources.output.project(out, q, wo, TP16_HEADS, chunk * 8 + piece)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)


class TP16S8BalancedProjectionStage(TP16GridSchedule):
    """Reduce repeated weight reads with exact M96/N384 groups and resident OProj."""
    def __init__(self):
        super().__init__(32, HIDDEN_SIZE, TP16_HEADS)
        self.main = Core32ProjectionSchedule(TP16_HEADS, 128, 384)
        self.main.fuse_final_gate_decay = True
        self.auxiliary = TP16S4AuxiliarySchedule(TP16_HEADS)

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps,rows,width,policy,selector):
        policy = dtypes.int32(policy)
        self.batch_groups = x.shape[0] // 128
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        self.main.fused_fa_weight = wa
        self.main.fused_fb_weight = wb
        self.main.fused_decay = decay
        self.main.main_policy = policy
        self.main.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,TP16_HEADS,rows)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        main_tasks = x.shape[0] // rows * (4 * TP16_HEADS // 3)
        auxiliary_slot = (get_block_idx() - main_tasks % get_block_num() + get_block_num()) % get_block_num()
        for task in range(auxiliary_slot, self.batch_groups, get_block_num()):
            self.auxiliary.beta_panel(beta,x,wbeta,task,128,policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,scale,lower,eps)


def _tp16_plan(model_batch, tp, cores):
    if tp != TP16_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError("requires TP16, model batch 1..32, AIC 8/16/24/28/32")
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    compact = cores >= 24 and COMPACT_CORES_PER_MODEL_BATCH * model_batch <= cores
    width = 384 if not compact and model_batch * 32 >= cores * 3 else 128
    main_rows = 128
    if cores == 32 and rows % 96 == 0:
        balanced_groups, original_groups = rows // 96, rows // 128
        balanced_jobs, original_jobs = balanced_groups * (4 * heads // 3), original_groups * (4 * heads // 3)
        balanced_waves = (balanced_jobs + cores - 1) // cores
        original_waves = (original_jobs + cores - 1) // cores
        weight_bytes = 4 * heads * TILE * HIDDEN_SIZE * 2
        if (balanced_waves == original_waves and balanced_waves * 96 < original_waves * 128
                and balanced_jobs * 96 == original_jobs * 128 and weight_bytes < 224 * 1024 * 1024):
            main_rows, width = 96, 384
    full_wave_jobs = rows // 64 * (4 * heads // 3)
    if cores == 32 and not compact and rows % 64 == 0 and full_wave_jobs == cores:
        main_rows,width = 64,384
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_m=main_rows, main_n=width,
        main_geometry=main_geometry(rows, heads, cores, main_rows, width), auxiliary_rows=128,
        kda_waves=(MODEL_HEAD_COUNT * model_batch + 2 * cores - 1) // (2 * cores), output="tp16_grid_r64", weight_policy=4 if cores == 32 and model_batch == 1 else 1)


class TP16S8DefaultStage:

    def __init__(self, heads):
        self.heads = heads
        self.grid8 = TP16GridSchedule(8, HIDDEN_SIZE, TP16_HEADS)
        self.grid16 = TP16GridSchedule(16, HIDDEN_SIZE, TP16_HEADS)
        self.grid24 = TP16GridSchedule(24, HIDDEN_SIZE, TP16_HEADS)
        self.grid28 = TP16GridSchedule(28, HIDDEN_SIZE, TP16_HEADS)
        self.grid32 = TP16GridSchedule(32, HIDDEN_SIZE, TP16_HEADS)
        self.compact32 = TP16GridSchedule(32, HIDDEN_SIZE, TP16_HEADS)
        for grid in (self.grid8, self.grid16, self.grid24, self.grid28, self.grid32):
            grid.projection_weight_l2_cache_ctl = 1

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        arguments = (out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:TP16_HEADS,], bias[0:TP16_HEADS, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps)
        if get_block_num() == 8:
            onchip_rewind(reset_sync_id=True)
            _run_tp16_grid(self.grid8, *arguments)
        elif get_block_num() == 16:
            onchip_rewind(reset_sync_id=True)
            _run_tp16_grid(self.grid16, *arguments)
        elif get_block_num() == 24:
            onchip_rewind(reset_sync_id=True)
            _run_tp16_grid(self.grid24, *arguments)
        elif get_block_num() == 28:
            onchip_rewind(reset_sync_id=True)
            _run_tp16_grid(self.grid28, *arguments)
        elif replay_decay.indices.shape[0] == 16:
            onchip_rewind(reset_sync_id=True)
            _run_tp16_grid(self.compact32, *arguments)
        else:
            onchip_rewind(reset_sync_id=True)
            self.grid32._execute_task_pool_s8(*arguments)


class TP16S8Dispatch(TP16S8DefaultStage):

    def __init__(self, heads):
        super().__init__(heads)
        self.delayed = _ResidentDelayedZSchedule(32, HIDDEN_SIZE, TP16_HEADS)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream):
        q = q.view((q.shape[0], self.heads * TILE))
        k = k.view((k.shape[0], self.heads * TILE))
        v = v.view((v.shape[0], self.heads * TILE))
        decay = decay.view((decay.shape[0], self.heads * TILE))
        gate = gate.view((gate.shape[0], self.heads * TILE))
        beta = beta.view((beta.shape[0], ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE))
        alog = alog.view((self.heads,))
        bias = bias.view((self.heads, TILE))
        conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
        wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
        if get_block_num() == 32 and x.shape[0] % self.delayed.window_rows == 0 and (x.shape[0] >= self.delayed.minimum_rows):
            self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            global_sync_all()
        else:
            TP16S8DefaultStage.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)


def _tp16_plan_s4(model_batch, tp, cores):
    """Overlap a complete main wave; use the staged schedule for multiple waves."""
    if tp != TP16_TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError('S4 requires TP16, model batch 1..32, AIC 8/16/24/28/32')
    total_rows = model_batch * tp * S4_SEQUENCE_LENGTH
    main_rows = math.gcd(total_rows, 128)
    width = 128 if total_rows <= 128 else 384
    template = int(total_rows <= 128 and 4 * TP16_HEADS <= cores - 2 and cores == 32)
    if cores == 32 and total_rows > 128:
        candidates = []
        for tile_rows in range(16, 129, 16):
            if total_rows % tile_rows:
                continue
            groups = total_rows // tile_rows
            for tile_width in (256, 384):
                jobs = groups * (4 * TP16_HEADS * TILE // tile_width)
                if jobs <= cores:
                    # Include row-dependent fused Fa/Fb work on the tail cores.
                    cost = tile_rows * (tile_width + TILE)
                    candidates.append((cost, groups, -tile_rows, tile_width))
        if candidates:
            _, _, negative_rows, width = min(candidates)
            main_rows, template = -negative_rows, 2
    return dict(main_rows=main_rows, width=width,
                policy=4 if total_rows <= 128 else 0, template=template)


class TP16TPOptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence):
        self.sequence = sequence
        if sequence == S8_SEQUENCE_LENGTH:
            self.stage = TP16S8Dispatch(TP16_HEADS)
        else:
            self.stage = TP16S4MultiCoreSchedule(TP16_HEADS)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp16',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector):
        sequence = self.sequence
        if const_expr(sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP16_HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, TP16_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP16_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP16_HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                scale,lower,eps,main_rows,width,policy,selector)
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp16',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def short_device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector):
        sequence = self.sequence
        if const_expr(sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP16_HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, TP16_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP16_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP16_HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                scale,lower,eps,main_rows,width,policy,selector)
        else:
            output_rows = main_rows if main_rows <= 128 else 128
            stage = TP16S4ConcurrentShortRows()
            stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,output_rows)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_mc2_tp16',
        op_type='MegaRecurrentKDA', inputs=('x','wqkv','wa','wb','wbeta','wz','gamma','wo','alog','bias','checkpoint','indices','accepted','wc'), outputs=('out',), inouts=('conv','replay_u','replay_k','replay_decay')))
    def balanced_device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector, auxiliary_core_start=0):
        sequence = self.sequence
        if const_expr(sequence == S8_SEQUENCE_LENGTH):
            norms = norm[D * D:,].view((q.shape[1] // D, q.shape[0] // sequence, 16))
            q = _QKWorkspace(q, norms, 0, 0, sequence, 0)
            k = _QKWorkspace(k, norms, 0, 0, sequence, 8)
            norm = norm[0:D * D,].view((D, D))
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * TP16_HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, TP16_HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, TP16_HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, TP16_HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            balanced = TP16S8BalancedProjectionStage()
            balanced.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                scale,lower,eps,main_rows,width,policy,selector)
        else:
            stage = TP16S4ConcurrentProjection()
            stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                    gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                    scale,lower,eps,main_rows,width,policy,auxiliary_core_start)

    @host
    def run(self, out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps,main_rows,width,policy,selector,cores):
        if const_expr(self.sequence == S4_SEQUENCE_LENGTH):
            if selector == 1:
                self.short_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector)


            elif selector == 2:
                row_groups = x.shape[0] // main_rows
                main_tasks = row_groups * (4 * TP16_HEADS * TILE // width)
                auxiliary_core_start = main_tasks % cores
                if auxiliary_core_start == 0:
                    # Z tasks finish their vector consumers before QKV/Conv tasks.
                    auxiliary_core_start = row_groups * (3 * TP16_HEADS * TILE // width) % cores
                self.balanced_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector,auxiliary_core_start)
            else:
                self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector)


        elif main_rows < 128 and width == 384 and cores == 32:
            self.balanced_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                record_s,scale,lower,eps,main_rows,width,policy,selector,0)
        else:
            self.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                record_s,scale,lower,eps,main_rows,width,policy,selector)


class TP16VariableLengthKDAKernel:
    """当前 TP 的变长兜底内核，PA 记录池使用各自独立的步长。"""

    @kernel
    def project(self,out,x,weight):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceProjectionStage()
        stage.project(out,x,weight)

    @kernel
    def convolve(self,out,raw,conv,indices,accepted,cu,weight,conv_stride0):
        onchip_rewind(reset_sync_id=True)
        stage = SequenceConvStage()
        stage.convolve(out,raw,conv,indices,accepted,cu,weight,conv_stride0)

    @kernel
    def recurrent(self,out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
        replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps):
        onchip_rewind(reset_sync_id=True)
        u = ReplayPool(replay_u,indices,u_stride0,TP16_HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,TP16_HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,TP16_HEADS,record_s)
        stage = SequenceRecurrentStage(TP16_HEADS)
        stage.replay(out,convout,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            u,rk,rd,checkpoint_stride0,scale,lower,eps)

    @host
    def run(self,out,x,wqkv,wa,wb,wbeta,wz,gamma,wo,wc,conv,checkpoint,indices,accepted,cu,
        alog,bias,replay_u,replay_k,replay_decay,raw,fa,decay,beta,z,convolved,gated,
        conv_stride0,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,record_s,scale,lower,eps,cores):
        self.project[cores](raw,x,wqkv)
        self.project[cores](fa,x,wa)
        self.project[cores](decay,fa,wb)
        self.project[cores](beta,x,wbeta)
        self.project[cores](z,x,wz)
        self.convolve[2*cores](convolved,raw,conv,indices,accepted,cu,wc,conv_stride0)
        self.recurrent[2*cores](gated,convolved,decay,beta,z,gamma,alog,bias,checkpoint,indices,cu,
            replay_u,replay_k,replay_decay,checkpoint_stride0,u_stride0,k_stride0,decay_stride0,
            record_s,scale,lower,eps)
        self.project[cores](out,gated,wo)


def _preactivate_decay(tp, sequence):
    return tp == TP4_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH


class PartialWindowHeadStreamSchedule(_HeadStreamSchedule):
    """Delay Z until recurrent work begins, publishing each completed pair of heads."""

    def __init__(self):
        super().__init__(4)
        self.main = PartialWindowProjectionSchedule(TP8_HEADS, 128, 384)
        self.main.projection_groups = TP8_HEADS
        self.main.panel_convolution = True
        self.aux64 = TP8TPSchedule(TP8_HEADS,128,64,128,Schedule(publish_rows=128,fa_width=64))

    @jit
    def execute(self, out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,initial,replay_u,replay_k,replay_decay,conv,indices,accepted,wc,scale,lower,eps):
        rows = x.shape[0]
        groups = ceil_div(rows, 128)
        main_rows = ceil_div(rows, groups * 16) * 16
        batches = rows // S8_SEQUENCE_LENGTH
        total = batches * TP8_HEADS
        rounds = ceil_div(total, 64)
        self.main.main_policy = dtypes.int32(4)
        self.main.main(q,k,v,gate,x,wqkv,wz,conv,indices,accepted,wc,TP8_HEADS,main_rows)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        main_tasks = groups * TP8_HEADS
        self._run_auxiliary_on_spare_cores(decay,beta,fa,x,wa,wb,wbeta,main_tasks)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux64.frontend_fb(decay,fa,wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q,k,v,decay,beta,initial,replay_u,replay_k,replay_decay,scale,lower)
        recurrent = RecurrentStage(128,TP8_HEADS,Schedule(state_load_l2_cache_ctl=2),
            state_buffer_depth=2,preactivated_beta=beta.dtype==dtypes.float32,
            preactivated_decay=_decay_data(decay).dtype==dtypes.float32,
            precomputed_qk_norms=isinstance(q,_QKWorkspace))
        output_gate = OutputGateStage()
        raw = Buffer(MemLoc.UB,dtypes.float32,make_layout((48,128)))
        gate_context = _RawGateContext(q,gate,raw,eps)
        recurrent.load_gate_params(alog,bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx()*2+get_subblock_id()
        recurrent.load_state(tile_slice(_checkpoint_head(initial,first%batches,first//batches),(128,128),(0,0)))
        zstage = PartialWindowGateProjection(main_rows,0,0,row_capacity=128)
        for ztask in range(get_block_idx(),groups*TP8_HEADS,32):
            head,group = ztask//groups,ztask%groups
            zstage.project_to_gm(x[group*main_rows:(group+1)*main_rows,None],wz,
                gate[group*main_rows:(group+1)*main_rows,head*TILE:(head+1)*TILE],head,56)
        warmup = min(self.warmup,rounds-1)
        for wave in range(warmup):
            self._recurrent_round(recurrent,context,raw,first,wave,batches,total)
        cube_sync_block_arrive(PIPE.FIXPIPE,0,mode=0)
        cube_sync_block_wait(PIPE.S,0,mode=0)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = PartialWindowHeadStreamOutput(rows)
        output.prefetch_panel(wo,0)
        cube_sync_block_arrive(PIPE.FIXPIPE,15,mode=2)
        vec_sync_block_wait(PIPE.S,15,mode=2)
        for wave in range(rounds):
            if wave >= warmup:
                self._recurrent_round(recurrent,context,raw,first,wave,batches,total)
            item = first+wave*64
            if item < total:
                _store_raw_gated_item(output_gate,gate_context,item%batches,item//batches,item)
            vec_sync_block_arrive(PIPE.MTE3,2+wave,mode=2)
            cube_sync_block_wait(PIPE.S,2+wave,mode=2)
            cube_sync_block_arrive(PIPE.FIXPIPE,8+wave,mode=0)
            cube_sync_block_wait(PIPE.S,8+wave,mode=0)
            before = wave*64//(2*batches)
            after = min((wave+1)*64,total)//(2*batches)
            for panel in range(before,after):
                output.accumulate_panel(q,panel,0)
                if panel+1 < TP8_HEADS//2:
                    output.prefetch_panel(wo,panel+1)
        output.finish(out,0)
        cube_sync_all()
        vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def _recurrent_round(self,recurrent,context,raw,first,wave,batches,total):
        item = first+wave*64
        following = item+64
        if item < total:
            _run_raw_recurrent_item(recurrent,context,item%batches,item//batches,raw,item,
                checkpoint_prefetched=True,next_batch=following%batches,
                next_head=following//batches,next_valid=following<total)

    @jit
    def _run_auxiliary_on_spare_cores(self,decay,beta,fa,x,wa,wb,wbeta,first_core):
        groups=x.shape[0]//self.aux64.auxiliary_rows
        workers=get_block_num()-first_core
        rank=get_block_idx()
        if rank>=first_core:
            for task in range(rank-first_core,groups*(1+128//self.aux64.config.fa_width),workers):
                cube_sync_all()
                vec_sync_all()
                self.aux64._run_beta_or_fa_projection(beta,fa,x,wa,wbeta,task,groups)




class PartialWindowHeadStreamTailStage:
    """Consume the same PA ABI through a separate, Host-selected device receiver."""
    def __init__(self):
        self.heads = TP8_HEADS
        self.pipeline = PartialWindowHeadStreamSchedule()

    @jit
    def execute(self,out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,initial,replay_u,replay_k,replay_decay,conv,indices,accepted,wc,
        scale,lower,eps,auxiliary_first_core):
        q=q.view((q.shape[0],self.heads*TILE))
        k=k.view((k.shape[0],self.heads*TILE))
        v=v.view((v.shape[0],self.heads*TILE))
        gate=gate.view((gate.shape[0],self.heads*TILE))
        decay=decay.view((decay.shape[0],self.heads*TILE))
        beta=beta.view((beta.shape[0],16))
        alog=alog.view((self.heads,))
        bias=bias.view((self.heads,TILE))
        conv=_ConvPool(conv.data,conv.stride0,conv.length,3*self.heads*TILE)
        wc=wc.view((3,self.heads,CONV_KERNEL,TILE))
        self.pipeline.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
            gamma,wo,alog,bias,initial,replay_u,replay_k,replay_decay,conv,indices,accepted,wc,scale,lower,eps)

class PartialWindowHeadStreamReceiver(MC2CompactTP8Kernel):
    def __init__(self,sequence,fp8_type=None,aiv_bf16=False):
        super().__init__(sequence,fp8_type,aiv_bf16)
        self.tail_auxiliary=PartialWindowHeadStreamTailStage()


class PartialWindowHeadStreamMXFP8DequantReceiver(PartialWindowHeadStreamReceiver):
    def __init__(self, sequence, fp8_type, aiv_bf16=False):
        super().__init__(sequence, fp8_type, aiv_bf16)
        self.tail_auxiliary.pipeline.main = PartialWindowProjectionScheduleMXFP8Dequant()


class TP8PairHeadWaveStage(TP8S8Dispatch):
    """Share each full-wave QKV input tile across two heads before Conv."""

    def __init__(self, heads):
        super().__init__(heads)
        self.full_row_stage = _TP8S8Core32Stage()
        self.full_row_stage.mxfp8_qkv_projection = TP8PairHeadWaveMXFP8Dequant()
        self.full_row_stage.bf16_qkv_projection = TP8PairHeadWaveBF16()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, main_rows, width, policy, selector):
        q = q.view((q.shape[0], self.heads * TILE))
        k = k.view((k.shape[0], self.heads * TILE))
        v = v.view((v.shape[0], self.heads * TILE))
        decay = decay.view((decay.shape[0], self.heads * TILE))
        gate = gate.view((gate.shape[0], self.heads * TILE))
        beta = beta.view((beta.shape[0], ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE))
        alog = alog.view((self.heads,))
        bias = bias.view((self.heads, TILE))
        conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
        wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
        self.full_row_stage.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
            wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
            conv, indices, accepted, wc, scale, lower, eps)


class TP8PairHeadWaveReceiver(MC2CompactTP8Kernel):
    def __init__(self, sequence, fp8_type=None, aiv_bf16=False):
        super().__init__(sequence, fp8_type, aiv_bf16)
        self.stage = TP8PairHeadWaveStage(TP8_HEADS)


class TP8ProjectionPipelineKernel:
    """One compiled callable and SO; original device paths contain no new condition."""

    def __init__(self,sequence,fp8_type=None,aiv_bf16=False):
        self.sequence=sequence
        self.fp8_type=fp8_type
        self.aiv_bf16=aiv_bf16

    @host
    def run(self, out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
        record_s,scale,lower,eps,main_rows,width,policy,selector,cores,mx_scale=0):
        if const_expr(self.sequence==S8_SEQUENCE_LENGTH):
            use_partial = cores==32 and x.shape[0]>128 and x.shape[0]<256
        else:
            use_partial = False
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            row_groups = ceil_div(x.shape[0], 256)
            balanced_rows = ceil_div(x.shape[0], row_groups * 16) * 16
            # The whole-panel Conv consumes full row groups. Keep padded tails
            # on the original receiver so indices are never read beyond logical B.
            use_pair_head_wave = (cores == 32 and x.shape[0] > 256
                and row_groups * balanced_rows == x.shape[0])
            if const_expr(self.fp8_type is None):
                # A full paired wave and its remaining QKV/Z tasks must fit two waves.
                pair_jobs = row_groups * (3 * TP8_HEADS // 2)
                full_pair_jobs = pair_jobs // cores * cores
                tail_jobs = 2 * (pair_jobs - full_pair_jobs) + row_groups * TP8_HEADS
                legacy_groups = ceil_div(x.shape[0], TILE)
                legacy_rows = ceil_div(x.shape[0], legacy_groups * 16) * 16
                legacy_jobs = legacy_groups * (4 * TP8_HEADS * TILE // 384)
                legacy_wave_work = ceil_div(legacy_jobs, cores) * legacy_rows * 384
                paired_wave_work = balanced_rows * (2 * TILE + TILE)
                use_pair_head_wave = (use_pair_head_wave and not self.aiv_bf16
                    and full_pair_jobs == cores and tail_jobs <= cores
                    and paired_wave_work < legacy_wave_work)
        else:
            use_pair_head_wave = False
        if use_pair_head_wave:
            receiver = TP8PairHeadWaveReceiver(self.sequence, self.fp8_type, self.aiv_bf16)
            receiver.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
        elif use_partial:
            if const_expr(self.fp8_type is None):
                receiver = PartialWindowHeadStreamReceiver(self.sequence,self.fp8_type,self.aiv_bf16)
            else:
                receiver = PartialWindowHeadStreamMXFP8DequantReceiver(self.sequence,self.fp8_type,self.aiv_bf16)
            receiver.tail_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
        else:
            original = MC2CompactTP8Kernel(self.sequence,self.fp8_type,self.aiv_bf16)
            if const_expr(original.sequence == S8_SEQUENCE_LENGTH):
                use_aligned_projection = False
                if const_expr(original.fp8_type is not None):
                    rows = x.shape[0]
                    narrow_groups = ceil_div(rows, 2 * TILE)
                    narrow_rows = ceil_div(rows, narrow_groups * 16) * 16
                    wide_groups = rows // TILE
                    narrow_jobs = narrow_groups * (4 * TP8_HEADS * TILE // 256)
                    wide_jobs = wide_groups * (4 * TP8_HEADS * TILE // 384)
                    narrow_wave_work = ceil_div(narrow_jobs, cores) * narrow_rows * 256
                    wide_wave_work = ceil_div(wide_jobs, cores) * TILE * 384
                    # Retain existing entries unless every row is covered and full-wave work decreases.
                    use_aligned_projection = (cores == 32 and selector < 0 and narrow_groups > 1
                        and rows % TILE == 0 and wide_wave_work < narrow_wave_work)
                if use_aligned_projection:
                    projection_groups = ceil_div(x.shape[0], TILE)
                    projection_jobs = projection_groups * (4 * TP8_HEADS * TILE // 384)
                    last_wave_begin = (projection_jobs - 1) // cores * cores
                    main_tail_cores = projection_jobs - last_wave_begin
                    if main_tail_cores == cores:
                        # A full wave has no empty cores; prefer Z cores over QKV decoding cores.
                        main_tail_cores = projection_groups * TP8_HEADS - last_wave_begin
                        if main_tail_cores < 0:
                            main_tail_cores = 0
                        if main_tail_cores > cores:
                            main_tail_cores = cores
                    projection_auxiliary_selector = -main_tail_cores
                    aligned_kernel = TP8AlignedProjectionMXFP8DequantKernel(original.fp8_type, original.aiv_bf16)
                    aligned_kernel.tail_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                        record_s,scale,lower,eps,main_rows,width,policy,projection_auxiliary_selector,mx_scale)
                elif selector < 0:
                    tail_kernel = TP8TailAuxiliaryKernel(original.fp8_type, original.aiv_bf16)
                    tail_kernel.tail_device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                        record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
                else:
                    original.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                        alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                        checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                        record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
            else:
                original.device[cores](out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,gamma,wo,
                    alog,bias,checkpoint,conv,indices,accepted,wc,replay_u,replay_k,replay_decay,
                    checkpoint_stride0,conv_stride0,conv_length,u_stride0,k_stride0,decay_stride0,
                    record_s,scale,lower,eps,main_rows,width,policy,selector,mx_scale)
