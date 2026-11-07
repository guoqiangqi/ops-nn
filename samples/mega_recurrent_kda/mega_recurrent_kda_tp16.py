# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off


"""TP16 实现，包含基础计算组件、S8/S4 调度和变长内核。"""


from __future__ import annotations


import dataclasses
import cannbotdsl
import math
import torch
from typing import NamedTuple
from cannbotdsl import PIPE, MemLoc, Tensor, dtypes, make_layout, TensorSpec
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdup,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vneg,
    vreduce_sum,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, idx2crd, make_tiler, tile_slice, reinterpret
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel


if __package__:
    from .mega_recurrent_kda_common import (
        TILE,
        VL,
        BETA_TILE,
        PROJECTION_KC,
        PROJECTION_KS,
        ReplayPool,
        _CheckpointPool,
        _ConvPool,
        _ProjectionOperations,
        _checkpoint_head,
        _conv_slot,
        _physical_span,
        replay_head,
        replay_batches,
    )
else:
    from mega_recurrent_kda_common import (
        TILE,
        VL,
        BETA_TILE,
        PROJECTION_KC,
        PROJECTION_KS,
        ReplayPool,
        _CheckpointPool,
        _ConvPool,
        _ProjectionOperations,
        _checkpoint_head,
        _conv_slot,
        _physical_span,
        replay_head,
        replay_batches,
    )


# 模型与向量计算维度
MODEL_HEAD_COUNT = 96
TP_DEGREE = 16
HEADS = MODEL_HEAD_COUNT // TP_DEGREE
D = 128
HIDDEN_SIZE = 7168
D_SEGMENTS = TILE // VL

# 卷积与批次分块
CONV_KERNEL = 4
BATCH_TILE = 16

# 投影分块与缓冲容量
OPROJ_KC = 256
OPROJ_KS = 64

# 同步事件与状态展开
CONV_RAW_V_TO_MTE3_EVENT = 2
KDA_STATE_KEY_UNROLL = 4
KDA_STATE_UPDATE_UNROLL = 2

# 序列路径与调度策略
S4_SEQUENCE_LENGTH = 4
S8_SEQUENCE_LENGTH = 8
S8_CHECKPOINT_PREFETCH_TOKEN = S8_SEQUENCE_LENGTH - 2
QKV_PROJECTION_COUNT = 3
PROJECTION_PANELS_PER_N384_TASK = 3
QKV_PANEL_COUNT = QKV_PROJECTION_COUNT * HEADS // PROJECTION_PANELS_PER_N384_TASK
PROJECTION_TASK_COUNT = 4 * HEADS
THREE_GROUP_HALF_PROJECTION_CORE_COUNT = 12
FOUR_GROUP_BETA_CORE_START = 24
FULL_FA_K_TILE_COUNT = 6
PROJECTION_CORES_PER_CORE_GROUP = 12
RECURRENT_CORES_PER_CORE_GROUP = 12
COMPACT_RECURRENT_CORE_COUNT = 2 * RECURRENT_CORES_PER_CORE_GROUP
COMPACT_CORES_PER_MODEL_BATCH = 24
DELAYED_GATE_TASK_COUNT = 4 * HEADS
VALID_CORES = (8, 16, 24, 28, 32)


def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """复用 AIV 标志前先确认槽位接收完成，然后并行执行投影。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


def publish_batch_group_vector_grid_to_cube(vector_flag: int, cube_flag: int):
    """将按序完成的 AIV MTE3 写入发布给全部 AIC，无需反向广播。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


class ProjectionStage(_ProjectionOperations):
    """对全部 BSH 行执行 Cube 投影，并由配对 AIV 发布结果。"""

    def __init__(
        self,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = TILE,
        row_capacity: int = 128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KC,)), depth=2, data_format="nd")
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KS,)), depth=2, data_format="nd")
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity * self.tile_width,)), depth=2, data_format="nd")
        self.l0c_shape = (self.row_count, self.tile_width)
        self.projection_half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_capacity // 2 * self.tile_width,)), depth=1).next_write().view(
            (self.row_block, self.tile_width),
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.row_capacity // 2 * self.tile_width,)),
        ).view(self.row_block, self.tile_width)
        self.projection_fp32: object


class _ResidentN384ProjectionStage:
    """采用 M128xN384 投影，为三个输出复用同一 hidden 数据面板。"""

    def __init__(
        self,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, PROJECTION_KC)), depth=2)
        self.a_l1_shape = (TILE, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0a_shape = (TILE, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((TILE // 2, TILE)))
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_2 = tile_slice(a_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_2.shape))]
                mem_copy(l0a_slot, l0a_slot_source_2)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_5 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_5.shape))]
                mem_copy(l0b_slot, l0b_slot_source_5)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_6 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_6.shape))]
                mem_copy(l0b_slot, l0b_slot_source_6)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_7 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_7.shape))]
                mem_copy(l0b_slot, l0b_slot_source_7)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((TILE // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


class GateDecayProjectionStage:
    """为门控 head 3～5 和 decay Fa 共享一次 hidden 的 K128 遍历。"""

    def __init__(
        self,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.a_l1_shape = (TILE, TILE)
        self.g_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, TILE)), depth=2)
        self.fa_weight_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0a_shape = (TILE, TILE)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c_fa = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()

    @jit
    def matmul_hidden3_fa(self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles):
        for k_idx in range(k_tiles):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, TILE), (m_group, k_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            g_l1_slot = self.g_l1.next_write()
            mem_copy(g_l1_slot, tile_slice(gate_weight_gm, (3 * TILE, TILE), (1, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            fa_weight_l1_slot = self.fa_weight_l1.next_write()
            mem_copy(fa_weight_l1_slot, tile_slice(fa_weight_gm, (TILE, TILE), (0, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot = l0a_slot[tuple(map(slice, a_l1_slot.shape))]
            mem_copy(l0a_slot, a_l1_slot)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_2 = tile_slice(g_l1_slot, (TILE, TILE), (0, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_2.shape))]
            mem_copy(l0b_slot, l0b_slot_source_2)
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_3 = tile_slice(g_l1_slot, (TILE, TILE), (1, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_3.shape))]
            mem_copy(l0b_slot, l0b_slot_source_3)
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_4 = tile_slice(g_l1_slot, (TILE, TILE), (2, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_4.shape))]
            mem_copy(l0b_slot, l0b_slot_source_4)
            matmul(self.l0c2, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, fa_weight_l1_slot.shape))]
            mem_copy(l0b_slot, fa_weight_l1_slot)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=k_idx == 0)

    @jit
    def _publish_l0c(self, workspace_gm, source_l0c, m_group, output_head, subblock_idx):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(HEADS):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot = l0a_slot[tuple(map(slice, self.fa_l1.shape))]
            mem_copy(l0a_slot, self.fa_l1)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, self.fb_l1.shape))]
            mem_copy(l0b_slot, self.fb_l1)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=True)
            self._publish_l0c(decay_workspace_gm, self.l0c_fa, m_group, output_head, subblock_idx)


class LowRankDecayStage:
    """将 f_a 保留在 L1，随后计算六个依赖它的 f_b 分块。"""

    def __init__(
        self,
        projection_stage: ProjectionStage,
        num_heads: int):
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.projection_stage.row_capacity * TILE,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.projection_stage.row_count, TILE)), data_format="nz")
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()

    @jit
    def project(self, decay_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor,
        k_tiles, subblock_idx):
        """计算 f_b(f_a(hidden))，中间结果不经 GM 中转。"""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = self.projection_stage.l0c.next_read().reinterpret(layout=make_layout(self.projection_stage.l0c_shape), data_format="nz")
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
                options=copy_options(l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl))
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(
                tile_slice(decay_workspace_gm, (self.projection_stage.row_capacity, TILE), (0, output_head)))
            vec_sync_all()


class ConvSiluStage:
    """在同一 AIV 流水线中融合 K=4 的逐通道因果 Conv1D 与 SiLU。"""

    def __init__(
        self,
        seq_len: int,
        row_block: int,
        row_capacity: int = 64):
        self.seq_len = seq_len
        self.row_block = row_block
        self.window = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)))
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL, TILE)))
        self.output_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))).view(self.row_block, TILE)
        self.raw_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))).view(self.row_block, TILE)
        self.weight_ch = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), depth=1).next_write()

    @jit
    def install_history(self, history_ub):
        mem_copy(tile_slice(self.window, (3, TILE), (0, 0)), history_ub)
        vec_sync_all()

    @jit
    def load_weight(self, weight_gm):
        mem_copy(self.weight_ch, weight_gm)
        mem_copy(tile_slice(self.weight, (CONV_KERNEL, TILE), (0, 0)), self.weight_ch)
        vec_sync_all()

    @jit
    def convolve_sequence(self, local_batch: int, raw_projection, weight_ub):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                off = segment * VL
                x0_bf16 = vload_unpack(self.window, off, unpack_mode=UnpackMode.B16_TO_B32)
                x0 = vcast(x0_bf16, dtypes.float32, mask=full)
                x1_bf16 = vload_unpack(self.window, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x1 = vcast(x1_bf16, dtypes.float32, mask=full)
                x2_bf16 = vload_unpack(self.window, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x2 = vcast(x2_bf16, dtypes.float32, mask=full)
                w0_bf16 = vload_unpack(weight_ub, off, unpack_mode=UnpackMode.B16_TO_B32)
                w0 = vcast(w0_bf16, dtypes.float32, mask=full)
                w1_bf16 = vload_unpack(weight_ub, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w1 = vcast(w1_bf16, dtypes.float32, mask=full)
                w2_bf16 = vload_unpack(weight_ub, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w2 = vcast(w2_bf16, dtypes.float32, mask=full)
                w3_bf16 = vload_unpack(weight_ub, 3 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w3 = vcast(w3_bf16, dtypes.float32, mask=full)
                for token in range(self.seq_len):
                    local_row = local_batch * self.seq_len + token
                    raw_offset = local_row * TILE
                    x3 = vload(raw_projection, raw_offset + off)
                    x3_bf16 = vcast(x3, dtypes.bfloat16, mask=full)
                    product1 = vmul(x1, w1, mask=full)
                    product01 = vmadd(x0, w0, product1, mask=full)
                    product3 = vmul(x3, w3, mask=full)
                    product23 = vmadd(x2, w2, product3, mask=full)
                    acc = vadd(product01, product23, mask=full)
                    negative_acc = vneg(acc, mask=full)
                    exp_value = vexp(negative_acc, mask=full)
                    denominator = vadds(exp_value, 1.0, mask=full)
                    activated = vdiv(acc, denominator, mask=full)
                    activated_bf16 = vcast(activated, dtypes.bfloat16, mask=full)
                    output_offset = raw_offset + off
                    vstore_pack(self.output_bf16, output_offset, activated_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    vstore_pack(self.raw_bf16, output_offset, x3_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = vcast(x3_bf16, dtypes.float32, mask=full)
                final_x0 = vcast(x0, dtypes.bfloat16, mask=full)
                final_x1 = vcast(x1, dtypes.bfloat16, mask=full)
                final_x2 = vcast(x2, dtypes.bfloat16, mask=full)
                vstore_pack(self.window, off, final_x0, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, TILE + off, final_x1, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, 2 * TILE + off, final_x2, full, pack_mode=PackMode.B32_TO_B16)
            vmem_bar("vst_vld")

    @jit
    def zero_sequence(self, local_batch: int):
        with vf(mode="simd"):
            full_bf16, _ = update_mask(TILE, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=full_bf16)
            for token in range(self.seq_len):
                local_row = local_batch * self.seq_len + token
                vstore(self.output_bf16, local_row * TILE, zero, full_bf16)
            vmem_bar("vst_vld")


class RecurrentKDAStage:
    """为一个完整的 value head 执行带回放记录的 delta 规则递推。"""

    def __init__(
        self,
        row_block: int,
        num_heads: int,
        state_key_unroll: int = KDA_STATE_KEY_UNROLL,
        state_update_unroll: int = KDA_STATE_UPDATE_UNROLL,
        state_buffer_depth: int = 1):
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state_ring = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((self.row_block, TILE)), depth=state_buffer_depth)
        self.state = self.state_ring.next_write()
        self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.decay_exp = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.ub_value = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VL)))
        self.out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.value = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.row_block)), depth=2)
        self.state_key_sums = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.delta_row = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        # PA 状态接口以 FP32 输出修正量 U，以 FP16 输出归一化 K。
        # 本阶段的递推计算和寄存器中保留的中间状态仍使用 FP32。
        self.replay_u = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)), depth=1)
        self.replay_k = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((1, TILE)), depth=1)
        self.replay_decay = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)), depth=1)
        self.raw_query = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_key = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_g = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_beta = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, VL)), depth=2)
        self.dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads, TILE)))
        self.a_log = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads,)))

    def load_gate_params(self, a_log_gm, dt_bias_gm):
        mem_copy(self.a_log, a_log_gm)
        mem_copy(self.dt_bias, dt_bias_gm)

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=2))

    def prefetch_inputs(self, raw_key_gm, raw_query_gm, raw_g_gm, value_gm, raw_beta_gm):
        mem_copy(self.raw_query.next_write(), raw_query_gm)
        mem_copy(self.raw_key.next_write(), raw_key_gm)
        mem_copy(self.raw_g.next_write(), raw_g_gm)
        mem_copy(tile_slice(self.raw_beta.next_write(), (1, 1), (0, 0)), raw_beta_gm)
        mem_copy(self.value.next_write(), value_gm)

    @jit
    def normalize_qk(self, scale_value: float):
        raw_query = self.raw_query.next_read()
        raw_key = self.raw_key.next_read()
        replay_k = self.replay_k.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            query_pre_bf16 = vload_unpack(raw_query, 0, unpack_mode=UnpackMode.B16_TO_B32)
            query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
            query_post_bf16 = vload_unpack(raw_query, VL, unpack_mode=UnpackMode.B16_TO_B32)
            query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
            key_pre_bf16 = vload_unpack(raw_key, 0, unpack_mode=UnpackMode.B16_TO_B32)
            key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
            key_post_bf16 = vload_unpack(raw_key, VL, unpack_mode=UnpackMode.B16_TO_B32)
            key_post = vcast(key_post_bf16, dtypes.float32, mask=full)
            query_pre_square = vmul(query_pre, query_pre, mask=full)
            query_pre_sum = vreduce_sum(query_pre_square, mask=full)
            query_post_square = vmul(query_post, query_post, mask=full)
            query_post_sum = vreduce_sum(query_post_square, mask=full)
            key_pre_square = vmul(key_pre, key_pre, mask=full)
            key_pre_sum = vreduce_sum(key_pre_square, mask=full)
            key_post_square = vmul(key_post, key_post, mask=full)
            key_post_sum = vreduce_sum(key_post_square, mask=full)
            lane0, _ = update_mask(1, elem_bits=32)
            query_sum = vadd(query_pre_sum, query_post_sum, mask=lane0)
            key_sum = vadd(key_pre_sum, key_post_sum, mask=lane0)
            query_sum_eps = vadds(query_sum, 1e-6, mask=lane0)
            query_norm = vsqrt(query_sum_eps, mask=lane0)
            key_sum_eps = vadds(key_sum, 1e-6, mask=lane0)
            key_norm = vsqrt(key_sum_eps, mask=lane0)
            full, _ = update_mask(VL, elem_bits=32)
            query_denom = vdup(query_norm, mask=full)
            key_denom = vdup(key_norm, mask=full)
            query_pre = vdiv(query_pre, query_denom, mask=full)
            query_pre = vmuls(query_pre, scale_value, mask=full)
            vstore(self.query, 0, query_pre, full)
            query_post = vdiv(query_post, query_denom, mask=full)
            query_post = vmuls(query_post, scale_value, mask=full)
            vstore(self.query, VL, query_post, full)
            key_pre = vdiv(key_pre, key_denom, mask=full)
            vstore(self.key, 0, key_pre, full)
            key_pre_fp16 = vcast(key_pre, dtypes.float16, mask=full)
            vstore_pack(replay_k, 0, key_pre_fp16, full, pack_mode=PackMode.B32_TO_B16)
            key_post = vdiv(key_post, key_denom, mask=full)
            vstore(self.key, VL, key_post, full)
            key_post_fp16 = vcast(key_post, dtypes.float16, mask=full)
            vstore_pack(replay_k, VL, key_post_fp16, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        raw_g = self.raw_g.next_read()
        raw_beta = self.raw_beta.next_read()
        value_slot = self.value.next_read()
        replay_decay = self.replay_decay.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.a_log, value_head)
            alpha = vexp(alpha, mask=full)
            negative_alpha = vneg(alpha, mask=full)
            gate_offset = value_head * TILE
            raw_gate_pre_bf16 = vload_unpack(raw_g, 0, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            raw_gate_post_bf16 = vload_unpack(raw_g, VL, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            gate_bias_post = vload(self.dt_bias, gate_offset + VL)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(one, activated_pre, mask=full)
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(one, activated_post, mask=full)
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            vstore(replay_decay, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, VL, decay_exp_post, full)
            vstore(replay_decay, VL, decay_exp_post, full)

            beta_logit_bf16 = vload_unpack(raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32)
            beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
            beta = vneg(beta_logit, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(value_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, VL, value_post, full)

    @jit
    def compute_delta(self):
        replay_u = self.replay_u.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            decay_key_pre = vmul(decay_pre, key_pre, mask=mask)
            decay_key_post = vmul(decay_post, key_post, mask=mask)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_key_unroll):
                offset = dv * TILE
                state_key_pre = vload(self.state, offset)
                state_key_post = vload(self.state, offset + VL)
                state_key_post = vmul(state_key_post, decay_key_post, mask=mask)
                state_key = vmadd(state_key_pre, decay_key_pre, state_key_post, mask=mask)
                state_key_sum = vreduce_sum(state_key, mask=mask)
                vstore_first(self.state_key_sums, dv, state_key_sum)
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            beta = vload_broadcast(self.ub_beta, 0)
            value_pre = vload(self.ub_value, 0)
            state_key_sum_pre = vload(self.state_key_sums, 0)
            residual_pre = vsub(value_pre, state_key_sum_pre, mask=mask)
            delta_pre = vmul(residual_pre, beta, mask=mask)
            vstore(self.delta_row, 0, delta_pre, mask)
            vstore(replay_u, 0, delta_pre, mask)
            value_post = vload(self.ub_value, VL)
            state_key_sum_post = vload(self.state_key_sums, VL)
            residual_post = vsub(value_post, state_key_sum_post, mask=mask)
            delta_post = vmul(residual_post, beta, mask=mask)
            vstore(self.delta_row, VL, delta_post, mask)
            vstore(replay_u, VL, delta_post, mask)

    @jit
    def update_state(self):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            query_pre = vload(self.query, 0)
            query_post = vload(self.query, VL)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_update_unroll):
                offset = dv * TILE
                delta = vload_broadcast(self.delta_row, dv)
                state_pre = vload(self.state, offset)
                update_pre = vmul(delta, key_pre, mask=mask)
                state_pre = vmadd(state_pre, decay_pre, update_pre, mask=mask)
                state_post = vload(self.state, offset + VL)
                update_post = vmul(delta, key_post, mask=mask)
                state_post = vmadd(state_post, decay_post, update_post, mask=mask)
                vstore(self.state, offset, state_pre, mask)
                vstore(self.state, offset + VL, state_post, mask)
                output_post = vmul(state_post, query_post, mask=mask)
                output = vmadd(state_pre, query_pre, output_post, mask=mask)
                output = vreduce_sum(output, mask=mask)
                vstore_first(self.out, dv, output)

    @jit
    def publish_replay_k(self, replay_k_gm):
        """发布归一化生成的 FP16 K 记录。"""
        mem_copy(replay_k_gm, self.replay_k.next_read())

    @jit
    def publish_replay_decay(self, replay_decay_gm):
        """发布门控激活生成的 FP32 decay 记录。"""
        mem_copy(replay_decay_gm, self.replay_decay.next_read())

    @jit
    def publish_replay_u(self, replay_u_gm):
        """发布 delta 计算生成的 FP32 修正量。"""
        mem_copy(replay_u_gm, self.replay_u.next_read())


class OutputGateStage:
    """为一个完整的 value head 执行 RMSNorm 和 sigmoid 输出门控。"""

    def __init__(self):
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE,)))
        self.gate_input = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.output = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)

    @jit
    def load_gamma(self, output_norm_weight_gm: Tensor):
        mem_copy(self.gamma_fp32, output_norm_weight_gm)

    def issue_gate(self, gate_gm):
        mem_copy(self.gate_input.next_write(), gate_gm)


    @jit
    def apply_and_store(self, output_gm, rms_norm_eps: float, recurrent_output):
        """执行 FP32 RMSNorm 和 sigmoid，并发布门控后的 BF16 结果。"""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            raw_pre = vload(recurrent_output, 0)
            raw_post = vload(recurrent_output, VL)
            sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
            sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
            total_sum = vadd(vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full)
            mean_square = vmuls(total_sum, 1.0 / TILE, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(one, root_mean_square, mask=full)
            for segment in range(D_SEGMENTS):
                offset = segment * VL
                raw = vload(recurrent_output, offset)
                gamma = vload(self.gamma_fp32, offset)
                normalized = vmul(raw, inverse_rms, mask=full)
                normalized = vmul(normalized, gamma, mask=full)
                gate_bf16 = vload_unpack(gate_input_slot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                gate = vcast(gate_bf16, dtypes.float32, mask=full)
                activated_gate = vneg(gate, mask=full)
                activated_gate = vexp(activated_gate, mask=full)
                activated_gate = vadds(activated_gate, 1.0, mask=full)
                activated_gate = vdiv(one, activated_gate, mask=full)
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16)
        mem_copy(output_gm, output_slot)


@jit
def _recurrent_item_index(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """在每个完整的 OProj 发布块内，先按 head、再按 batch 排列任务。

    最后一个块使用实际 batch 数，填充任务不会读取或覆盖其他请求的状态。
    发布计数仍采用任务的顺序编号。
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    return batch * num_heads + head


@jit
def prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size: int, seq_len: int,
    num_heads: int, row_block: int, nb_group_batch: int = 1):
    """为一个完整的 batch/head 任务发起 token 0 的输入读取。"""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(q_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(v_workspace_gm, (1, row_block), (base, value_head)),
        tile_slice(beta_workspace_gm, (1, 1), (base, value_head)))
    output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head)))


@jit
def prefetch_checkpoint_state(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, item,
    batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int = 1):
    """读取一个 batch/head 任务的只读检查点。"""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    recurrent_stage.load_state(
        tile_slice(_checkpoint_head(initial_state_gm, batch_index, value_head), (row_block, TILE), (0, 0)))


@jit
def run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm,
    replay_decay_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int,
    scale_value: float, lower_bound: float, rms_norm_eps: float, defer_final_snapshot: bool = False,
    first_inputs_prefetched: bool = False, first_state_prefetched: bool = False, next_item_stride: int = 0,
    nb_group_batch: int = 1, checkpoint_prefetched: bool = False):
    """按 NB 顺序执行任务，并对 token 和状态预取沿用同一顺序。"""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads,
                row_block, nb_group_batch=nb_group_batch)
        if const_expr(checkpoint_prefetched):
            recurrent_stage.state = recurrent_stage.state_ring.next_read()
        elif not const_expr(first_state_prefetched):
            recurrent_stage.load_state(
                tile_slice(_checkpoint_head(initial_state_gm, batch_index, value_head), (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(tile_slice(
                replay_head(replay_k_gm, batch_index, value_head), (1, TILE), (token, 0)))
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(tile_slice(
                replay_head(replay_decay_gm, batch_index, value_head), (1, TILE), (token, 0)))
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)),
                    tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(
                    tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            if const_expr(checkpoint_prefetched):
                if token == seq_len - 2 and next_item_stride > 0:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        next_batch, next_head = idx2crd(
                            _recurrent_item_index(next_item, batch_size, num_heads, nb_group_batch),
                            [batch_size, num_heads])
                        next_state = recurrent_stage.state_ring.next_write()
                        mem_copy(next_state,
                            tile_slice(_checkpoint_head(initial_state_gm, next_batch, next_head),
                                (row_block, TILE), (0, 0)),
                            options=copy_options(l2_cache_ctl=recurrent_stage.load_policy))
            recurrent_stage.compute_delta()
            recurrent_stage.publish_replay_u(tile_slice(
                replay_head(replay_u_gm, batch_index, value_head), (1, row_block), (token, 0)))
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(
                tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)), rms_norm_eps, recurrent_stage.out)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm,
                            v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item,
                            batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        if not const_expr(checkpoint_prefetched):
                            prefetch_checkpoint_state(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm,
                                next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)


class _TiledOutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64):
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, HEADS * TILE)))
        else:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * (768 if self.resident_input else self.kc),)), depth=1 if self.resident_input else 2, data_format="nd")
        self.a_l1_shape = (self.row_count, 768 if self.resident_input else self.kc)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * self.ks,)), depth=2, data_format="nd")
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity * self.tile_width,)), depth=l0c_depth, data_format="nd")
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """将当前 AIC 负责的完整输出宽度、K768 的 NZ 权重分片保留在 L1。"""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, HEADS * TILE), (get_block_idx(), 0)),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """计算分配给各 AIC 的输出分块。"""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, 768), (0, 0)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
                        mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                        l0a_slot_source_5 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_5.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_5)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_14 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_14.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_14)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator,
                    options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))


class BetaZSharedStage:
    """为最后一个门控 head 和 Beta 共享一次 hidden KC 读取。"""

    def __init__(
        self,
        rows,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.rows = rows
        self.half = rows // 2
        self.a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 256,)), depth=2, data_format="nd")
        self.a_shape = (rows, 256)
        self.z = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2)
        self.la = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128 * 128,)), depth=2, data_format="nd")
        self.la_shape = (rows, 128)
        self.lz = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
        self.lb = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((16, 128)), depth=2)
        self.cz = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * 128,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((rows, 128)), data_format="nz")
        self.cb = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * 16,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((rows, 16)), data_format="nz")

    @jit
    def project(self, hidden_gm, z_weight_gm, beta_weight_gm, z_gm, beta_gm, subblock):
        beta_l1 = Buffer(
            MemLoc.L1,
            beta_weight_gm.dtype,
            beta_weight_gm.layout,
            physical_layout=beta_weight_gm.physical_layout,
        )
        mem_copy(beta_l1, beta_weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc in range(HIDDEN_SIZE // PROJECTION_KC):
            a_slot = self.a.next_write().reinterpret(layout=make_layout(self.a_shape), data_format="nz")
            mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            z_slot = self.z.next_write()
            mem_copy(z_slot, tile_slice(z_weight_gm, (128, 256), (5, kc)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(2):
                la_slot = self.la.next_write().reinterpret(layout=make_layout(self.la_shape), data_format='nz')
                la_slot_source = tile_slice(a_slot, (128, 128), (0, ks))
                la_slot = la_slot[tuple(map(slice, la_slot_source.shape))]
                mem_copy(la_slot, la_slot_source)
                mem_copy(self.lz, tile_slice(z_slot, (128, 128), (0, ks)))
                matmul(self.cz, la_slot, self.lz, init=kc == 0 and ks == 0)
                lb_slot = self.lb.next_write()
                mem_copy(lb_slot, tile_slice(beta_l1, (16, 128), (0, kc * 2 + ks)))
                matmul(self.cb, la_slot, lb_slot, init=kc == 0 and ks == 0)
        mem_copy(z_gm[0:self.rows, None], self.cz)
        mem_copy(beta_gm[0:self.rows, None], self.cb)
        cube_sync_all()


class _Projection384Operations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_3 = tile_slice(a_l1_slot, (self.rows, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_3.shape))]
                mem_copy(l0a_slot, l0a_slot_source_3)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_8 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_8.shape))]
                mem_copy(l0b_slot, l0b_slot_source_8)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_9 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_9.shape))]
                mem_copy(l0b_slot, l0b_slot_source_9)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_10 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_10.shape))]
                mem_copy(l0b_slot, l0b_slot_source_10)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.rows // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(
                    workspace_gm[start: start + valid, output_head * TILE: (output_head + 1) * TILE],
                    source[0:valid, None])
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (self.rows, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


class OutputProjectionStage:
    """共用输出投影，分块映射和缓冲区大小在编译期确定。"""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
        num_heads: int,
        allow_tail: bool = False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, self.num_heads * TILE)),
            )
        else:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * (self.num_heads * TILE if self.resident_input else self.kc),)), depth=1 if self.resident_input else 2, data_format="nd")
        self.a_l1_shape = (self.row_count, self.num_heads * TILE if self.resident_input else self.kc)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * self.ks,)), depth=2, data_format="nd")
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity * self.tile_width,)), depth=l0c_depth, data_format="nd")
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """将当前 AIC 负责的完整输出宽度、K768 的 NZ 权重分片保留在 L1。"""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE),
                    (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """计算分配给各 AIC 的输出分块。"""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
                        if const_expr(self.allow_tail):
                            mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc: (kc_idx + 1) * self.kc],
                                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                        else:
                            mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)),
                                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                        l0a_slot_source_6 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_6.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_6)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_15 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_15.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_15)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)),
                                tile_slice(accumulator, (32, self.tile_width), (row, 0)),
                                options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                    else:
                        mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)),
                            accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator,
                        options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))


@dataclasses.dataclass(frozen=True)
class Schedule:
    """保存当前 TP 的编译期分块与缓存策略。"""

    ragged_output: bool = False
    ragged_main: bool = False
    main_rows: int = 128
    auxiliary_rows: int = 0
    main_width: int = 384
    split_fb: bool = True
    publish_rows: int = 64
    resident_output_weight: bool = True
    state_update_unroll: int = 2
    main_weight_l2_cache_ctl: int = 4
    state_store_l2_cache_ctl: int = 4
    state_load_l2_cache_ctl: int = 2
    fa_width: int = 128
    auxiliary_weight_l2_cache_ctl: int = 4
    output_kc: int = 0

    def __post_init__(self):
        if self.fa_width not in (32, 64, 128):
            raise ValueError("unsupported Fa partition width")
        if self.fa_width != 128 and (not self.split_fb):
            raise ValueError("partitioned Fa requires split_fb")
        if self.main_weight_l2_cache_ctl not in (0, 4):
            raise ValueError("main_weight_l2_cache_ctl must be 0 or 4")
        if self.auxiliary_weight_l2_cache_ctl not in (0, 4):
            raise ValueError("auxiliary_weight_l2_cache_ctl must be 0 or 4")
        if self.output_kc not in (0, 128, 256, 384):
            raise ValueError("output_kc must be 0,128,256 or384")
        if self.state_store_l2_cache_ctl not in (0, 4):
            raise ValueError("state_store_l2_cache_ctl must be 0 or 4")
        if self.state_load_l2_cache_ctl not in (0, 2, 4):
            raise ValueError("state_load_l2_cache_ctl must be 0, 2 or 4")
        if self.ragged_main and self.main_width != 256:
            raise ValueError("ragged_main requires N256")
        if self.main_width not in (128, 256, 384):
            raise ValueError("main_width must be 128,256,384")
        if self.main_rows not in (32, 64, 128, 256):
            raise ValueError("main_rows must be 32,64,128,256")
        if self.main_rows == 256 and self.main_width != 256:
            raise ValueError("M256 requires the N256 projection stage")
        if self.auxiliary_rows not in (0, 16, 32, 64, 128):
            raise ValueError("auxiliary_rows must be 0,16,32,64,128")
        if self.publish_rows not in (16, 32, 64, 128, 256):
            raise ValueError("publish_rows must be 16,32,64,128,256")
        if self.state_update_unroll not in (1, 2, 4):
            raise ValueError("state_update_unroll must be 1,2,4")


class RecurrentStage(RecurrentKDAStage):
    """保持运行中的状态为 FP32，并沿用对应调度的检查点加载策略。"""

    def __init__(
        self,
        row_block,
        num_heads,
        config,
        state_buffer_depth: int = 1):
        super().__init__(row_block, num_heads, state_key_unroll=4,
            state_update_unroll=config.state_update_unroll, state_buffer_depth=state_buffer_depth)
        self.store_policy = config.state_store_l2_cache_ctl
        self.load_policy = config.state_load_l2_cache_ctl

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=self.load_policy))


class _Core32ProjectionOperations(_Projection384Operations):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)),
                (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_4 = tile_slice(a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128))[0:self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))


    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, make_tiler((self.rows, TILE), alignment=(16, 16)), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            b = self.b_l1.next_write()
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows: group * self.rows + valid,
                    kc * 256: (kc + 1) * 256,], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)),
                    options=copy_options(l2_cache_ctl=0))
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
            for ks in range(4):
                l0a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_source_2 = tile_slice(a, (256, 64), (0, ks * 64 // 64))[0:self.rows, None]
                l0a = l0a[tuple(map(slice, l0a_source_2.shape))]
                mem_copy(l0a, l0a_source_2)
                l0b = self.l0b.next_write()
                l0b_source_3 = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source_3.shape))]
                mem_copy(l0b, l0b_source_3)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write()
                l0b_source_4 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_4.shape))]
                mem_copy(l0b, l0b_source_4)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)


@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))


class _DynamicProjectionOperations(_Core32ProjectionOperations):
    """复用投影组件，并在运行时选择权重缓存策略。"""

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)


class N384ProjectionStage(_DynamicProjectionOperations):
    def __init__(
        self,
        rows=128,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * PROJECTION_KC,)), depth=2, data_format="nd")
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128 * PROJECTION_KS,)), depth=2, data_format="nd")
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format="nz")
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format="nz")
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format="nz")
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1).next_write().view((self.rows // 2, TILE))
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1).next_write().view((self.rows // 2, TILE))
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1).next_write().view((self.rows // 2, TILE))
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,))).view(self.rows // 2, TILE)
        self.projection_fp32: object


class N256ProjectionStage(_DynamicProjectionOperations):
    def __init__(
        self,
        rows,
        allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256 * 256,)), depth=2, data_format="nd")
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256 * 64,)), depth=2, data_format="nd")
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((rows, 128)), data_format="nz")
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((rows, 128)), data_format="nz")
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((256 // 2) * 128,)), depth=1)
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,))).view(rows // 2, 128)


    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class S4ProjectionStage(ProjectionStage):
    """采用 N128 投影，逻辑行数为 M16～M128，片上容量固定。

    仅对逻辑有效行执行读取、累加和发布。较大的分配空间表示编译器容量，
    不表示对 hidden 输入填充，也不会扩大 GM 搬运范围。
    """

    def __init__(self, rows, width=128):
        super().__init__(rows, 0, 0, tile_width=width, row_capacity=128)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        for kc in range(k_tiles * TILE // PROJECTION_KC):
            left = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(left, tile_slice(hidden_gm,
                make_tiler((self.row_count, PROJECTION_KC), alignment=(16, 16)), (0, kc)))
            right = self.b_l1.next_write()
            _copy_weight_with_policy(right,
                tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc)),
                self.weight_l2_cache_ctl)
            self.accumulate_panel(accumulator, left, right, 0, kc == 0)

    @jit
    def accumulate_panel(self, accumulator, left, right, first_k, init):
        for ks in range(PROJECTION_KC // PROJECTION_KS):
            a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format="nz")
            b = self.l0b.next_write()
            mem_copy(a, tile_slice(left, (self.row_capacity, PROJECTION_KS), (0, ks))[0:self.row_count, None])
            mem_copy(b, tile_slice(right, (self.tile_width, PROJECTION_KS), (0, first_k + ks)))
            matmul(accumulator, a, b, init=init and ks == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        for ks in range(TILE // PROJECTION_KS):
            a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format="nz")
            b = self.l0b.next_write()
            mem_copy(a, tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks))[0:self.row_count, None])
            mem_copy(b, tile_slice(weight_l1, (TILE, PROJECTION_KS), (0, ks)))
            matmul(accumulator, a, b, init=ks == 0)


class S4BetaProjectionStage(S4ProjectionStage):
    """保留完整的 NZ beta 分配及其 head 维度的物理填充。"""

    def __init__(self, rows, width):
        # K128 数据面板使完整的 N32 NZ 权重和两个 A 槽位
        # 能放入与现有 DynamicBetaStage 相同的 L1 容量预算。
        self.row_count = rows
        self.row_capacity = 128
        self.tile_width = width
        self.row_block = rows // 2
        self.weight_l2_cache_ctl = 0
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16,
            make_layout((128 * 128,)), depth=2, data_format="nd")
        self.a_l1_shape = (rows, 128)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16,
            make_layout((128 * 64,)), depth=2, data_format="nd")
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((width, 64)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32,
            make_layout((128 * width,)), depth=2, data_format="nd")
        self.l0c_shape = (rows, width)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        resident = Buffer(MemLoc.L1, weight_gm.dtype, weight_gm.layout,
            physical_layout=weight_gm.physical_layout)
        _copy_weight_with_policy(resident, weight_gm, self.weight_l2_cache_ctl)
        for kc in range(k_tiles):
            left = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(left, tile_slice(hidden_gm,
                make_tiler((self.row_count, 128), alignment=(16, 16)), (0, kc)))
            for ks in range(2):
                a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format="nz")
                b = self.l0b.next_write()
                mem_copy(a, tile_slice(left, (self.row_capacity, 64), (0, ks))[0:self.row_count, None])
                mem_copy(b, tile_slice(resident, (self.tile_width, 64), (0, kc * 2 + ks)))
                matmul(accumulator, a, b, init=kc == 0 and ks == 0)


class S4LowRankStage(LowRankDecayStage):
    """融合 Fa/Fb，严格限定逻辑行范围，并保留 Fa 到 BF16 的舍入。"""

    @jit
    def project(self, decay, x, wa, wb, k_tiles, subblock):
        stage = self.projection_stage
        stage.matmul_hidden(x, wa, 0, k_tiles)
        result = stage.l0c.next_read().reinterpret(layout=make_layout(stage.l0c_shape), data_format="nz")
        mem_copy(self.fa_l1, result)
        for head in range(self.num_heads):
            _copy_weight_with_policy(self.fb_l1, tile_slice(wb, (TILE, TILE), (head, 0)),
                stage.weight_l2_cache_ctl)
            stage.matmul_resident(self.fa_l1, self.fb_l1)
            stage.publish_result(decay[0:stage.row_count, head * TILE:(head + 1) * TILE])
            vec_sync_all()


class S4OutputProjectionStage(OutputProjectionStage):
    """输出投影仅处理有效行，在所有支持的核数配额下覆盖全部输出分块。"""

    def __init__(self, rows, heads, resident=False):
        super().__init__(256, rows, kc=384 if resident else 256,
            row_capacity=64 if resident else 128,
            num_heads=heads, resident_weight=resident, tiles_per_core=1)

    @jit
    def prefetch_weight(self, weight):
        if const_expr(self.resident_weight):
            if get_block_idx() < HIDDEN_SIZE // self.tile_width:
                _copy_weight_with_policy(self.b_l1,
                    tile_slice(weight, (self.tile_width, self.num_heads * TILE), (get_block_idx(), 0)),
                    self.weight_l2_cache_ctl)

    @jit
    def project(self, out, gated, weight, heads, chunk):
        start = chunk * self.row_count
        wave = gated[start:start + self.row_count, None]
        for column in range(get_block_idx(), HIDDEN_SIZE // self.tile_width, get_block_num()):
            accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
            for kc in range(heads * TILE // self.kc):
                left = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
                mem_copy(left, wave[None, kc * self.kc:(kc + 1) * self.kc])
                if const_expr(self.resident_weight):
                    right = tile_slice(self.b_l1, (self.tile_width, self.kc), (0, kc))
                else:
                    right = self.b_l1.next_write()
                    _copy_weight_with_policy(right,
                        tile_slice(weight, (self.tile_width, self.kc), (column, kc)),
                        self.weight_l2_cache_ctl)
                for ks in range(self.kc // self.ks):
                    a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format="nz")
                    b = self.l0b.next_write()
                    mem_copy(a, tile_slice(left, (self.row_capacity, self.ks), (0, ks))[0:self.row_count, None])
                    mem_copy(b, tile_slice(right, (self.tile_width, self.ks), (0, ks)))
                    matmul(accumulator, a, b, init=kc == 0 and ks == 0)
            mem_copy(out[start:start + self.row_count,
                column * self.tile_width:(column + 1) * self.tile_width], accumulator)
        cube_sync_all()


class _GridSchedule:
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
    def _run_qkvg_task(self, projection_stage: ProjectionStage, conv_stage: ConvSiluStage, hidden_gm: Tensor,
        q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count,
        subblock_idx, k_tiles):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)))
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history, (1, TILE),
                                            (local_batch * (CONV_KERNEL - 1) + history_row, 0)),
                                    tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_row, candidate_head)),
                                    tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32,
                                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)),
                                    tile_slice(
                                        conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                    conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm, (projection_stage.row_capacity, TILE), (0,
                            projection_head - 2 * self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(
                tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage, conv_stage: ConvSiluStage,
        low_rank_stage: LowRankDecayStage, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind,
        projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm,
                conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind,
                projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                        tile_slice(state_view[history_offset: history_offset + CONV_KERNEL - 1, None],
                            (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage, conv_stage: ConvSiluStage,
        selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor, m_group, n_macro,
        batch_base, batches_per_subblock, subblock_idx, panel):
        """处理一个驻留的 N128 累加器，同时让 Cube 保留另外两个。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index < 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(state_view[0:2, None], (2, TILE), (0, logical_n)),
                        tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(
                        tile_slice(state_view[2: 2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)),
                        tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage, conv_stage: ConvSiluStage,
        selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock,
        subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """将每组的八个 M128xN384 任务均衡分配到启动网格。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2

        # 按 N 优先排序，保留已经验证的 B64 映射。运行时网格步长
        # 使 28 AIC 和 32 AIC 启动时的任务数都保持均衡。
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage(self.seq_len, TILE // 2)
                selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)))
                if n_macro < QKV_PANEL_COUNT:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - QKV_PANEL_COUNT, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm,
                    k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm,
                    conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """将 Beta 和多波次 decay 任务分配给负载最轻的 AIC。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm,
                    tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage(row_count=TILE, row_capacity=TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)), tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, replay_decay_gm: ReplayPool, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """严格沿用主机模型的任务顺序，各核独立推进，不使用网格屏障。"""
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.indices.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm,
                fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
                conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)

        # M128 占用 L0C 空间。将地址和标识复用于 M64 前，先排空本核流水线；
        # LowerRingBuffer 负责结束配对 AIV 的 CrossCore 资源生命周期。
        # 这些操作都在核内完成，不使用网格屏障。
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < THREE_GROUP_HALF_PROJECTION_CORE_COUNT):
            half_stage = ProjectionStage(row_count=64, row_capacity=64, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + (block_idx % 2) * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm,
                fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
                conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else THREE_GROUP_HALF_PROJECTION_CORE_COUNT if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage(row_count=32, row_capacity=32, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm, projection_head, k_tiles)
            quarter_stage.publish(tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= THREE_GROUP_HALF_PROJECTION_CORE_COUNT and block_idx <= 20 and block_idx % 4 == 0:
                beta_group = (block_idx - THREE_GROUP_HALF_PROJECTION_CORE_COUNT) // 4
        else:
            if block_idx >= FOUR_GROUP_BETA_CORE_START and block_idx < 28:
                beta_group = block_idx - FOUR_GROUP_BETA_CORE_START
        if beta_group >= 0:
            beta_stage = ProjectionStage(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm,
                tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, replay_decay_gm: ReplayPool, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.indices.shape[0] // BATCH_TILE
        task_count = groups * PROJECTION_TASK_COUNT
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))

        projection_stage = ProjectionStage(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // PROJECTION_TASK_COUNT
                projection = task - group * PROJECTION_TASK_COUNT
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)),
                    tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(v_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm,
                    conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm,
                    projection_kind=(0 if projection < 18 else 1),
                    projection_head=(projection if projection < 18 else projection - 18), batch_start=batch_start,
                    batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)

        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start

        if aux_kind == 0:
            auxiliary_stage = ProjectionStage(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)), tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm,
                tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
        output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm,
        fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm,
        conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage(
                self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm,
                conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx,
                k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * FULL_FA_K_TILE_COUNT if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = FULL_FA_K_TILE_COUNT if block_idx < 21 else 5
                accumulator = projection_stage.l0c.next_write().reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format="nz")
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = projection_stage.a_l1.next_write().reinterpret(layout=make_layout(projection_stage.a_l1_shape), data_format="nz")
                    b_slot = projection_stage.b_l1.next_write()
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)),
                        options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)),
                        options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = projection_stage.l0a.next_write().reinterpret(layout=make_layout(projection_stage.l0a_shape), data_format="nz")
                        b_input = projection_stage.l0b.next_write()
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(norm_exchange_gm, projection_stage.l0c.next_read().reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format="nz"), options=copy_options(atomic_add=True))
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format="nz")
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)), projection_stage.l0c.next_read().reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format="nz"))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64 * 128,))).view(self.projection_row_block, 128)
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64 * 128,))).view(self.projection_row_block, 128)
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(
                    tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)),
                    acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(
                    acc_half,
                    tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(
                    tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)),
                    f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm,
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format="nd").next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format="nz")
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, 5)), projection_stage.l0c.next_read().reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format="nz"))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, replay_u_gm: ReplayPool, replay_k_gm: ReplayPool, replay_decay_gm: ReplayPool,
        conv_state_gm, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = (
                group_idx * 9 + local_idx
                if local_idx < 9
                else (
                    18 + group_idx * 3 + local_idx - 9
                    if local_idx < PROJECTION_CORES_PER_CORE_GROUP
                    else PROJECTION_TASK_COUNT + group_idx
                    if local_idx == PROJECTION_CORES_PER_CORE_GROUP
                    else 26 + group_idx * 3 + local_idx - 13))
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage(self.row_count, self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage(
                self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)))
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(
                            tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index >= 0:
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(
                                        tile_slice(selected_history, (1, TILE),
                                            (local_batch * (CONV_KERNEL - 1) + history_row, 0)),
                                        tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index < 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for cache_row in range(2):
                                    mem_copy(
                                        tile_slice(state_view, (1, TILE), (cache_row, projection_head)),
                                        tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32,
                                    tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index >= 0:
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for cache_token in range(self.seq_len):
                                    mem_copy(
                                        tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)),
                                        tile_slice(conv_stage.raw_bf16, (1, TILE),
                                            (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16,
                        subblock_idx)
                else:
                    projection_stage.publish_source(
                        tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)),
                        conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(
                    tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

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
            state_update_unroll=KDA_STATE_UPDATE_UNROLL)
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
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: ReplayPool, replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool, conv_state_gm, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = replay_decay_gm.indices.shape[0]
        total = batch_size * HEADS
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False,
                tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False,
                resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True,
                tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len,
                HEADS, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_checkpoint_state(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, first_item,
                batch_size, self.seq_len, HEADS, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm,
                    replay_k_gm, replay_decay_gm, item, item + 1, batch_size, self.seq_len, HEADS, TILE, scale_value,
                    lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True,
                    first_state_prefetched=True, next_item_stride=2 * self.block_num,
                        nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=HEADS, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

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
        grid.execute(out[0:128, None], q[0:128, None], k[0:128, None], v[0:128, None], decay[0:128, None],
            gate[0:128, None], beta[0:128, None], fa[0:128, None], norm, x[0:128, None], wqkv, wa, wb, wbeta, wz,
            gamma, wo, alog, bias, initial, replay_batches(replay_u, 0, 16),
            replay_batches(replay_k, 0, 16), replay_batches(replay_decay, 0, 16), conv, state_indices[0:16,],
            conv_accepted[0:16,], wc, scale, lower, eps)
    else:
        grid._execute_task_pool_s8(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma,
            wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc,
            scale, lower, eps)


class S4TP16Output:
    """AIC 数量至少为 28 且容量允许时，跨 S4 行组将各 OProj 权重分片保留在 L1。"""

    @jit
    def execute(self, out, gated, weight, rows, policy):
        if get_block_num() >= 28:
            # 将驻留 A 的容量限制为 M64，为完整的 N256xK768 权重分片
            # 留出空间，保持在原有 TP16 的 L1 容量预算内。
            self.project(out, gated, weight, rows if rows <= 64 else 64, policy, True)
        else:
            self.project(out, gated, weight, rows, policy, False)

    @jit
    def project(self, out, gated, weight, rows, policy, resident):
        stage = S4OutputProjectionStage(rows, HEADS, resident)
        stage.weight_l2_cache_ctl = policy
        stage.prefetch_weight(weight)
        for chunk in range(out.shape[0] // rows):
            stage.project(out, gated, weight, HEADS, chunk)


class TPSchedule(_GridSchedule):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = S8_SEQUENCE_LENGTH


class _ProjectionScheduleOperations(TPSchedule):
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

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                        tile_slice(
                            state_view[history_offset: history_offset + CONV_KERNEL - 1,
                                None,],
                            (CONV_KERNEL - 1, TILE),
                            (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index >= 0:
                        state_view = _conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                            tile_slice(
                                state_view[history_offset: history_offset + CONV_KERNEL - 1,
                                    None,],
                                (CONV_KERNEL - 1, TILE),
                                (0, logical_n)))


    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations, conv_stage: ConvSiluStage,
        selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock,
        subblock_idx):
        history0 = selected_history[
            0 * (batches_per_subblock * (CONV_KERNEL - 1)): (0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        history1 = selected_history[
            1 * (batches_per_subblock * (CONV_KERNEL - 1)): (1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        history2 = selected_history[
            2 * (batches_per_subblock * (CONV_KERNEL - 1)): (2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations, conv_stage: ConvSiluStage,
        selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor, m_group, n_macro,
        batch_base, batches_per_subblock, subblock_idx, panel):
        """处理一个驻留的 N128 累加器，同时让 Cube 保留另外两个。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index < 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = _conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(state_view[0:2, None], (2, TILE), (0, logical_n)),
                            tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(
                            tile_slice(
                                state_view[2: 2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)),
                            tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()


class S4ProjectionSchedule(_ProjectionScheduleOperations):
    """仅处理有效行的 S4 QKV/Conv 融合，复用当前 PA 数据面板消费逻辑。"""

    def __init__(self, heads):
        super().__init__(heads, 128, 384)
        self.seq_len = S4_SEQUENCE_LENGTH

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc,
        rows, width, policy, qkv_only=False):
        self.main_rows = rows
        self.num_heads = self.heads
        groups = x.shape[0] // rows
        subblock = get_subblock_id()
        if width == 128:
            count = groups * (3 * self.heads if const_expr(qkv_only) else 4 * self.heads)
            for task in range(get_block_idx(), count, get_block_num()):
                head = task // groups
                group = task % groups
                self.panel(q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc,
                    group, head, rows, policy)
        elif width == 256:
            count = groups * (3 * self.heads // 2 if const_expr(qkv_only) else 2 * self.heads)
            for task in range(get_block_idx(), count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(rows)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvSiluStage(4, rows // 2, 128)
                batches = rows // 8
                history = Buffer(MemLoc.UB, dtypes.bfloat16,
                    make_layout((32 * 3 * TILE,))).view(batches * 3, TILE)
                if macro < 3 * self.heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.heads // 2)
                first = group * (rows // 4) + subblock * batches
                self._prefetch_n256_panel(convolution, history, conv, indices, accepted, wc,
                    macro, first, batches, 0)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, history,
                    tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate,
                    conv, indices, group, 0, first, batches, subblock, macro * 2)
                # 将共用历史槽位复用于下一个 PA head 前，
                # 数据面板消费者先完成其 Vector 搬运。
                self._prefetch_n256_panel(convolution, history, conv, indices, accepted, wc,
                    macro, first, batches, 1)
                vec_sync_all()
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, history,
                    tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate,
                    conv, indices, group, 0, first, batches, subblock, macro * 2 + 1)
        else:
            count = groups * (self.heads if const_expr(qkv_only) else 4 * self.heads // 3)
            for task in range(get_block_idx(), count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(rows, 0, 0)
                projection.weight_l2_cache_ctl = policy
                convolution = ConvSiluStage(4, rows // 2, 64)
                batches = rows // 8
                history = Buffer(MemLoc.UB, dtypes.bfloat16,
                    make_layout((16 * 3 * TILE,))).view(batches * 3, TILE)
                if macro < self.heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.heads, 56)
                self.consume_triplet(projection, convolution, history, q, k, v, gate,
                    conv, indices, accepted, wc, group, macro,
                    group * (rows // 4) + subblock * batches, batches, subblock)

    @jit
    def consume_triplet(self, projection, convolution, history, q, k, v, gate,
        conv, indices, accepted, wc, group, macro, first, batches, subblock):
        # 复用一个元数据槽位，避免 S4 的 M 维容纳两倍 batch 时，
        # 将 S8 三个数据面板对应的历史缓存分配扩大一倍。
        self._prefetch_n384_panel(convolution, history, conv, indices, accepted,
            wc, macro, first, batches, 0)
        vec_sync_all()
        projection.acquire_result0()
        self._consume_n384_panel(projection, convolution, history,
            tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate,
            conv, indices, group, macro, first, batches, subblock, 0)
        self._prefetch_n384_panel(convolution, history, conv, indices, accepted,
            wc, macro, first, batches, 1)
        vec_sync_all()
        projection.acquire_result1()
        self._consume_n384_panel(projection, convolution, history,
            tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate,
            conv, indices, group, macro, first, batches, subblock, 1)
        self._prefetch_n384_panel(convolution, history, conv, indices, accepted,
            wc, macro, first, batches, 2)
        vec_sync_all()
        projection.acquire_result2()
        self._consume_n384_panel(projection, convolution, history,
            tile_slice(convolution.weight, (4, 128), (2, 0)), q, k, v, gate,
            conv, indices, group, macro, first, batches, subblock, 2)

    @jit
    def panel(self, q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc,
        group, head, rows, policy):
        onchip_rewind(reset_sync_id=True)
        projection = S4ProjectionStage(rows)
        projection.weight_l2_cache_ctl = policy
        convolution = ConvSiluStage(4, rows // 2, 64)
        hidden = tile_slice(x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0))
        tile = make_tiler((rows, self.heads * TILE), alignment=(16, 16))
        self.run_qkvg_task(projection, convolution, hidden,
            tile_slice(q, tile, (group, 0)), tile_slice(k, tile, (group, 0)),
            tile_slice(v, tile, (group, 0)), tile_slice(gate, tile, (group, 0)),
            wqkv, wz, conv, indices, accepted, wc,
            0 if head < 3 * self.heads else 1,
            head if head < 3 * self.heads else head - 3 * self.heads,
            group * (rows // 4), rows // 4, get_subblock_id(), 56)


    @jit
    def run_qkvg_task(self, projection_stage: ProjectionStage, conv_stage: ConvSiluStage, hidden_gm: Tensor,
        q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count,
        subblock_idx, k_tiles):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((16 * (CONV_KERNEL - 1) * TILE,))).view(batches_per_subblock * (CONV_KERNEL - 1), TILE)
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history, (1, TILE),
                                            (local_batch * (CONV_KERNEL - 1) + history_row, 0)),
                                    tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_row, candidate_head)),
                                    tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32,
                                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)),
                                    tile_slice(
                                        conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                    conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm, (projection_stage.row_capacity, TILE), (0,
                            projection_head - 2 * self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(
                tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                subblock_idx)
        vec_sync_all()


class S4AuxiliarySchedule:
    """计算 Beta 并融合 Fa/Fb，避免 beta 重排和 Fa 经 GM 中转。"""

    def __init__(self, heads):
        self.heads = heads
        self.beta_width = 16

    @jit
    def beta_panel(self, beta, x, weight, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4BetaProjectionStage(rows, self.beta_width)
        stage.weight_l2_cache_ctl = policy
        hidden = tile_slice(x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0))
        target = tile_slice(beta, make_tiler((rows, self.beta_width), alignment=(16, 16)), (group, 0))
        stage.project_to_gm(hidden, weight, target, 0, 56)
        vec_sync_all()

    @jit
    def decay_panel(self, decay, x, wa, wb, group, rows, policy):
        onchip_rewind(reset_sync_id=True)
        stage = S4ProjectionStage(rows)
        stage.weight_l2_cache_ctl = policy
        low_rank = S4LowRankStage(stage, self.heads)
        low_rank.project(tile_slice(decay, make_tiler((rows, self.heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(x, make_tiler((rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), wa, wb, 56, get_subblock_id())
        vec_sync_all()

    @jit
    def execute(self, decay, beta, x, wa, wb, wbeta, rows, policy):
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.beta_panel(beta, x, wbeta, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        for group in range(get_block_idx(), x.shape[0] // rows, get_block_num()):
            self.decay_panel(decay, x, wa, wb, group, rows, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)


class S4BackendSchedule:
    """在一次内核启动中融合 FP32 U 递推与仅处理有效行的输出投影。"""

    def __init__(self, heads):
        self.heads = heads
        self.tp16_output = S4TP16Output()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps, rows, policy):
        recurrent = RecurrentStage(128, self.heads, Schedule())
        output_gate = OutputGateStage()
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        stride = 2 * get_block_num()
        for item in range(first, replay_u.indices.shape[0] * self.heads, stride):
            run_recurrent_wave(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_u.indices.shape[0], 4, self.heads, 128, scale, lower, eps, defer_final_snapshot=True)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.project_output(out, q, wo, rows, policy)
        global_sync_all()

    @jit
    def project_output(self, out, gated, weight, rows, policy):
        self.tp16_output.execute(out, gated, weight, rows, policy)


class S4MultiCoreSchedule:
    """通用 S4 融合，支持 TP4/8/16 和 8/16/24/28/32 AIC。"""

    def __init__(self, heads):
        self.main = S4ProjectionSchedule(heads)
        self.auxiliary = S4AuxiliarySchedule(heads)
        self.backend = S4BackendSchedule(heads)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, rows, width, policy, output_rows):
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc, rows, width, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, x, wa, wb, wbeta, output_rows, policy)
        self.backend.execute(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias,
            initial, replay_u, replay_k, replay_decay, scale, lower, eps, output_rows, policy)


class _RawRecurrentContext(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    decay: Tensor
    beta: Tensor
    initial: Tensor
    replay_u: ReplayPool
    replay_k: ReplayPool
    replay_decay: ReplayPool
    scale: float
    lower: float


@jit
def _run_raw_recurrent_item(recurrent, context, batch, head, raw, item, *,
    checkpoint_prefetched: bool = False, next_batch=0, next_head=0, next_valid=False):
    (q, k, v, decay, beta, initial, replay_u, replay_k,
        replay_decay, scale, lower) = context
    base = batch * 8
    if const_expr(checkpoint_prefetched):
        recurrent.state = recurrent.state_ring.next_read()
    else:
        recurrent.load_state(tile_slice(_checkpoint_head(initial, batch, head), (128, 128), (0, 0)))
    recurrent.prefetch_inputs(tile_slice(k, (1, 128), (base, head)),
        tile_slice(q, (1, 128), (base, head)),
        tile_slice(decay, (1, 128), (base, head)),
        tile_slice(v, (1, 128), (base, head)),
        tile_slice(beta, (1, 1), (base, head)))
    for token in range(8):
        recurrent.normalize_qk(scale)
        recurrent.publish_replay_k(tile_slice(replay_head(replay_k, batch, head), (1, 128), (token, 0)))
        recurrent.activate_g_beta(lower, head)
        recurrent.publish_replay_decay(tile_slice(replay_head(replay_decay, batch, head), (1, 128), (token, 0)))
        if token + 1 < 8:
            recurrent.prefetch_inputs(tile_slice(k, (1, 128), (base + token + 1, head)),
                tile_slice(q, (1, 128), (base + token + 1, head)),
                tile_slice(decay, (1, 128), (base + token + 1, head)),
                tile_slice(v, (1, 128), (base + token + 1, head)),
                tile_slice(beta, (1, 1), (base + token + 1, head)))
        if const_expr(checkpoint_prefetched):
            # token 7 的输入在 MTE2 队列中位于此次搬运之前。
            # 最后两个 token 使用当前槽位时，可以预取并填充另一个检查点槽位。
            if token == S8_CHECKPOINT_PREFETCH_TOKEN and next_valid:
                next_state = recurrent.state_ring.next_write()
                mem_copy(next_state,
                    tile_slice(_checkpoint_head(initial, next_batch, next_head), (128, 128), (0, 0)),
                    options=copy_options(l2_cache_ctl=recurrent.load_policy))
        recurrent.compute_delta()
        recurrent.publish_replay_u(tile_slice(replay_head(replay_u, batch, head), (1, 128), (token, 0)))
        recurrent.update_state()
        mem_copy(tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)), recurrent.out)


class _RawGateContext(NamedTuple):
    q: Tensor
    gate: Tensor
    raw: Tensor
    eps: float


@jit
def _store_raw_gated_item(output_gate, context, batch, head, item):
    q, gate, raw, eps = context
    output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 8, head)))
    for token in range(8):
        if token + 1 < 8:
            output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 8 + token + 1, head)))
        output_gate.apply_and_store(tile_slice(q, (1, 128), (batch * 8 + token, head)), eps,
            tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)))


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


class _ResidentDelayedZSchedule(_GridSchedule):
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
        onchip_rewind(reset_sync_id=True)
        self._frontend_adaptive_auxiliary(decay, beta, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        resources = _ResidentDelayedZResources()
        recurrent = RecurrentKDAStage(128, HEADS, state_key_unroll=4, state_update_unroll=2)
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
                resources.project_z(gate, x, wz, chunk * 4 + ztask // HEADS, ztask % HEADS)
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
                resources.output.project(out, q, wo, HEADS, chunk * 8 + piece)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)


def _pack_conv_weights(conv1d_weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    if tuple(conv1d_weight.shape) == (3, num_heads, CONV_KERNEL, TILE):
        return conv1d_weight
    if tuple(conv1d_weight.shape) == (3, CONV_KERNEL, TILE):
        return conv1d_weight[:, None, :, :].expand(3, num_heads, CONV_KERNEL, TILE).contiguous()
    if tuple(conv1d_weight.shape) == (CONV_KERNEL, 3 * num_heads * TILE):
        return conv1d_weight.view(CONV_KERNEL, 3, num_heads, TILE).permute(1, 2, 0, 3).contiguous()
    raise ValueError("conv1d_weight must be [3,N,4,D], [3,4,D], or [4,3*N*D]")


def _mega_workspace_views(workspace, row_count, widths):
    regions = torch.split(workspace, [row_count * width for width in widths])
    views = []
    for region, width in zip(regions, widths):
        views.append(region.view(row_count, width))
    return tuple(views)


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
    jobs = groups * (4 * heads * 128 // tile_n)
    rounds = (jobs + cores - 1) // cores
    a_bytes = jobs * tile_m * 7168 * 2
    w_bytes = groups * 4 * heads * 128 * 7168 * 2
    cost = rounds * (tile_m + 128)
    if tile_n == 384 and rows % tile_m:
        cost = 1 << 60
    return _MainGeometry(cost, jobs, rounds, a_bytes, w_bytes, groups * tile_m)


def plan(model_batch, tp, cores):
    if tp != TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError("requires TP16, model batch 1..32, AIC 8/16/24/28/32")
    rows = model_batch * tp * S8_SEQUENCE_LENGTH
    heads = MODEL_HEAD_COUNT // tp
    compact = cores >= 24 and COMPACT_CORES_PER_MODEL_BATCH * model_batch <= cores
    width = 384 if not compact and model_batch * 32 >= cores * 3 else 128
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_m=128, main_n=width,
        main_geometry=main_geometry(rows, heads, cores, 128, width), auxiliary_rows=128,
        kda_waves=(MODEL_HEAD_COUNT * model_batch + 2 * cores - 1) // (2 * cores), output="tp16_grid_r64", weight_policy=4 if cores == 32 and model_batch == 1 else 1)


class _DefaultTPStages:

    def __init__(self, heads):
        self.heads = heads
        self.grid8 = _GridSchedule(8, HIDDEN_SIZE, HEADS)
        self.grid16 = _GridSchedule(16, HIDDEN_SIZE, HEADS)
        self.grid24 = _GridSchedule(24, HIDDEN_SIZE, HEADS)
        self.grid28 = _GridSchedule(28, HIDDEN_SIZE, HEADS)
        self.grid32 = _GridSchedule(32, HIDDEN_SIZE, HEADS)
        self.compact32 = _GridSchedule(32, HIDDEN_SIZE, HEADS)
        for grid in (self.grid8, self.grid16, self.grid24, self.grid28, self.grid32):
            grid.projection_weight_l2_cache_ctl = 1

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        arguments = (out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:HEADS,], bias[0:HEADS, None], initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps)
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


class TPStages(_DefaultTPStages):

    def __init__(self, heads):
        super().__init__(heads)
        self.delayed = _ResidentDelayedZSchedule(32, HIDDEN_SIZE, HEADS)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, prefer_stream):
        q = q.view((q.shape[0], self.heads * TILE))
        k = k.view((k.shape[0], self.heads * TILE))
        v = v.view((v.shape[0], self.heads * TILE))
        decay = decay.view((decay.shape[0], self.heads * TILE))
        gate = gate.view((gate.shape[0], self.heads * TILE))
        beta = beta.view((beta.shape[0], (self.heads + 15) // 16 * 16))
        alog = alog.view((self.heads,))
        bias = bias.view((self.heads, TILE))
        conv = _ConvPool(conv.data, conv.stride0, conv.length, 3 * self.heads * TILE)
        wc = wc.view((3, self.heads, CONV_KERNEL, TILE))
        if get_block_num() == 32 and x.shape[0] % self.delayed.window_rows == 0 and (x.shape[0] >= self.delayed.minimum_rows):
            self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            global_sync_all()
        else:
            _DefaultTPStages.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, state_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)


def _prefer_streamed_main(rows, heads, cores, normal_m, normal_n):
    """比较完整主投影波次的开销；此结果用于运行时选择，不作为编译缓存键。"""
    return 0


class SequenceProjectionStage:
    """共用 Cube 投影，支持 BF16 输出和 FP32 原始 QKV。"""

    def __init__(self):
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=2, data_format='nd')
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128 * 128,)), depth=2, data_format='nd')
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * 128,)), depth=1, data_format='nd')

    @jit
    def project(self, out, x, weight):
        columns = weight.shape[0] // 128
        for task in range(get_block_idx(), x.shape[0] // 128 * columns, get_block_num()):
            row = task // columns
            column = task % columns
            c = self.l0c.next_write().reinterpret(layout=make_layout((128, 128)), data_format='nz')
            for ki in range(x.shape[1] // 128):
                a1 = self.a_l1.next_write().reinterpret(layout=make_layout((128, 128)), data_format='nz')
                b1 = self.b_l1.next_write()
                mem_copy(a1, tile_slice(x, (128, 128), (row, ki)))
                mem_copy(b1, tile_slice(weight, (128, 128), (column, ki)))
                a0 = self.l0a.next_write().reinterpret(layout=make_layout((128, 128)), data_format='nz')
                b0 = self.l0b.next_write()
                mem_copy(a0, a1)
                mem_copy(b0, b1)
                matmul(c, a0, b0, init=ki == 0)
            mem_copy(tile_slice(out, (128, 128), (row, column)), c)


class SequenceConvStage:
    """使用调用方提供的 PA 状态步长执行变长 Conv/SiLU。"""

    def __init__(self):
        self.history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3, 128)))
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((4, 128)))
        self.raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)))
        self.rounded = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 128)))
        self.out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 128)))

    @jit
    def convolve(self, out, raw, conv, indices, accepted, cu, weight_gm, conv_stride0):
        width = raw.shape[1]
        channels = width // 128
        for item in range(get_block_idx(), indices.shape[0] * channels, get_block_num()):
            batch = item // channels
            channel = item % channels
            slot = dtypes.int64(indices[batch])
            count = dtypes.int64(accepted[batch])
            start = dtypes.int64(cu[batch])
            end = dtypes.int64(cu[batch + 1])
            history_offset = count - 1 if count > 0 else 0
            base = slot * conv_stride0 + channel * 128
            history_begin = slot * conv_stride0 + history_offset * width
            history_gm = conv[history_begin:history_begin + 3 * width,].view(3, width)[None, channel * 128:(channel + 1) * 128]
            mem_copy(self.history, history_gm)
            mem_copy(self.weight, tile_slice(weight_gm, (4, 128), (0, channel)))
            mem_copy(conv[slot * conv_stride0:slot * conv_stride0 + 2 * width,].view(2, width)[None, channel * 128:(channel + 1) * 128], self.history[1:3, None])
            for token in range(start, end):
                mem_copy(self.raw, tile_slice(raw, (1, 128), (token, channel)))
                with vf(mode='simd'):
                    mask, _ = update_mask(64, elem_bits=32)
                    for segment in range(2):
                        off = segment * 64
                        h0 = vcast(vload_unpack(self.history, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        h1 = vcast(vload_unpack(self.history, 128 + off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        h2 = vcast(vload_unpack(self.history, 256 + off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        x = vload(self.raw, off)
                        w0 = vcast(vload_unpack(self.weight, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        w1 = vcast(vload_unpack(self.weight, 128 + off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        w2 = vcast(vload_unpack(self.weight, 256 + off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        w3 = vcast(vload_unpack(self.weight, 384 + off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                        acc = vadd(vmadd(h0, w0, vmul(h1, w1, mask=mask), mask=mask), vmadd(h2, w2, vmul(x, w3, mask=mask), mask=mask), mask=mask)
                        silu = vdiv(acc, vadds(vexp(vneg(acc, mask=mask), mask=mask), 1.0, mask=mask), mask=mask)
                        xb = vcast(x, dtypes.bfloat16, mask=mask)
                        vstore_pack(self.out, off, vcast(silu, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.rounded, off, xb, mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, off, vcast(h1, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, 128 + off, vcast(h2, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, 256 + off, xb, mask, pack_mode=PackMode.B32_TO_B16)
                    vmem_bar('vst_vld')
                mem_copy(tile_slice(out, (1, 128), (token, channel)), self.out)
                target_begin = base + (token - start + 2) * width
                mem_copy(conv[target_begin:target_begin + 128,].view(1, 128), self.rounded)


class SequenceRecurrentStage:
    """从只读检查点回放任意正长度的序列。"""

    def __init__(self, heads):
        self.heads = int(heads)
        self.recurrent = RecurrentKDAStage(128, self.heads)
        self.output_gate = OutputGateStage()

    @jit
    def replay(self, out, convout, decay, beta, z, gamma, alog, bias, checkpoint, indices, cu,
        replay_u, replay_k, replay_decay, checkpoint_stride0, scale, lower, eps):
        self.recurrent.load_gate_params(alog, bias)
        self.output_gate.load_gamma(gamma)
        for item in range(get_block_idx(), indices.shape[0] * self.heads, get_block_num()):
            batch = item // self.heads
            head = item % self.heads
            slot = dtypes.int64(indices[batch])
            start = dtypes.int64(cu[batch])
            end = dtypes.int64(cu[batch + 1])
            state_begin = slot * checkpoint_stride0 + head * 128 * 128
            self.recurrent.load_state(checkpoint[state_begin:state_begin + 128 * 128,].view(128, 128))
            for token in range(start, end):
                self.recurrent.prefetch_inputs(tile_slice(convout, (1, 128), (token, self.heads + head)), tile_slice(convout, (1, 128), (token, head)), tile_slice(decay, (1, 128), (token, head)), tile_slice(convout, (1, 128), (token, 2 * self.heads + head)), tile_slice(beta, (1, 1), (token, head)))
                self.output_gate.issue_gate(tile_slice(z, (1, 128), (token, head)))
                self.recurrent.normalize_qk(scale)
                self.recurrent.publish_replay_k(tile_slice(replay_head(replay_k, batch, head), (1, 128), (token - start, 0)))
                self.recurrent.activate_g_beta(lower, head)
                self.recurrent.publish_replay_decay(tile_slice(replay_head(replay_decay, batch, head), (1, 128), (token - start, 0)))
                self.recurrent.compute_delta()
                self.recurrent.publish_replay_u(tile_slice(replay_head(replay_u, batch, head), (1, 128), (token - start, 0)))
                self.recurrent.update_state()
                self.output_gate.apply_and_store(tile_slice(out, (1, 128), (token, head)), eps, self.recurrent.out)


def plan_s4(model_batch, tp, cores):
    """采用保守的源码调度策略，不依赖实测性能查找表。"""
    if tp != TP_DEGREE or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError('S4 requires TP16, model batch 1..32, AIC 8/16/24/28/32')
    total_rows = model_batch * tp * S4_SEQUENCE_LENGTH
    main_rows = math.gcd(total_rows, 128)
    width = 128 if total_rows <= 128 else 384
    template = 0

    return dict(main_rows=main_rows, width=width,
        policy=4 if total_rows <= 128 else 0, template=template)


class TPOptimizedKernel:
    """实现单个 TP，为 S8 和 S4 分别缓存编译后的可调用对象。"""

    def __init__(self, sequence):
        self.sequence = sequence
        if sequence == S8_SEQUENCE_LENGTH:
            self.stage = TPStages(HEADS)
        else:
            self.stage = S4MultiCoreSchedule(HEADS)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_tp16',
        op_type='MegaRecurrentKDA', outputs=('out','replay_u','replay_k','replay_decay'), inouts=('conv',)))
    def device(self, out, q, k, v, decay, gate, beta, fa, norm, x,
        wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, checkpoint, conv,
        indices, accepted, wc, replay_u, replay_k, replay_decay,
        checkpoint_stride0, conv_stride0, conv_length, u_stride0, k_stride0, decay_stride0,
        record_s, scale, lower, eps, main_rows, width, policy, selector):
        initial = _CheckpointPool(checkpoint, indices, checkpoint_stride0)
        conv = _ConvPool(conv, conv_stride0, conv_length, 3 * HEADS * TILE)
        u = ReplayPool(replay_u, indices, u_stride0, HEADS, record_s)
        rk = ReplayPool(replay_k, indices, k_stride0, HEADS, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride0, HEADS, record_s)
        if const_expr(self.sequence == S8_SEQUENCE_LENGTH):
            self.stage.execute(out,q,k,v,decay,gate,beta,fa,norm,x,wqkv,wa,wb,wbeta,wz,
                gamma,wo,alog,bias,initial,u,rk,rd,conv,indices,accepted,wc,
                scale,lower,eps,main_rows,width,policy,selector)
        else:
            output_rows = main_rows if main_rows <= 128 else 128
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


def optimized_specification(sequence):
    b = cannbotdsl.Dim('batch',min=TP_DEGREE,max=32*TP_DEGREE,multiple_of=TP_DEGREE)
    rows = sequence*b
    p = HEADS*D
    beta_width = (HEADS+15)//16*16
    cp = cannbotdsl.Dim('checkpoint_span',min=1)
    cv = cannbotdsl.Dim('conv_span',min=1)
    us = cannbotdsl.Dim('replay_u_span',min=1)
    ks = cannbotdsl.Dim('replay_k_span',min=1)
    ds = cannbotdsl.Dim('replay_decay_span',min=1)
    bf,fp = dtypes.bfloat16,dtypes.float32
    nd = lambda shape,dt=bf:TensorSpec(shape,dt)
    nz = lambda shape:TensorSpec(shape,bf,storage_format='nz')
    return (nd((rows,HIDDEN_SIZE)),*(nd((rows,p)) for _ in range(5)),
        nd((rows,beta_width)),nd((rows,128)),nd((128,128),fp),nd((rows,HIDDEN_SIZE)),
        nz((3*p,HIDDEN_SIZE)),nz((128,HIDDEN_SIZE)),nz((p,128)),nz((HEADS,HIDDEN_SIZE)),
        nz((p,HIDDEN_SIZE)),nd((128,),fp),nz((HIDDEN_SIZE,p)),nd((HEADS,),fp),nd((HEADS,128),fp),
        nd((cp,),fp),nd((cv,)),nd((b,),dtypes.int32),nd((b,),dtypes.int32),nd((3,HEADS,4,128)),
        nd((us,),fp),nd((ks,),dtypes.float16),nd((ds,),fp),
        # checkpoint 和 Conv 步长、Conv 长度、U/K/decay 步长及记录长度 S。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64,
        # 缩放系数、门控下界和 RMSNorm epsilon。
        dtypes.float32, dtypes.float32, dtypes.float32,
        # 主投影行数、列宽、缓存策略、路径选择器和启动核数。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64)


class VariableLengthKDAKernel:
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
        u = ReplayPool(replay_u,indices,u_stride0,HEADS,record_s)
        rk = ReplayPool(replay_k,indices,k_stride0,HEADS,record_s)
        rd = ReplayPool(replay_decay,indices,decay_stride0,HEADS,record_s)
        stage = SequenceRecurrentStage(HEADS)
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


def variable_specification():
    t = cannbotdsl.Dim('rows',min=128,multiple_of=128)
    b = cannbotdsl.Dim('batch',min=1)
    cp = cannbotdsl.Dim('checkpoint_span',min=1)
    cv = cannbotdsl.Dim('conv_span',min=1)
    us = cannbotdsl.Dim('replay_u_span',min=1)
    ks = cannbotdsl.Dim('replay_k_span',min=1)
    ds = cannbotdsl.Dim('replay_decay_span',min=1)
    p = HEADS*D
    bf,fp=dtypes.bfloat16,dtypes.float32
    nd=lambda shape,dt=bf:TensorSpec(shape,dt)
    nz=lambda shape:TensorSpec(shape,bf,storage_format='nz')
    return (nd((t,7168)),nd((t,7168)),nz((3*p,7168)),nz((128,7168)),nz((p,128)),
        nz((128,7168)),nz((p,7168)),nd((128,),fp),nz((7168,p)),nd((4,3*p)),
        nd((cv,)),nd((cp,),fp),nd((b,),dtypes.int32),nd((b,),dtypes.int32),nd((b+1,),dtypes.int32),
        nd((HEADS,),fp),nd((HEADS,128),fp),nd((us,),fp),nd((ks,),dtypes.float16),nd((ds,),fp),
        nd((t,3*p),fp),nd((t,128)),nd((t,p)),nd((t,128)),nd((t,p)),nd((t,3*p)),nd((t,p)),
        # Conv、checkpoint、U、K、decay 步长及记录长度 S。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64,
        # 缩放系数、门控下界、RMSNorm epsilon 和启动核数。
        dtypes.float32, dtypes.float32, dtypes.float32, dtypes.int64)


_compiled = {}
_workspaces = {}


def compiled_handle(sequence,device):
    key=(sequence,device)
    if key not in _compiled:
        if sequence:
            _compiled[key]=cannbotdsl.compile(TPOptimizedKernel(sequence).run,*optimized_specification(sequence))
        else:
            _compiled[key]=cannbotdsl.compile(VariableLengthKDAKernel().run,*variable_specification())
    return _compiled[key]


def execute_optimized(a,batch,sequence,cores):
    x=a['hidden_states'].view(batch*sequence,HIDDEN_SIZE)
    key=(sequence,batch,x.device)
    if key not in _workspaces:
        widths=(HEADS*128,)*5+((HEADS+15)//16*16,128)
        workspace=torch.empty(batch*sequence*sum(widths),dtype=torch.bfloat16,device=x.device)
        _workspaces[key]=_mega_workspace_views(workspace,batch*sequence,widths),torch.empty(
            128,128,dtype=torch.float32,device=x.device)
    views,norm=_workspaces[key]
    if sequence==S8_SEQUENCE_LENGTH:
        selected=plan(batch//TP_DEGREE,TP_DEGREE,cores)
        geometry=(selected['main_m'],selected['main_n'],selected.get('weight_policy',4),
            _prefer_streamed_main(batch*sequence,HEADS,cores,selected['main_m'],selected['main_n']))
    else:
        selected=plan_s4(batch//TP_DEGREE,TP_DEGREE,cores)
        geometry=(selected['main_rows'],selected['width'],selected['policy'],selected['template'])
    out=torch.empty(batch*sequence,HIDDEN_SIZE,dtype=torch.bfloat16,device=x.device)
    compiled_handle(sequence,x.device)(out,*views,norm,x,a['qkv_projection_weight'],
        a['decay_projection_a_weight'],a['decay_projection_b_weight'],a['beta_projection_weight'],
        a['output_gate_projection_weight'],a['output_norm_weight'],a['output_projection_weight'],
        a['A_log'],a['dt_bias'],_physical_span(a['checkpoint_state']),_physical_span(a['conv_state']),
        a['state_indices'],a['conv_num_accepted_tokens'],_pack_conv_weights(a['conv1d_weight'],HEADS),
        _physical_span(a['replay_u']),_physical_span(a['replay_k']),_physical_span(a['replay_decay']),
        a['checkpoint_state'].stride(0),a['conv_state'].stride(0),a['conv_state'].shape[1],
        a['replay_u'].stride(0),a['replay_k'].stride(0),a['replay_decay'].stride(0),a['replay_u'].shape[2],
        a['scale'],a['lower_bound'],a['rms_norm_eps'],*geometry,cores)
    return out.view(a['hidden_states'].shape),(views,norm,out)


def execute_variable(a,prefix,cores):
    import torch_npu
    x=a['hidden_states'];total=prefix[-1];p=HEADS*D;rows=(total+127)//128*128
    padded=torch.zeros((rows,7168),dtype=torch.bfloat16,device=x.device)
    padded[:total].copy_(x.reshape(total,7168))
    beta_weight=torch.zeros((128,7168),dtype=torch.bfloat16,device=x.device)
    beta_weight[:HEADS].copy_(torch_npu.npu_format_cast(a['beta_projection_weight'],2))
    beta_weight=torch_npu.npu_format_cast(beta_weight,29)
    cu=torch.tensor(prefix,dtype=torch.int32,device=x.device)
    wc=a['conv1d_weight']
    if tuple(wc.shape)!=(4,3*p):
        wc=_pack_conv_weights(wc,HEADS).permute(2,0,1,3).reshape(4,3*p).contiguous()
    def work(width,dtype=torch.bfloat16):return torch.empty((rows,width),dtype=dtype,device=x.device)
    out=work(7168);raw=work(3*p,torch.float32);fa=work(128);decay=work(p);beta=work(128)
    z=work(p);convolved=work(3*p);gated=work(p)
    compiled_handle(0,x.device)(out,padded,a['qkv_projection_weight'],a['decay_projection_a_weight'],
        a['decay_projection_b_weight'],beta_weight,a['output_gate_projection_weight'],
        a['output_norm_weight'],a['output_projection_weight'],wc,_physical_span(a['conv_state']),
        _physical_span(a['checkpoint_state']),a['state_indices'],a['conv_num_accepted_tokens'],cu,
        a['A_log'],a['dt_bias'],_physical_span(a['replay_u']),_physical_span(a['replay_k']),
        _physical_span(a['replay_decay']),raw,fa,decay,beta,z,convolved,gated,
        a['conv_state'].stride(0),a['checkpoint_state'].stride(0),a['replay_u'].stride(0),
        a['replay_k'].stride(0),a['replay_decay'].stride(0),a['replay_u'].shape[2],
        a['scale'],a['lower_bound'],a['rms_norm_eps'],cores)
    return out[:total].view(x.shape),(padded,beta_weight,cu,wc,raw,fa,decay,beta,z,convolved,gated,out)


def export_kernels():
    for sequence in (S8_SEQUENCE_LENGTH,S4_SEQUENCE_LENGTH):
        handle=cannbotdsl.compile(TPOptimizedKernel(sequence).run,*optimized_specification(sequence))
        handle.close()
    handle=cannbotdsl.compile(VariableLengthKDAKernel().run,*variable_specification())
    handle.close()
