# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""三个 TP 共用的 PA 视图、主机辅助、递推预取和投影操作。"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import torch

from cannbotdsl import PIPE, MemLoc, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import PackMode, update_mask, vcast, vload, vstore_pack
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.tensor import idx2crd, make_tiler, tile_slice


# PA 视图、向量计算和投影使用的固定分块。
TILE = 128
VL = 64
BETA_TILE = 16
CONV_KERNEL = 4
PROJECTION_KC = 256
PROJECTION_KS = 128


class ReplayPool(NamedTuple):
    """将 PA 存储展平，并保留独立的元素步长和逻辑 batch 映射。"""
    data: Tensor
    indices: Tensor
    stride0: int
    heads: int
    capacity: int


class _CheckpointPool(NamedTuple):
    data: Tensor
    indices: Tensor
    stride0: int


class _ConvPool(NamedTuple):
    data: Tensor
    stride0: int
    length: int
    width: int


@jit
def replay_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * pool.capacity * TILE
    return pool.data[begin:begin + pool.capacity * TILE,].view(pool.capacity, TILE)


@jit
def replay_batches(pool, begin, end):
    return ReplayPool(pool.data, pool.indices[begin:end,], pool.stride0, pool.heads, pool.capacity)


@jit
def _checkpoint_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    begin = slot * pool.stride0 + head * TILE * TILE
    return pool.data[begin:begin + TILE * TILE,].view(TILE, TILE)


@jit
def _conv_slot(pool, slot):
    begin = slot * pool.stride0
    return pool.data[begin:begin + pool.length * pool.width,].view(pool.length, pool.width)


def _physical_span(tensor):
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor[0].numel()
    return tensor.as_strided((span,), (1,))


class _ProjectionOperations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """使用模型布局 [out,in] 的权重计算 hidden @ weight.T。"""
        accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        if const_expr(self.tile_width == BETA_TILE):
            beta_l1 = Buffer(
                MemLoc.L1,
                weight_gm.dtype,
                weight_gm.layout,
                physical_layout=weight_gm.physical_layout,
            )
            mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(
                    accumulator, a_l1_slot, beta_l1, kc_idx * (PROJECTION_KC // PROJECTION_KS), kc_idx == 0)
            else:
                b_l1_slot = self.b_l1.next_write()
                mem_copy(b_l1_slot, tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc_idx)),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                self._accumulate_panel(accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0)

    @jit
    def _accumulate_panel(self, accumulator, a_l1_slot, b_l1_slot, first_k, init):
        for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format="nz")
            l0b_slot = self.l0b.next_write()
            mem_copy(l0a_slot, tile_slice(a_l1_slot, (self.row_capacity, PROJECTION_KS), (0, ks_idx)))
            mem_copy(l0b_slot, tile_slice(b_l1_slot, (self.tile_width, PROJECTION_KS), (0, first_k + ks_idx)))
            matmul(accumulator, l0a_slot, l0b_slot, init=init and ks_idx == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """使用驻留 L1 的 BF16 分块计算一次 K=128 投影。"""
        accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        for ks_idx in range(TILE // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot_source = tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks_idx))
            l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source.shape))]
            mem_copy(l0a_slot, l0a_slot_source)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source = tile_slice(weight_l1, (self.tile_width, PROJECTION_KS), (0, ks_idx))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source.shape))]
            mem_copy(l0b_slot, l0b_slot_source)
            matmul(accumulator, l0a_slot, l0b_slot, init=ks_idx == 0)

    @jit
    def acquire_result(self):
        """将 L0C 发送给两个配对 AIV，并保留 FP32 半块。"""
        mem_copy(self.projection_half, self.l0c.next_read().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz").partition(dim=0))
        self.projection_fp32 = self.projection_half

    @jit
    def cast_result(self):
        """将 L0C 发送给两个配对 AIV，再分别转换各 AIV 负责的半块。"""
        self.acquire_result()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // VL):
                offset = segment * VL
                projected = vload(self.projection_fp32, offset)
                projected_bf16 = vcast(projected, dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, projected_bf16, full, pack_mode=PackMode.B32_TO_B16)
        vec_sync_all()

    @jit
    def project(self, hidden_gm: Tensor, weight_gm: Tensor, n_idx, k_tiles):
        """计算一个输出分块，并转换当前 AIV 负责的半块。"""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.cast_result()

    @jit
    def project_to_gm(self, hidden_gm, weight_gm, workspace_tile, n_idx, k_tiles):
        """通过 Fixpipe 将完整投影舍入为 BF16，无需 AIV 再做类型转换。"""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        mem_copy(workspace_tile[0:self.row_count, 0:self.tile_width], self.l0c.next_read().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz"))

    def publish(self, workspace_tile, subblock_idx):
        out_half = tile_slice(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        out_half = tile_slice(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


# 主机侧配置、投影几何和张量视图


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


def _tile_rows(rows, tile_rows, ragged):
    return min(tile_rows, 1 << (rows - 1).bit_length()) if ragged else math.gcd(rows, tile_rows)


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


# 递推任务索引、输入预取和状态回放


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


# 投影搬运、发布握手和计算操作


def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """复用 AIV 标志前先确认槽位接收完成，然后并行执行投影。"""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))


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


class _DynamicProjectionOperations(_Core32ProjectionOperations):
    """复用投影组件，并在运行时选择权重缓存策略。"""

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)
