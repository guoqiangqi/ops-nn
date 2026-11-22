# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 的 PA 视图、通用矩阵乘及存储搬运。"""

from __future__ import annotations

import dataclasses
import torch
from cannbotdsl import MemLoc, Tensor, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import PackMode, update_mask, vcast, vload, vstore_pack, vneg, vexp, vadds, vdiv, vdups, vstore, vload_broadcast, vadd, vmul, vmuls
from cannbotdsl.ops.reg import (
    RegLayout, UnpackMode, varange, veq, vgather_reg, vload_unpack, vpack,
    vreinterpret, vreinterpret_lanes, vselect, vshl, vshr, vstore_strided, vbitwise_and,
)
from cannbotdsl.ops.arch import get_subblock_id
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.ops.sync import cube_sync_all
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.tensor import make_tiler, tile_slice
from typing import NamedTuple


# 模型形状
MODEL_HEAD_COUNT = 96
HIDDEN_SIZE = 7168
D = 128

# TP 度数和每分片 head 数
TP4_TP_DEGREE = 4
TP8_TP_DEGREE = 8
TP16_TP_DEGREE = 16
TP4_HEADS = MODEL_HEAD_COUNT // TP4_TP_DEGREE
TP8_HEADS = MODEL_HEAD_COUNT // TP8_TP_DEGREE
TP16_HEADS = MODEL_HEAD_COUNT // TP16_TP_DEGREE

# 序列及卷积形状
S4_SEQUENCE_LENGTH = 4
S8_SEQUENCE_LENGTH = 8
CONV_KERNEL = 4

# 共享 tile 与向量宽度
TILE = 128
VL = 64
BETA_TILE = 16
BATCH_TILE = 16

# 矩阵乘 K 分块
PROJECTION_KC = 256
PROJECTION_KS = 128
MX_GROUP = 32
_MX_PANEL_ROWS = 16
_MX_SCALE_PITCH = 32
OPROJ_KC = 256
OPROJ_KS = 64

# TP16 N384 投影面板
QKV_PROJECTION_COUNT = 3
PROJECTION_PANELS_PER_N384_TASK = 3
QKV_PANEL_COUNT = QKV_PROJECTION_COUNT * TP16_HEADS // PROJECTION_PANELS_PER_N384_TASK


class _MXQKVWeight(NamedTuple):
    data: Tensor
    scale: Tensor
    fp8_type: object


class _AIVBF16QKVWeight(NamedTuple):
    data: Tensor


@jit
def _e8m0_to_f32(byte, mask, zero_exponent, minimum_scale_bits, nan_exponent, nan_scale_bits):
    bits = vshl(byte, 23, mask=mask)
    # E8M0 byte 0 is 2**-127 and byte 255 is NaN.
    bits = vselect(minimum_scale_bits, bits,
                   cond_mask=veq(byte, zero_exponent, mask=mask))
    bits = vselect(nan_scale_bits, bits,
                   cond_mask=veq(byte, nan_exponent, mask=mask))
    return vreinterpret_lanes(bits, dtypes.float32)


@jit
def _decode_mx_panel(payload, exponent, nz, fp8_type, panel_rows, scale_offset=None):
    src = payload.reinterpret(layout=make_layout((panel_rows * PROJECTION_KC,)))
    # Exponents are stored in a 32-byte row for GM-to-UB alignment.
    tags = exponent.reinterpret(layout=make_layout((panel_rows * _MX_SCALE_PITCH,)))
    with vf(mode="simd"):
        mask8, _ = update_mask(256, elem_bits=8)
        mask32, _ = update_mask(64, elem_bits=32)
        mask16, _ = update_mask(64, elem_bits=16)
        lanes = varange(0, dtypes.uint32)
        groups = vshr(lanes, 5, mask=mask32)
        if const_expr(scale_offset is not None):
            groups = vadd(groups, vdups(scale_offset, dtypes.uint32, mask=mask32), mask=mask32)
        indices = (
            groups,
            vadd(groups, vdups(2, dtypes.uint32, mask=mask32), mask=mask32),
            vadd(groups, vdups(4, dtypes.uint32, mask=mask32), mask=mask32),
            vadd(groups, vdups(6, dtypes.uint32, mask=mask32), mask=mask32),
        )
        zero_exponent = vdups(0, dtypes.uint32, mask=mask32)
        minimum_scale_bits = vdups(0x00400000, dtypes.uint32, mask=mask32)
        nan_exponent = vdups(255, dtypes.uint32, mask=mask32)
        nan_scale_bits = vdups(0x7fc00000, dtypes.uint32, mask=mask32)
        for row in range(panel_rows):
            raw_scale = vload_unpack(tags, row * _MX_SCALE_PITCH, unpack_mode=UnpackMode.B8_TO_B32)
            scale_f32 = _e8m0_to_f32(vreinterpret_lanes(raw_scale, dtypes.uint32), mask32,
                zero_exponent, minimum_scale_bits, nan_exponent, nan_scale_bits)
            for k_pair in range_constexpr(PROJECTION_KC // (2 * MX_GROUP)):
                raw = vload_unpack(src, row * PROJECTION_KC + 2 * MX_GROUP * k_pair,
                                   unpack_mode=UnpackMode.B8_TO_B32)
                values = vcast(vreinterpret_lanes(raw, fp8_type), dtypes.float32,
                               mask=mask8, reg_layout=RegLayout.ZERO)
                factors = vgather_reg(scale_f32, indices[k_pair])
                rounded = vcast(vmul(values, factors, mask=mask32), dtypes.bfloat16, mask=mask32)
                packed = vreinterpret(vpack(vreinterpret_lanes(rounded, dtypes.uint32), dtypes.uint16),
                                      dtypes.bfloat16)
                vstore_strided(nz, k_pair * 64 * panel_rows + row * 16,
                               packed, mask16, block_stride=panel_rows)


@jit
def _decode_mxfp8_panel_fp32_packed(payload, exponent, nz, fp8_type, panel_rows, scale_offset=None):
    """Scale native FP8 conversions in FP32 and publish packed BF16 vectors."""
    src = payload.reinterpret(layout=make_layout((panel_rows * PROJECTION_KC,)))
    tags = exponent.reinterpret(layout=make_layout((panel_rows * _MX_SCALE_PITCH,)))
    with vf(mode="simd"):
        mask8, _ = update_mask(256, elem_bits=8)
        mask32, _ = update_mask(64, elem_bits=32)
        mask16, _ = update_mask(128, elem_bits=16)
        lanes = varange(0, dtypes.uint16)
        even_lanes = veq(vbitwise_and(lanes, vdups(1, dtypes.uint16, mask=mask16), mask=mask16),
            vdups(0, dtypes.uint16, mask=mask16), mask=mask16)
        # Each K32 scale serves 16 even lanes and 16 odd lanes.
        groups = vshr(varange(0, dtypes.uint32), 4, mask=mask32)
        if const_expr(scale_offset is not None):
            groups = vadd(groups, vdups(scale_offset, dtypes.uint32, mask=mask32), mask=mask32)
        indices = (groups, vadd(groups, vdups(4, dtypes.uint32, mask=mask32), mask=mask32))
        zero_exponent = vdups(0, dtypes.uint32, mask=mask32)
        minimum_scale_bits = vdups(0x00400000, dtypes.uint32, mask=mask32)
        nan_exponent = vdups(255, dtypes.uint32, mask=mask32)
        nan_scale_bits = vdups(0x7fc00000, dtypes.uint32, mask=mask32)
        for row in range(panel_rows):
            raw_scale = vload_unpack(tags, row * _MX_SCALE_PITCH, unpack_mode=UnpackMode.B8_TO_B32)
            scales = _e8m0_to_f32(vreinterpret_lanes(raw_scale, dtypes.uint32), mask32,
                zero_exponent, minimum_scale_bits, nan_exponent, nan_scale_bits)
            for k_half in range_constexpr(2):
                raw = vload_unpack(src, row * PROJECTION_KC + 128 * k_half,
                    unpack_mode=UnpackMode.B8_TO_B16)
                encoded = vreinterpret_lanes(raw, fp8_type)
                even_fp32 = vcast(encoded, dtypes.float32, mask=mask8, reg_layout=RegLayout.ZERO)
                odd_fp32 = vcast(encoded, dtypes.float32, mask=mask8, reg_layout=RegLayout.TWO)
                factors = vgather_reg(scales, indices[k_half])
                even_bf16 = vcast(vmul(even_fp32, factors, mask=mask32), dtypes.bfloat16,
                    mask=mask32, reg_layout=RegLayout.ZERO)
                odd_bf16 = vcast(vmul(odd_fp32, factors, mask=mask32), dtypes.bfloat16,
                    mask=mask32, reg_layout=RegLayout.ONE)
                values = vreinterpret_lanes(vselect(vreinterpret_lanes(even_bf16, dtypes.uint16),
                    vreinterpret_lanes(odd_bf16, dtypes.uint16), cond_mask=even_lanes), dtypes.bfloat16)
                vstore_strided(nz, k_half * 128 * panel_rows + row * 16,
                    values, mask16, block_stride=panel_rows)


class _QKVWeightPanelMXFP8Dequant:
    """Produce the current K panel and hand it to Cube through a dedicated L1 ring."""

    def __init__(self, width, panel_rows=None, *, direct_cache_ctl=False, raw_workspace=None,
                 packed_output=False, prefetch_distance=1, decoded_workspace=None, l1_depth=2):
        self.width = width
        self.prefetch_distance = prefetch_distance
        self.direct_cache_ctl = direct_cache_ctl
        self.packed_output = packed_output
        self.panel_rows = panel_rows or (64 if width == TILE else 32)
        self.load_rows = 64 if width == 2 * TILE and direct_cache_ctl else self.panel_rows
        self.payload_bytes = self.load_rows * PROJECTION_KC
        self.input_bytes = self.payload_bytes + self.load_rows * _MX_SCALE_PITCH
        self.l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((width, PROJECTION_KC)), depth=l1_depth)
        # Reserve tail space for unpacked register reads.
        scale_guard = 3 * _MX_SCALE_PITCH if packed_output else _MX_SCALE_PITCH
        self.shared_raw_slots = raw_workspace is not None
        # Cache scale windows when each fixed-N raw panel is consumed by one decode.
        self.scale_window_tiles = (4 if self.shared_raw_slots and direct_cache_ctl
            and self.load_rows == self.panel_rows else 1)
        assert self.scale_window_tiles * (PROJECTION_KC // MX_GROUP) <= _MX_SCALE_PITCH
        if self.shared_raw_slots:
            shared_raw = raw_workspace.reinterpret(
                dtype=dtypes.uint8, layout=make_layout((1, self.input_bytes + scale_guard)), data_format="nd")
            self.raw_slot_count = 1 + prefetch_distance
            assert width // (2 * self.load_rows) == self.raw_slot_count
            self.raw_slots = tuple(
                Buffer(MemLoc.UB, dtypes.uint8, make_layout((1, self.input_bytes + scale_guard)))
                for _ in range(prefetch_distance)
            ) + (shared_raw,)
        else:
            self.raw = RingBuffer(MemLoc.UB, dtypes.uint8, make_layout((1, self.input_bytes + scale_guard)), depth=1 + prefetch_distance)
        self.shared_decoded_workspace = decoded_workspace is not None
        if self.shared_decoded_workspace:
            self.decoded = decoded_workspace
        else:
            self.decoded = RingBuffer(MemLoc.UB, dtypes.bfloat16,
                make_layout((self.panel_rows, PROJECTION_KC)),
                depth=2 if self.panel_rows >= 32 else 1, data_format="nz")

    @jit
    def decoded_write(self):
        slot = self.decoded.next_write()
        if const_expr(self.shared_decoded_workspace):
            return slot.reinterpret(dtype=dtypes.bfloat16,
                layout=make_layout((self.panel_rows, PROJECTION_KC)), data_format="nz")
        return slot

    @jit
    def decoded_read(self):
        slot = self.decoded.next_read()
        if const_expr(self.shared_decoded_workspace):
            return slot.reinterpret(dtype=dtypes.bfloat16,
                layout=make_layout((self.panel_rows, PROJECTION_KC)), data_format="nz")
        return slot

    @jit
    def _copy_panel(self, dst, src, cache_policy):
        if const_expr(self.direct_cache_ctl):
            mem_copy(dst, src, options=copy_options(l2_cache_ctl=cache_policy))
        else:
            _copy_weight_with_policy(dst, src, cache_policy)

    @jit
    def _load_raw_panel(self, weight, n_panel, k_tile, cache_policy, inputs=None):
        rows = self.load_rows
        if const_expr(inputs is None):
            inputs = self.raw.next_write()
        payload = inputs[None, 0:self.payload_bytes].view(rows, PROJECTION_KC)
        exponents = inputs[None, self.payload_bytes:self.input_bytes].view(rows, _MX_SCALE_PITCH)
        source = tile_slice(weight.data, (rows, PROJECTION_KC), (n_panel, k_tile))
        self._copy_panel(payload, source, cache_policy)
        scale_width = PROJECTION_KC // MX_GROUP
        if const_expr(self.scale_window_tiles > 1):
            if k_tile % self.scale_window_tiles == 0:
                window_width = scale_width * self.scale_window_tiles
                scales = tile_slice(weight.scale, (rows, window_width),
                    (n_panel, k_tile // self.scale_window_tiles))
                self._copy_panel(exponents[None, 0:window_width], scales, cache_policy)
        else:
            scales = tile_slice(weight.scale, (rows, scale_width), (n_panel, k_tile))
            self._copy_panel(exponents[None, 0:scale_width], scales, cache_policy)

    @jit
    def _decode_and_publish_panel(self, weight, l1_slot, panel, subblock, inputs=None, scale_offset=None):
        rows = self.panel_rows
        decode = _decode_mxfp8_panel_fp32_packed if self.packed_output else _decode_mx_panel
        if const_expr(inputs is None):
            inputs = self.raw.next_read()
        if const_expr(self.load_rows == rows):
            decode(inputs[None, 0:self.payload_bytes], inputs[None, self.payload_bytes:self.input_bytes],
                self.decoded_write(), weight.fp8_type, rows, scale_offset)
            pair = tile_slice(l1_slot, (2 * rows, PROJECTION_KC), (panel, 0))
            mem_copy(pair.partition(dim=0, part_id=subblock), self.decoded_read())
        else:
            payload = inputs[None, 0:self.payload_bytes].view(self.load_rows, PROJECTION_KC)
            exponents = inputs[None, self.payload_bytes:self.input_bytes].view(self.load_rows, _MX_SCALE_PITCH)
            pair = tile_slice(l1_slot, (self.load_rows, PROJECTION_KC), (2 * panel + subblock, 0))
            for subpanel in range_constexpr(self.load_rows // rows):
                source = tile_slice(payload, (rows, PROJECTION_KC), (subpanel, 0))
                scales = tile_slice(exponents, (rows, _MX_SCALE_PITCH), (subpanel, 0))
                decode(source, scales, self.decoded_write(), weight.fp8_type, rows, scale_offset)
                mem_copy(pair.partition(dim=0, part_id=subpanel), self.decoded_read())

    @jit
    def prefetch_first(self, weight, n_tile, cache_policy):
        n_panel = n_tile * (self.width // self.load_rows) + get_subblock_id()
        if const_expr(self.shared_raw_slots):
            for ahead in range_constexpr(self.prefetch_distance):
                self._load_raw_panel(weight, n_panel + 2 * ahead, 0, cache_policy, self.raw_slots[ahead])
        else:
            for ahead in range_constexpr(self.prefetch_distance):
                self._load_raw_panel(weight, n_panel + 2 * ahead, 0, cache_policy)

    @jit
    def stage_prefetched(self, weight, n_tile, k_tile, k_tiles, cache_policy, defer_l1_read=False):
        panels_per_lane = self.width // (2 * self.load_rows)
        subblock = get_subblock_id()
        first_panel = n_tile * (2 * panels_per_lane) + subblock
        l1_slot = self.l1.next_write()
        if const_expr(self.shared_raw_slots):
            for panel in range_constexpr(panels_per_lane):
                current = self.raw_slots[panel]
                following = self.raw_slots[(panel + self.prefetch_distance) % self.raw_slot_count]
                next_panel = panel + self.prefetch_distance
                next_k_tile = k_tile + next_panel // panels_per_lane
                if next_k_tile < k_tiles:
                    next_n_panel = first_panel + 2 * (next_panel % panels_per_lane)
                    self._load_raw_panel(weight, next_n_panel, next_k_tile, cache_policy, following)
                scale_offset = (k_tile % self.scale_window_tiles) * (PROJECTION_KC // MX_GROUP) if const_expr(self.scale_window_tiles > 1) else None
                self._decode_and_publish_panel(weight, l1_slot, panel, subblock, current, scale_offset)
        else:
            for panel in range(panels_per_lane):
                # Keep raw reads ahead of decoding, wrapping panel order across K tiles.
                next_panel = panel + self.prefetch_distance
                next_k_tile = k_tile + next_panel // panels_per_lane
                if next_k_tile < k_tiles:
                    next_n_panel = first_panel + 2 * (next_panel % panels_per_lane)
                    self._load_raw_panel(weight, next_n_panel, next_k_tile, cache_policy)
                self._decode_and_publish_panel(weight, l1_slot, panel, subblock)
        if const_expr(defer_l1_read):
            return l1_slot
        else:
            return self.l1.next_read()

    @jit
    def stage(self, weight, n_tile, k_tile, cache_policy):
        tiles_per_subblock = self.width // (2 * self.load_rows)
        subblock = get_subblock_id()
        l1_slot = self.l1.next_write()
        for panel in range(tiles_per_subblock):
            n_panel = n_tile * 2 * tiles_per_subblock + 2 * panel + subblock
            self._load_raw_panel(weight, n_panel, k_tile, cache_policy)
            self._decode_and_publish_panel(weight, l1_slot, panel, subblock)
        return self.l1.next_read()


class _AIVBF16QKVPanel:
    def __init__(self, width):
        self.width = width
        self.l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((width, PROJECTION_KC)), depth=2)
        self.ub = RingBuffer(MemLoc.UB, dtypes.bfloat16,
                             make_layout((_MX_PANEL_ROWS, PROJECTION_KC)), depth=2, data_format="nz")

    @jit
    def stage(self, weight, n_tile, k_tile, cache_policy):
        tiles = self.width // (2 * _MX_PANEL_ROWS)
        subblock = get_subblock_id()
        target = self.l1.next_write()
        for panel in range(tiles):
            n_panel = n_tile * 2 * tiles + 2 * panel + subblock
            # A physical NZ K-block is contiguous across this aligned row panel.
            # Treat the storage as [K/16, N*16] ND to load its raw bytes via MTE2.
            bf16 = tile_slice(weight.data, (PROJECTION_KC // 16, _MX_PANEL_ROWS * 16), (k_tile, n_panel))
            ub = self.ub.next_write().reinterpret(
                layout=make_layout((PROJECTION_KC // 16, _MX_PANEL_ROWS * 16)), data_format="nd")
            _copy_weight_with_policy(ub, bf16, cache_policy)
            pair = tile_slice(target, (2 * _MX_PANEL_ROWS, PROJECTION_KC), (panel, 0))
            mem_copy(pair.partition(dim=0, part_id=subblock), self.ub.next_read())
        return self.l1.next_read()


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
    if const_expr(pool.data.rank == 4):
        return pool.data[slot, head, None, None].view(pool.capacity, TILE)
    begin = slot * pool.stride0 + head * pool.capacity * TILE
    return pool.data[begin:begin + pool.capacity * TILE,].view(pool.capacity, TILE)


@jit
def replay_batches(pool, begin, end):
    return ReplayPool(pool.data, pool.indices[begin:end,], pool.stride0, pool.heads, pool.capacity)


@jit
def _checkpoint_head(pool, batch, head):
    slot = dtypes.int64(pool.indices[batch])
    if const_expr(pool.data.rank == 4):
        return pool.data[slot, head, None, None].view(TILE, TILE)
    begin = slot * pool.stride0 + head * TILE * TILE
    return pool.data[begin:begin + TILE * TILE,].view(TILE, TILE)


@jit
def _checkpoint_batches(pool, begin, end):
    """切分逻辑 batch，同时保留原有 PA 状态池的完整物理存储。"""
    return _CheckpointPool(pool.data, pool.indices[begin:end,], pool.stride0)


@jit
def _conv_slot(pool, slot):
    if const_expr(pool.data.rank == 3):
        return pool.data[slot, None, None].view(pool.length, pool.width)
    begin = slot * pool.stride0
    return pool.data[begin:begin + pool.length * pool.width,].view(pool.length, pool.width)


def _physical_span(tensor):
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor[0].numel()
    return tensor.as_strided((span,), (1,))


@jit
def _publish_activated_beta(target, accumulator, rows, width, capacity, drain_after_copy=True):
    # Apply sigmoid directly to the FP32 projection accumulator.
    raw_storage = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((capacity // 2, width)), depth=1).next_write()
    beta_storage = Buffer(MemLoc.UB, dtypes.float32, make_layout((capacity // 2, width)))
    raw = raw_storage[0:rows // 2, 0:width]
    activated = beta_storage[0:rows // 2, 0:width]
    mem_copy(raw, accumulator.partition(dim=0))
    with vf(mode="simd"):
        full, _ = update_mask(VL, elem_bits=32)
        one = vdups(1.0, dtypes.float32)
        for segment in range(rows // 2 * width // VL):
            offset = segment * VL
            projected = vload(raw, offset)
            beta = vneg(projected, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full)
            vstore(activated, offset, beta, full)
    vec_sync_all()
    half = tile_slice(target, make_tiler((rows // 2, width), alignment=(1, 1)), (get_subblock_id(), 0))
    mem_copy(half, activated)
    if const_expr(drain_after_copy):
        vec_sync_all()
        cube_sync_all()


class _QKWorkspace(NamedTuple):
    data: Tensor
    norms: Tensor
    row0: int
    head0: int
    sequence: int
    norm_offset: int

    @property
    def shape(self):
        return self.data.shape

    def view(self, shape):
        return _QKWorkspace(self.data.view(shape), self.norms, self.row0, self.head0, self.sequence, self.norm_offset)


@jit
def _qk_data(workspace):
    if const_expr(isinstance(workspace, _QKWorkspace)):
        return workspace.data
    return workspace


@jit
def _qk_tile(workspace, tiler, coordinates, nominal_rows, nominal_columns):
    if const_expr(isinstance(workspace, _QKWorkspace)):
        data = tile_slice(workspace.data, tiler, coordinates)
        return _QKWorkspace(data, workspace.norms, workspace.row0 + coordinates[0] * nominal_rows,
            workspace.head0 + coordinates[1] * (nominal_columns // TILE), workspace.sequence, workspace.norm_offset)
    return tile_slice(workspace, tiler, coordinates)


@jit
def _qk_view(workspace, row_start, row_end, column_start, column_end):
    if const_expr(isinstance(workspace, _QKWorkspace)):
        return _QKWorkspace(workspace.data[row_start:row_end, column_start:column_end],
            workspace.norms, workspace.row0 + row_start,
            workspace.head0 + column_start // TILE, workspace.sequence, workspace.norm_offset)
    return workspace[row_start:row_end, column_start:column_end]


@jit
def _publish_scalar_norms(target, source):
    rows = target.data.shape[0]
    batches = rows // target.sequence
    begin = target.row0 // target.sequence
    norm_target = target.norms[target.head0, begin:begin + batches, None].view((batches, 16))[None, target.norm_offset:target.norm_offset + target.sequence]
    norm_source = source.view((source.shape[0] // 8, 8))[0:batches, 0:target.sequence]
    mem_copy(norm_target, norm_source)


class _DecayWorkspace(NamedTuple):
    data: Tensor
    alog: Tensor
    bias: Tensor
    lower: float
    first_head: int

    @property
    def shape(self):
        return self.data.shape

    def view(self, shape):
        return _DecayWorkspace(self.data.view(shape), self.alog, self.bias, self.lower, self.first_head)


@jit
def _decay_data(workspace):
    if const_expr(isinstance(workspace, _DecayWorkspace)):
        return workspace.data
    return workspace


@jit
def _decay_tile(workspace, tiler, coordinates):
    if const_expr(isinstance(workspace, _DecayWorkspace)):
        data = tile_slice(workspace.data, tiler, coordinates)
        # All producer column blocks are complete D=128 heads.
        return _DecayWorkspace(data, workspace.alog, workspace.bias, workspace.lower,
            workspace.first_head + coordinates[1] * (data.shape[1] // TILE))
    return tile_slice(workspace, tiler, coordinates)


@jit
def _decay_view(workspace, row_start, row_end, column_start, column_end):
    if const_expr(isinstance(workspace, _DecayWorkspace)):
        return _DecayWorkspace(workspace.data[row_start:row_end, column_start:column_end],
            workspace.alog, workspace.bias, workspace.lower, workspace.first_head + column_start // TILE)
    return workspace[row_start:row_end, column_start:column_end]


@jit
def _activate_decay_half(workspace, raw, rows):
    # Each AIV owns rows/2 by D128. Reuse its projection half in place.
    bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
    alpha = Buffer(MemLoc.UB, dtypes.float32, make_layout((VL,)))
    mem_copy(bias, workspace.bias[workspace.first_head:workspace.first_head + 1, None])
    mem_copy(alpha[0:1,], workspace.alog[workspace.first_head:workspace.first_head + 1,])
    with vf(mode="simd"):
        full, _ = update_mask(VL, elem_bits=32)
        one = vdups(1.0, dtypes.float32)
        negative_alpha = vneg(vexp(vload_broadcast(alpha, 0), mask=full), mask=full)
        for row in range(rows // 2):
            for segment in range(2):
                offset = row * TILE + segment * VL
                rounded = vcast(vload(raw, offset), dtypes.bfloat16, mask=full)
                gate = vcast(rounded, dtypes.float32, mask=full)
                gate = vadd(gate, vload(bias, segment * VL), mask=full)
                gate = vmul(negative_alpha, gate, mask=full)
                activated = vexp(gate, mask=full)
                activated = vadds(activated, 1.0, mask=full)
                activated = vdiv(one, activated, mask=full)
                activated = vmuls(activated, workspace.lower, mask=full)
                activated = vexp(activated, mask=full)
                vstore(raw, offset, activated, full)
    vec_sync_all()
    half = tile_slice(workspace.data, make_tiler((rows // 2, TILE), alignment=(1, 1)), (get_subblock_id(), 0))
    mem_copy(half, raw[0:rows // 2, None])




class _ProjectionOperations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object
    drain_beta_copy = True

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
        if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
            producer = _QKVWeightPanelMXFP8Dequant if isinstance(weight_gm, _MXQKVWeight) else _AIVBF16QKVPanel
            mx_panel = producer(self.tile_width)
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(
                    accumulator, a_l1_slot, beta_l1, kc_idx * (PROJECTION_KC // PROJECTION_KS), kc_idx == 0)
            else:
                if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
                    b_l1_slot = mx_panel.stage(weight_gm, output_tile, kc_idx, self.weight_l2_cache_ctl)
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
        """发布投影；FP32 beta 工作区由配对 AIV 完成 sigmoid。"""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        accumulator = self.l0c.next_read().reinterpret(layout=make_layout(self.l0c_shape), data_format="nz")
        if const_expr(isinstance(workspace_tile, _DecayWorkspace)):
            mem_copy(self.projection_half, accumulator.partition(dim=0))
            _activate_decay_half(workspace_tile, self.projection_half, self.row_count)
            vec_sync_all()
            cube_sync_all()
        elif const_expr(workspace_tile.dtype == dtypes.float32):
            _publish_activated_beta(workspace_tile, accumulator, self.row_count, self.tile_width, self.row_capacity, self.drain_beta_copy)
        else:
            mem_copy(workspace_tile[0:self.row_count, 0:self.tile_width], accumulator)

    def publish(self, workspace_tile, subblock_idx, norm_source=None):
        out_half = _qk_tile(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0), self.row_block, self.tile_width)
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx, norm_source=None):
        out_half = _qk_tile(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0), self.row_block, self.tile_width)
        if const_expr(isinstance(out_half, _QKWorkspace)):
            mem_copy(out_half.data, source)
            _publish_scalar_norms(out_half, norm_source)
        else:
            mem_copy(out_half, source)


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


@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))


class _Projection384Operations:
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    projection_fp32: object
    drain_beta_copy = True

    def _direct_b_ring(self, width):
        if self.b_l1 is not None:
            return self.b_l1
        return RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((width, PROJECTION_KC)), depth=2)

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
            producer = _QKVWeightPanelMXFP8Dequant if isinstance(weight_gm, _MXQKVWeight) else _AIVBF16QKVPanel
            mx_panel = producer(3 * TILE)
        else:
            direct_b = self._direct_b_ring(3 * TILE)
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
                b_l1_slot = mx_panel.stage(weight_gm, n_macro, kc_idx, self.weight_l2_cache_ctl)
            else:
                b_l1_slot = direct_b.next_write()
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
        if const_expr(getattr(self, "sequential_results", False)):
            mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        if const_expr(getattr(self, "sequential_results", False)):
            mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        if const_expr(getattr(self, "sequential_results", False)):
            mem_copy(self.projection_half2, self.l0c2.partition(dim=0))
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
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source, norm_source=None):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                target = _qk_view(workspace_gm, start, start + valid, output_head * TILE, (output_head + 1) * TILE)
                if const_expr(isinstance(target, _QKWorkspace)):
                    mem_copy(target.data, source[0:valid, None])
                    _publish_scalar_norms(target, norm_source)
                else:
                    mem_copy(target, source[0:valid, None])
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source, norm_source=norm_source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source, norm_source=None):
        whole_tile = _qk_tile(workspace_gm, (self.rows, TILE), (m_group, output_head), self.rows, TILE)
        out_half = _qk_tile(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0), self.rows // 2, TILE)
        if const_expr(isinstance(out_half, _QKWorkspace)):
            mem_copy(out_half.data, source)
            _publish_scalar_norms(out_half, norm_source)
        else:
            mem_copy(out_half, source)


class _Core32ProjectionOperations(_Projection384Operations):
    """为缓冲区布局各异的计算阶段提供共用投影操作。"""

    sequential_results = False
    row_capacity = 2 * TILE
    projection_k_slice = 64
    mx_panel_rows = 32
    mxfp8_l2_cache_ctl = None
    mxfp8_raw_workspace = None
    mxfp8_packed_output = False
    column_panels = 2

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        cache_override = const_expr(isinstance(weight_gm, _MXQKVWeight) and self.mxfp8_l2_cache_ctl is not None)
        cache_policy = self.weight_l2_cache_ctl
        if const_expr(cache_override):
            cache_policy = self.mxfp8_l2_cache_ctl
        if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
            producer = _QKVWeightPanelMXFP8Dequant if isinstance(weight_gm, _MXQKVWeight) else _AIVBF16QKVPanel
            mx_panel = (producer(3 * TILE, self.mx_panel_rows, direct_cache_ctl=cache_override,
                packed_output=self.mxfp8_packed_output,
                decoded_workspace=getattr(self, "mxfp8_decoded_workspace", None),
                raw_workspace=self.mxfp8_raw_workspace if cache_override else None,
                prefetch_distance=getattr(self, "mxfp8_prefetch_distance", 2) if cache_override and self.mx_panel_rows == 64
                    and self.mxfp8_packed_output else 1)
                if isinstance(weight_gm, _MXQKVWeight) else producer(3 * TILE))
            if const_expr(cache_override):
                mx_panel.prefetch_first(weight_gm, n_macro, cache_policy)
        else:
            direct_b = self._direct_b_ring(3 * TILE)
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)),
                (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(isinstance(weight_gm, (_MXQKVWeight, _AIVBF16QKVWeight))):
                if const_expr(cache_override):
                    b_l1_slot = mx_panel.stage_prefetched(weight_gm, n_macro, kc_idx,
                        k_tiles * TILE // PROJECTION_KC, cache_policy)
                else:
                    b_l1_slot = mx_panel.stage(weight_gm, n_macro, kc_idx, cache_policy)
            else:
                b_l1_slot = direct_b.next_write()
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
                    if const_expr(not self.sequential_results):
                        mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    if const_expr(not self.sequential_results):
                        mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    if const_expr(not self.sequential_results):
                        mem_copy(self.projection_half2, self.l0c2.partition(dim=0))


    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source, norm_source=None):
        whole_tile = _qk_tile(workspace_gm, make_tiler((self.rows, TILE), alignment=(16, 16)), (m_group, output_head), self.rows, TILE)
        out_half = _qk_tile(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0), self.rows // 2, TILE)
        if const_expr(isinstance(out_half, _QKWorkspace)):
            mem_copy(out_half.data, source)
            _publish_scalar_norms(out_half, norm_source)
        else:
            mem_copy(out_half, source)


    @jit
    def matmul_hidden2(self, x, w, group, macro):
        k_tiles = HIDDEN_SIZE // PROJECTION_KC
        width = self.column_panels * TILE
        cache_override = const_expr(isinstance(w, _MXQKVWeight) and self.mxfp8_l2_cache_ctl is not None)
        cache_policy = self.weight_l2_cache_ctl
        if const_expr(cache_override):
            cache_policy = self.mxfp8_l2_cache_ctl
        if const_expr(isinstance(w, (_MXQKVWeight, _AIVBF16QKVWeight))):
            mx_panel = (
                _QKVWeightPanelMXFP8Dequant(width, self.mx_panel_rows, direct_cache_ctl=cache_override,
                    raw_workspace=self.mxfp8_raw_workspace, packed_output=self.mxfp8_packed_output)
                if isinstance(w, _MXQKVWeight) else _AIVBF16QKVPanel(width)
            )
            if const_expr(cache_override):
                mx_panel.prefetch_first(w, macro, cache_policy)
        else:
            direct_b = self._direct_b_ring(width)
        for kc in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format="nz")
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows: group * self.rows + valid,
                    kc * 256: (kc + 1) * 256,], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)),
                    options=copy_options(l2_cache_ctl=0))
            if const_expr(isinstance(w, (_MXQKVWeight, _AIVBF16QKVWeight))):
                if const_expr(cache_override):
                    b = mx_panel.stage_prefetched(w, macro, kc, k_tiles, cache_policy)
                else:
                    b = mx_panel.stage(w, macro, kc, cache_policy)
            else:
                b = direct_b.next_write()
                self._copy_projection_weight(b, tile_slice(w, (width, 256), (macro, kc)))
            for ks in range(PROJECTION_KC // self.projection_k_slice):
                l0a = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_source_2 = tile_slice(a, (self.row_capacity, self.projection_k_slice),
                    (0, ks * self.projection_k_slice // self.projection_k_slice))[0:self.rows, None]
                l0a = l0a[tuple(map(slice, l0a_source_2.shape))]
                mem_copy(l0a, l0a_source_2)
                l0b = self.l0b.next_write()
                l0b_source_3 = tile_slice(b, (128, self.projection_k_slice), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source_3.shape))]
                mem_copy(l0b, l0b_source_3)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                if const_expr(self.column_panels == 2):
                    l0b = self.l0b.next_write()
                    l0b_source_4 = tile_slice(b, (128, self.projection_k_slice), (1, ks))
                    l0b = l0b[tuple(map(slice, l0b_source_4.shape))]
                    mem_copy(l0b, l0b_source_4)
                    matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)


class _DynamicProjectionOperations(_Core32ProjectionOperations):
    """复用投影组件，并在运行时选择权重缓存策略。"""

    mx_panel_rows = _MX_PANEL_ROWS

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)


class QKVPairHeadLookaheadMXFP8Dequant(_QKVWeightPanelMXFP8Dequant):
    """Two N256 L1 slots serve paired heads and a two-K tail prefix; UB stays private."""

    def __init__(self):
        super().__init__(2 * TILE, 64, direct_cache_ctl=True, packed_output=True, l1_depth=2)

    @jit
    def _load_head(self, weight, head, kc, policy, paired):
        raw = self.raw.next_write()
        payload = raw[None, 0:self.payload_bytes].view(64, PROJECTION_KC)
        exponent = raw[None, self.payload_bytes:self.input_bytes].view(64, _MX_SCALE_PITCH)
        panel = 2 * head + get_subblock_id()
        self._copy_panel(payload, tile_slice(weight.data, (64, PROJECTION_KC), (panel, kc)), policy)
        # Pair traversal keeps one head in each parity slot. Single-head traversal
        # alternates K parity, so both slots need a copy of the four-K scale window.
        if const_expr(paired):
            refresh = kc % 4 == 0
        else:
            refresh = kc % 4 < 2
        if refresh:
            self._copy_panel(exponent, tile_slice(weight.scale, (64, _MX_SCALE_PITCH),
                (panel, kc // 4)), policy)

    @jit
    def prefetch_pair(self, weight, first_head, policy):
        self._load_head(weight, first_head, 0, policy, True)

    @jit
    def stage_pair(self, weight, first_head, kc, policy):
        target = self.l1.next_write()
        for panel in range_constexpr(2):
            following = panel + 1
            next_k = kc + following // 2
            if next_k < HIDDEN_SIZE // PROJECTION_KC:
                self._load_head(weight, first_head + following % 2, next_k, policy, True)
            self._decode_and_publish_panel(weight, target, panel, get_subblock_id(),
                scale_offset=(kc % 4) * (PROJECTION_KC // MX_GROUP))
        return self.l1.next_read()

    @jit
    def stage_tail(self, weight, head, kc, policy):
        target = self.l1.next_write()
        if kc + 1 < HIDDEN_SIZE // PROJECTION_KC:
            self._load_head(weight, head, kc + 1, policy, False)
        self._decode_and_publish_panel(weight, target, 0, get_subblock_id(),
            scale_offset=(kc % 4) * (PROJECTION_KC // MX_GROUP))
        return target

    @jit
    def prefetch_tail(self, weight, head, policy):
        self._load_head(weight, head, 0, policy, False)
        for kc in range_constexpr(2):
            self.stage_tail(weight, head, kc, policy)
