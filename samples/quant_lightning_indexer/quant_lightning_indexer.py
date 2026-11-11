# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Kimi CP/MTP QLI MXFP8 implementation.

The public ABI is the one in the public interface specification: q is ``float8_e4m3fn[T1,32,128]`` and
k is ``float8_e4m3fn[block_num,block_size,1,128]``.
The Torch-facing host layer only validates the public ABI, builds launch
metadata/workspaces, and allocates public outputs.  It never creates
test inputs or computes a CPU reference.  DSL kernels load native FP8 E4M3FN
into L1/L0 and perform the Cube MX QK product into an FP32 accumulator.
Cube reads paged K and scales directly from GM. Directed FP32 FIXP copies deliver the M halves to their AIVs. VEC1 applies FP32 ReLU,
FP32 weighted reduction and a final BF16 conversion and uint16 streaming TopK over each rank's visible prefix.
"""

from __future__ import annotations

__all__ = ["quant_lightning_indexer"]
import os
import threading
from math import gcd
import cannbotdsl
import torch
from cannbotdsl.aot import export
from cannbotdsl import MemLoc, ProfileSpec, Tensor, dtypes, get_platform_info
from cannbotdsl.buffer import UB, make_buffer
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl import TensorSpec
from cannbotdsl.lang.vf import vf
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.constexpr import range_constexpr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id, get_block_num
from cannbotdsl.ops.matmul import matmul as dsl_matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import (
    PIPE,
    global_sync_all,
    vec_sync_all,
    cube_sync_intra_wait,
    cube_sync_intra_arrive,
    vec_sync_intra_wait,
    vec_sync_intra_arrive,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.tensor import (
    reinterpret,
    make_pointer,
    make_tensor,
    make_layout,
    tile_slice,
)
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.sync import cube_sync_all
from cannbotdsl.ring_buffer import RingBuffer, make_ring_buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.ops.memcpy import copy_options

QUERY_TILE_ROWS = 8
TILE_N = 128
QK_COLUMNS = TILE_N
LOGICAL_D = 128
STORAGE_D = LOGICAL_D
N1 = 32
N2 = 1
MAX_CUBE_WORKERS = 36
LD_RECORD_START = 36
METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
LI_UNPADDED_HEAD = 2
LI_UNPADDED_TAIL = 4
LD_UNPADDED = 2
LD_FIRST_CORE_FIELD = 7
LD_CANDIDATE_ALIGNMENT = 16
METADATA_ROWS = METADATA_ELEMENTS // METADATA_FIELDS
BF16_NEG_INF_BITS = 65408
BF16_SIGN_BIT = 32768
UINT16_ALL_BITS = 65535
STREAM_TOPK_TRUNK_LEN = 32768
MAX_MERGE_PARTS = 32
MAX_PA_BLOCK_SIZE = 1024
PA_BLOCK_ALIGNMENT = 16
QK_ROW_BYTES = TILE_N * 4
QK_SLOT_SHAPE = (96, 256)
QK_SLOT_BYTES = QK_SLOT_SHAPE[0] * QK_SLOT_SHAPE[1] * 4
QK_UB_BYTES = 2 * QK_SLOT_BYTES
HISTOGRAM_SLOT_OFFSET = 128 * 2  # uint16直方图半行的字节数，与FP32 QK无关。
VECTOR_AFTER_QK_BYTES = 12288
HISTOGRAM_AFTER_QK_BYTES = 24576
KEY_STORAGE_ROW_ELEMENTS = N2 * STORAGE_D
KEY_SCALE_STORAGE_ROW_ELEMENTS = N2 * 2 * 2


UB_CAPACITY_BYTES = 262144
UB_ALIGNMENT_BYTES = 32
VECTOR_UB_OFFSET = QK_UB_BYTES + VECTOR_AFTER_QK_BYTES
HISTOGRAM_UB_OFFSET = QK_UB_BYTES + HISTOGRAM_AFTER_QK_BYTES
TOPK_HISTOGRAM_UB_OFFSET = HISTOGRAM_UB_OFFSET + QUERY_TILE_ROWS * QK_ROW_BYTES


@jit
def _fp32_pair_to_bf16(low, high, mask32):
    low16 = rr.vcast(
        low, dtypes.bfloat16, mask=mask32, rounding="rna", reg_layout=rr.RegLayout.ZERO
    )
    high16 = rr.vcast(
        high, dtypes.bfloat16, mask=mask32, rounding="rna", reg_layout=rr.RegLayout.ZERO
    )
    packed, _ = rr.vdeinterleave(
        rr.vreinterpret_lanes(low16, dtypes.uint16),
        rr.vreinterpret_lanes(high16, dtypes.uint16),
    )
    return rr.vreinterpret(packed, dtypes.bfloat16)


@jit
def _encode_bf16_sort_key(value, mask):
    bits = rr.vreinterpret(value, dtypes.uint16)
    # 负数翻转全部位，非负数只翻转符号位，保持 BF16 数值顺序。
    sign = rr.vreinterpret(
        rr.vshr(rr.vreinterpret(bits, dtypes.int16), 15, mask=mask),
        dtypes.uint16,
    )
    flip = rr.vbitwise_or(
        sign, rr.vdups(BF16_SIGN_BIT, dtypes.uint16, mask=mask), mask=mask
    )
    return rr.vbitwise_xor(bits, flip, mask=mask)


@jit
def _decode_bf16_sort_key(keys, mask):
    positive = rr.veq(
        rr.vbitwise_and(
            keys, rr.vdups(BF16_SIGN_BIT, dtypes.uint16, mask=mask), mask=mask
        ),
        rr.vdups(BF16_SIGN_BIT, dtypes.uint16, mask=mask),
        mask=mask,
    )
    value_bits = rr.vselect(
        rr.vbitwise_xor(
            keys, rr.vdups(BF16_SIGN_BIT, dtypes.uint16, mask=mask), mask=mask
        ),
        rr.vbitwise_xor(
            keys, rr.vdups(UINT16_ALL_BITS, dtypes.uint16, mask=mask), mask=mask
        ),
        cond_mask=positive,
    )
    return value_bits


@jit
def _decode_cached_score_bits(keys, mask):
    return rr.vselect(
        rr.vbitwise_xor(
            keys, rr.vdups(BF16_SIGN_BIT, dtypes.uint16, mask=mask), mask=mask
        ),
        rr.vbitwise_xor(
            keys, rr.vdups(UINT16_ALL_BITS, dtypes.uint16, mask=mask), mask=mask
        ),
        cond_mask=rr.vges(keys, BF16_SIGN_BIT, mask=mask),
    )


@jit
def _cp_visible_k(length, query_length, query_row, causal_end, world, rank, stride):
    end = max(
        dtypes.int64(0),
        dtypes.int64(causal_end)
        - dtypes.int64(query_length)
        + dtypes.int64(query_row)
        + 1,
    )
    owned = end
    if world != 1:
        cycle = world * stride
        owned = end // cycle * stride + min(
            stride, max(dtypes.int64(0), end % cycle - rank * stride)
        )
    return dtypes.int32(min(dtypes.int64(length), owned))


class _UbPool:
    """编译期 UB 区间规划：保留显式别名，为其余暂存分配空闲区间。"""

    def __init__(self, start=0):
        self.start = start
        self.regions = []

    def slots(self, shape, dtype, depth=1, stride=None, addr=None):
        if stride is None:
            strides = []
            element_stride = 1
            for axis_size in reversed(shape):
                strides.insert(0, element_stride)
                element_stride *= axis_size
            stride = tuple(strides)
        span_bytes = (
            (sum(((size - 1) * step for size, step in zip(shape, stride))) + 1)
            * dtype.bits
            // 8
        )
        alignment_mask = UB_ALIGNMENT_BYTES - 1
        slot_pitch = (
            (span_bytes + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES
        )
        start = (
            (self.start + alignment_mask) // UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES
            if addr is None
            else addr
        )
        if addr is None:
            for ub_begin, ub_end in sorted(self.regions):
                if start + slot_pitch * depth <= ub_begin:
                    break
                start = max(start, ub_end)
        self.regions.append((start, start + slot_pitch * depth))
        if (
            start < 0
            or start + span_bytes + (depth - 1) * slot_pitch > UB_CAPACITY_BYTES
        ):
            raise ValueError("QLI UB allocation exceeds the device capacity")
        ub_root = UB.view(UB_CAPACITY_BYTES)
        return [
            reinterpret(
                ub_root,
                dtype=dtype,
                offset=start + slot * slot_pitch,
                layout=make_layout(shape, stride=stride),
            )
            for slot in range(depth)
        ]


def _ub_buffer(pool, shape, dtype, *, addr=None, stride=None):
    return make_buffer(pool.slots(shape, dtype, stride=stride, addr=addr)[0])


def _ub_ring_buffer(pool, shape, dtype, *, depth=1, addr=None, stride=None):
    slots = pool.slots(shape, dtype, depth=depth, stride=stride, addr=addr)
    return make_ring_buffer(slots)


def _offset_view(tensor, offsets):
    """Rebase an ND input with the current DSL's zero-copy interval slicing."""
    if all((isinstance(offset, int) and offset == 0 for offset in offsets)):
        return tensor
    return tensor[tuple((slice(offset, None) for offset in offsets))]


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _pa_axis0_storage_rows(
    tensor: torch.Tensor,
    name: str,
    expected_inner_strides: tuple[int, ...],
    storage_row_elements: int,
) -> tuple[int, int]:
    """Validate ASC's PA stride contract and expose its storage-row span.

    Only axis 0 may contain padding. The returned extent includes that
    padding without copying or repacking public input data; the fused kernel
    still selects physical pages with the original axis-0 stride.
    """
    strides = tuple((int(step) for step in tensor.stride()))
    if strides[1:] != expected_inner_strides:
        raise ValueError(
            f"{name} only supports non-contiguous storage on axis 0 in PA_BBND layout"
        )
    stride0 = strides[0]
    if stride0 < 0:
        raise ValueError(f"{name} axis-0 stride must be non-negative")
    if stride0 % storage_row_elements != 0:
        raise ValueError(f"{name} axis-0 stride must preserve complete PA storage rows")
    blocks = int(tensor.shape[0])
    if blocks <= 0:
        raise ValueError(f"{name} must contain at least one physical PA block")
    storage_rows = (blocks - 1) * (stride0 // storage_row_elements) + int(
        tensor.shape[1]
    )
    return (stride0, storage_rows)


class QliRawTopKWorkspace:
    """UB scratch shared by sequential exact TopK stages."""

    def __init__(
        self,
        max_trunk_len: int,
        max_topk: int,
        live_histogram=None,
        merge_only=False,
    ):
        self.ub_pool = _UbPool()
        if live_histogram is not None:
            self.ub_pool.regions.append(live_histogram)
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.topk_pad = ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = (
            ceil_div(self.max_trunk_len + (0 if merge_only else self.topk_pad), 128)
            * 128
        )
        self.merge_key = _ub_ring_buffer(
            self.ub_pool, (1, self.merge_len_pad), dtypes.uint16, depth=1, addr=0
        )
        self._allocate_index_scratch(merge_only)
        if not merge_only:
            self.history_idx = _ub_buffer(
                self.ub_pool, (2, self.topk_pad), dtypes.int32
            )
            self.next_idx = self.history_idx

    def _allocate_index_scratch(self, merge_only=False):
        self.tmp_idx = _ub_buffer(self.ub_pool, (self.merge_len_pad,), dtypes.uint16)
        self.histogram = _ub_buffer(
            self.ub_pool,
            (256,),
            dtypes.uint16,
            addr=None if merge_only else TOPK_HISTOGRAM_UB_OFFSET,
        )
        if not merge_only:
            self.history_key = _ub_buffer(
                self.ub_pool, (2, self.topk_pad), dtypes.uint16
            )
            self.next_history_key = self.history_key


class QliRawTopKSelector:
    """ASC Arch35 uint16 radix TopK with in-AIV trunk/history merge.

    This is not LD/S2 core splitting.  One AIV processes a row sequentially in
    configured UB-sized trunks.  The first trunk creates a TopK history; every later pass runs
    the same radix selector over ``history + current trunk`` and maps its local
    uint16 positions back to global int32 token indices.
    """

    def __init__(self, topk: int, workspace: QliRawTopKWorkspace):
        self.ub_pool = workspace.ub_pool
        self.topk = int(topk)
        if self.topk <= 0:
            raise ValueError("ASC raw TopK requires positive topk")
        self.trunk_len = workspace.max_trunk_len
        self.topk_pad = ceil_div(self.topk, 256) * 256
        self.merge_len_pad = workspace.merge_len_pad
        self.workspace = workspace
        if (
            self.trunk_len > workspace.max_trunk_len
            or self.topk > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad
        ):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        self.output_idx_stage = _ub_ring_buffer(
            self.ub_pool, (1, self.topk), dtypes.int32, depth=1
        )
        self.output_value_bits_stage = _ub_ring_buffer(
            self.ub_pool, (1, self.topk), dtypes.uint16, depth=1
        )
        self.hist_slot0 = workspace.histogram
        self.hist_slot1 = workspace.histogram

    @jit
    def _ranked_output_vf(
        self, keys, pos32, chunk, mask16, mask32, index_base, output_valid_count
    ):
        value_bits = keys
        valid32 = rr.vlts(
            rr.varange(chunk * 64, dtypes.uint32), output_valid_count, mask=mask32
        )
        valid16 = rr.vlts(
            rr.varange(chunk * 64, dtypes.uint16), output_valid_count, mask=mask16
        )
        indices = rr.vselect(
            rr.vadds(rr.vreinterpret(pos32, dtypes.int32), index_base, mask=mask32),
            rr.vdups(-1, dtypes.int32, mask=mask32),
            cond_mask=valid32,
        )
        value_bits = rr.vselect(
            value_bits,
            rr.vdups(0, dtypes.uint16, mask=mask16),
            cond_mask=valid16,
        )
        return (indices, value_bits)

    @jit
    def _collect_threshold_indices_vf(self, sort_key, valid_len, tmp_idx, kth):
        ureg = rr.vstore_unalign_begin(tmp_idx)
        valid_chunk_count = (valid_len + 127) // 128
        for chunk in dsl_range(valid_chunk_count, unroll=1):
            valid_count = valid_len - chunk * 128
            mask16 = rr.update_mask(valid_count, elem_bits=16)[0]
            keys = rr.vload(sort_key, chunk * 128)
            idx = rr.varange(chunk * 128, dtypes.uint16)
            sq = rr.vsqueeze_and_storeunalign_init(
                idx, mask=rr.vgt(keys, kth, mask=mask16)
            )
            rr.vsqueeze_and_storeunalign(tmp_idx, 0, sq, ureg)
        for chunk in dsl_range(valid_chunk_count, unroll=1):
            valid_count = valid_len - chunk * 128
            mask16 = rr.update_mask(valid_count, elem_bits=16)[0]
            keys = rr.vload(sort_key, chunk * 128)
            idx = rr.varange(chunk * 128, dtypes.uint16)
            sq = rr.vsqueeze_and_storeunalign_init(
                idx, mask=rr.veq(keys, kth, mask=mask16)
            )
            rr.vsqueeze_and_storeunalign(tmp_idx, 0, sq, ureg)
        rr.vstore_unalign_post(tmp_idx, 0, ureg)

    @jit
    def _emit_indices_only_vf(self, tmp, out, output_valid_count, index_base):
        for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
            mask = rr.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
            positions = rr.vunpack(
                rr.vload(tmp, chunk * 64), dtypes.uint32, part="lower"
            )
            indices = rr.vadds(
                rr.vreinterpret(positions, dtypes.int32), index_base, mask=mask
            )
            valid = rr.vlts(
                rr.varange(chunk * 64, dtypes.uint32), output_valid_count, mask=mask
            )
            rr.vstore(
                out,
                chunk * 64,
                rr.vselect(
                    indices, rr.vdups(-1, dtypes.int32, mask=mask), cond_mask=valid
                ),
                mask,
            )

    @jit
    def _prepare_ld_merge(self, partial_indices, partial_bits, valid_length, preloaded):
        if not preloaded:
            mem_copy(
                reinterpret(
                    self.ld_indices.next_write(), layout=make_layout((1, valid_length))
                ),
                partial_indices[0:1, 0:valid_length],
            )
            mem_copy(
                reinterpret(
                    self.ld_bits.next_write(), layout=make_layout((1, valid_length))
                ),
                partial_bits[0:1, 0:valid_length],
            )
        # LD工作区直接保存uint16排序键，与ASC一致，无BF16还原/重编码。
        trunk_read = self.ld_bits.next_read()
        ld_idx_read = self.ld_indices.next_read()
        ld_bits_read = trunk_read
        self._find_indices(trunk_read, valid_length, self.workspace.tmp_idx)
        return (trunk_read, ld_idx_read, ld_bits_read)

    @jit
    def _emit_ld_values(
        self,
        current_trunk,
        ld_indices,
        ld_bits,
        output_offset,
        gm_sparse_indices,
        gm_selected_value_bits,
        emit_gm=1,
    ):
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()
        output_valid_count = dtypes.int32(self.topk)
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                mask16 = rr.mask_and(
                    rr.update_mask(count, elem_bits=16)[0],
                    rr.update_mask(64, elem_bits=16)[0],
                    exec_mask=rr.update_mask(64, elem_bits=16)[0],
                )
                positions = rr.vunpack(
                    rr.vload(self.workspace.tmp_idx, chunk * 64),
                    dtypes.uint32,
                    part="lower",
                )
                indices = rr.vgather(
                    ld_indices, rr.vreinterpret(positions, dtypes.uint32), mask=mask32
                )
                positions16 = rr.vload(self.workspace.tmp_idx, chunk * 64)
                keys = rr.vgather(current_trunk, positions16, mask=mask16)
                value_bits = rr.vgather(ld_bits, positions16, mask=mask16)
                rr.vlts(
                    rr.varange(chunk * 64, dtypes.uint32),
                    output_valid_count,
                    mask=mask32,
                )
                rr.vlts(
                    rr.varange(chunk * 64, dtypes.uint16),
                    output_valid_count,
                    mask=mask16,
                )
                key_valid16 = rr.vselect(
                    rr.vdups(1, dtypes.uint16, mask=mask16),
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    cond_mask=rr.vges(keys, 1, mask=mask16),
                )
                key_valid32 = rr.vunpack(key_valid16, dtypes.uint32, part="lower")
                indices = rr.vselect(
                    indices,
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    cond_mask=rr.veqs(key_valid32, 1, mask=mask32),
                )
                valid_flags32 = rr.vselect(
                    rr.vdups(1, dtypes.int32, mask=mask32),
                    rr.vdups(0, dtypes.int32, mask=mask32),
                    cond_mask=rr.vges(indices, 0, mask=mask32),
                )
                valid_flags16 = rr.vpack(
                    rr.vreinterpret(valid_flags32, dtypes.uint32),
                    dtypes.uint16,
                    part="lower",
                )
                indices = rr.vselect(
                    indices,
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    cond_mask=rr.vges(indices, 0, mask=mask32),
                )
                value_bits = rr.vselect(
                    value_bits,
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    cond_mask=rr.veqs(valid_flags16, 1, mask=mask16),
                )
                indices = rr.vselect(
                    rr.vadds(indices, output_offset, mask=mask32),
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    cond_mask=rr.veqs(valid_flags32, 1, mask=mask32),
                )
                rr.vstore(output_idx_stage, chunk * 64, indices, mask32)
                rr.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            rr.vmem_bar("vst_vld")
        if emit_gm != 0:
            mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())
            mem_copy(gm_selected_value_bits, self.output_value_bits_stage.next_read())

    def _init_ld_buffers(self, splits):
        self.ld_length = int(splits) * self.topk
        storage_length = ceil_div(self.ld_length, 128) * 128
        self.ld_indices = _ub_ring_buffer(
            self.ub_pool, (1, storage_length), dtypes.int32, depth=1
        )
        self.ld_bits = self.workspace.merge_key

    @jit
    def _select_from_prefix_hist_vf(
        self,
        sort_key,
        valid_len,
        tmp_idx,
        histogram_low_reg,
        histogram_high_reg,
        threshold_out=None,
    ):
        full16 = rr.update_mask(128, elem_bits=16)[0]
        rr.update_mask(1, elem_bits=16)[0]
        bottom_k = valid_len - self.topk + 1
        all_ones = rr.vdups(UINT16_ALL_BITS, dtypes.uint16, mask=full16)
        hist0 = histogram_low_reg
        hist1 = histogram_high_reg
        candidate0 = rr.vselect(
            rr.varange(0, dtypes.uint16),
            all_ones,
            cond_mask=rr.vges(hist0, bottom_k, mask=full16),
        )
        candidate1 = rr.vselect(
            rr.varange(128, dtypes.uint16),
            all_ones,
            cond_mask=rr.vges(hist1, bottom_k, mask=full16),
        )
        high_target = rr.vreduce_min(
            rr.vmin(candidate0, candidate1, mask=full16), mask=full16
        )
        full16 = rr.update_mask(128, elem_bits=16)[0]
        rr.update_mask(1, elem_bits=16)[0]
        zero16 = rr.vdups(0, dtypes.uint16, mask=full16)
        one16 = rr.vdups(1, dtypes.uint16, mask=full16)
        bottom_k = valid_len - self.topk + 1
        high_target = rr.vdup(high_target, mask=full16)
        high_target8 = rr.vreinterpret_lanes(
            rr.vbitwise_or(
                high_target, rr.vshl(high_target, 8, mask=full16), mask=full16
            ),
            dtypes.uint8,
        )
        prev = rr.vsub(high_target, one16, mask=full16)
        is_zero = rr.veqs(high_target, 0, mask=full16)
        prev = rr.vselect(zero16, prev, cond_mask=is_zero)
        prev_lane = rr.vbitwise_and(
            prev, rr.vdups(127, dtypes.uint16, mask=full16), mask=full16
        )
        prev0 = rr.vgather_reg(histogram_low_reg, prev_lane)
        prev1 = rr.vgather_reg(histogram_high_reg, prev_lane)
        prev_count = rr.vselect(prev0, prev1, cond_mask=rr.vlts(prev, 128, mask=full16))
        prev_count = rr.vselect(zero16, prev_count, cond_mask=is_zero)
        next_k = rr.vsub(
            rr.vdups(bottom_k, dtypes.uint16, mask=full16), prev_count, mask=full16
        )
        next_k_register = rr.vdup(next_k, mask=full16)
        l0c0 = rr.vdups(0, dtypes.uint16, mask=full16)
        l1c0 = rr.vdups(0, dtypes.uint16, mask=full16)
        l0c1 = rr.vdups(0, dtypes.uint16, mask=full16)
        l1c1 = rr.vdups(0, dtypes.uint16, mask=full16)
        l0c2 = rr.vdups(0, dtypes.uint16, mask=full16)
        l1c2 = rr.vdups(0, dtypes.uint16, mask=full16)
        l0c3 = rr.vdups(0, dtypes.uint16, mask=full16)
        l1c3 = rr.vdups(0, dtypes.uint16, mask=full16)
        full8 = rr.update_mask(256, elem_bits=8)[0]
        for block in dsl_range(valid_len // 1024, unroll=1):
            low, high = rr.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            eq_high = rr.veq(high, high_target8, mask=full8)
            l0c0 = rr.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = rr.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
            low, high = rr.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            eq_high = rr.veq(high, high_target8, mask=full8)
            l0c1 = rr.vhistogram_accumulate(l0c1, low, mask=eq_high, bin=0)
            l1c1 = rr.vhistogram_accumulate(l1c1, low, mask=eq_high, bin=1)
            low, high = rr.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            eq_high = rr.veq(high, high_target8, mask=full8)
            l0c2 = rr.vhistogram_accumulate(l0c2, low, mask=eq_high, bin=0)
            l1c2 = rr.vhistogram_accumulate(l1c2, low, mask=eq_high, bin=1)
            low, high = rr.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            eq_high = rr.veq(high, high_target8, mask=full8)
            l0c3 = rr.vhistogram_accumulate(l0c3, low, mask=eq_high, bin=0)
            l1c3 = rr.vhistogram_accumulate(l1c3, low, mask=eq_high, bin=1)
        for chunk in dsl_range(
            valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1
        ):
            mask8 = rr.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            low, high = rr.vload_deinterleave(sort_key, chunk * 256, width="b8")
            eq_high = rr.veq(high, high_target8, mask=mask8)
            l0c0 = rr.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = rr.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
        l0 = rr.vadd(l0c0, l0c1, mask=full16)
        l0 = rr.vadd(l0, l0c2, mask=full16)
        l0 = rr.vadd(l0, l0c3, mask=full16)
        l1 = rr.vadd(l1c0, l1c1, mask=full16)
        l1 = rr.vadd(l1, l1c2, mask=full16)
        l1 = rr.vadd(l1, l1c3, mask=full16)
        full16 = rr.update_mask(128, elem_bits=16)[0]
        rr.update_mask(1, elem_bits=16)[0]
        next_k = next_k_register
        all_ones = rr.vdups(UINT16_ALL_BITS, dtypes.uint16, mask=full16)
        hist0 = l0
        hist1 = l1
        candidate0 = rr.vselect(
            rr.varange(0, dtypes.uint16),
            all_ones,
            cond_mask=rr.vge(hist0, next_k, mask=full16),
        )
        candidate1 = rr.vselect(
            rr.varange(128, dtypes.uint16),
            all_ones,
            cond_mask=rr.vge(hist1, next_k, mask=full16),
        )
        low_target = rr.vreduce_min(
            rr.vmin(candidate0, candidate1, mask=full16), mask=full16
        )
        full16 = rr.update_mask(128, elem_bits=16)[0]
        low_target = rr.vdup(low_target, mask=full16)
        kth = rr.vbitwise_or(
            rr.vshl(high_target, 8, mask=full16), low_target, mask=full16
        )
        if const_expr(threshold_out is not None):
            rr.vstore(threshold_out, 0, kth, rr.update_mask(1, elem_bits=16)[0])
        self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
        rr.vmem_bar("vst_vld")

    @jit
    def _scan_high_histogram_vf(self, sort_key, valid_len):
        full16 = rr.update_mask(128, elem_bits=16)[0]
        h0c0 = rr.vdups(0, dtypes.uint16, mask=full16)
        h1c0 = rr.vdups(0, dtypes.uint16, mask=full16)
        h0c1 = rr.vdups(0, dtypes.uint16, mask=full16)
        h1c1 = rr.vdups(0, dtypes.uint16, mask=full16)
        h0c2 = rr.vdups(0, dtypes.uint16, mask=full16)
        h1c2 = rr.vdups(0, dtypes.uint16, mask=full16)
        h0c3 = rr.vdups(0, dtypes.uint16, mask=full16)
        h1c3 = rr.vdups(0, dtypes.uint16, mask=full16)
        full8 = rr.update_mask(256, elem_bits=8)[0]
        for block in dsl_range(valid_len // 1024, unroll=1):
            _, high = rr.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            h0c0 = rr.vhistogram_accumulate(h0c0, high, mask=full8, bin=0)
            h1c0 = rr.vhistogram_accumulate(h1c0, high, mask=full8, bin=1)
            _, high = rr.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            h0c1 = rr.vhistogram_accumulate(h0c1, high, mask=full8, bin=0)
            h1c1 = rr.vhistogram_accumulate(h1c1, high, mask=full8, bin=1)
            _, high = rr.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            h0c2 = rr.vhistogram_accumulate(h0c2, high, mask=full8, bin=0)
            h1c2 = rr.vhistogram_accumulate(h1c2, high, mask=full8, bin=1)
            _, high = rr.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            h0c3 = rr.vhistogram_accumulate(h0c3, high, mask=full8, bin=0)
            h1c3 = rr.vhistogram_accumulate(h1c3, high, mask=full8, bin=1)
        for chunk in dsl_range(
            valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1
        ):
            mask8 = rr.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            _, high = rr.vload_deinterleave(sort_key, chunk * 256, width="b8")
            h0c0 = rr.vhistogram_accumulate(h0c0, high, mask=mask8, bin=0)
            h1c0 = rr.vhistogram_accumulate(h1c0, high, mask=mask8, bin=1)
        histogram_low_reg = rr.vadd(h0c0, h0c1, mask=full16)
        histogram_low_reg = rr.vadd(histogram_low_reg, h0c2, mask=full16)
        histogram_low_reg = rr.vadd(histogram_low_reg, h0c3, mask=full16)
        histogram_high_reg = rr.vadd(h1c0, h1c1, mask=full16)
        histogram_high_reg = rr.vadd(histogram_high_reg, h1c2, mask=full16)
        histogram_high_reg = rr.vadd(histogram_high_reg, h1c3, mask=full16)
        return (histogram_low_reg, histogram_high_reg)

    @jit
    def _load_merge(
        self, gm_keys, history, merge, source_offset, history_prefix, length
    ):
        """直接将当前 trunk 搬入合并槽，前缀保留上一轮 TopK。"""
        copied = (length + 127) // 128 * 128
        merge_slot = merge.next_write()
        mem_copy(
            reinterpret(
                _offset_view(merge_slot, (0, history_prefix)),
                layout=make_layout((1, copied)),
            ),
            gm_keys[0:1, source_offset : source_offset + copied],
        )
        with vf(mode="simd"):
            mask = rr.update_mask(128, elem_bits=16)[0]
            for chunk in dsl_range(history_prefix // 128, unroll=1):
                rr.vstore(merge_slot, chunk * 128, rr.vload(history, chunk * 128), mask)
            rr.vmem_bar("vst_vld")

    @jit
    def _find_indices(self, sort_key, valid_len, tmp_idx, threshold_out=None):
        with vf(mode="simd"):
            self._find_indices_vf(sort_key, valid_len, tmp_idx, threshold_out)

    @jit
    def _find_indices_vf(self, sort_key, valid_len, tmp_idx, threshold_out=None):
        histogram_low_reg, histogram_high_reg = self._scan_high_histogram_vf(
            sort_key, valid_len
        )
        self._select_from_prefix_hist_vf(
            sort_key,
            valid_len,
            tmp_idx,
            histogram_low_reg,
            histogram_high_reg,
            threshold_out,
        )

    @jit
    def _find_indices_dispatch(
        self, sort_key, valid_len, tmp_idx, cached_hist, hist_row
    ):
        if cached_hist:
            self._find_indices_dispatch_cached(sort_key, valid_len, tmp_idx, hist_row)
        else:
            self._find_indices_dispatch_scanned(sort_key, valid_len, tmp_idx)

    @jit
    def _find_indices_dispatch_cached(self, sort_key, valid_len, tmp_idx, hist_row):
        with vf(mode="simd"):
            full16 = rr.update_mask(128, elem_bits=16)[0]
            histogram_low_reg = rr.vdups(0, dtypes.uint16, mask=full16)
            histogram_high_reg = rr.vdups(0, dtypes.uint16, mask=full16)
            histogram_low_reg = rr.vadd(
                rr.vload(self.hist_slot0, hist_row * 512),
                rr.vload(self.hist_slot1, hist_row * 512),
                mask=full16,
            )
            histogram_high_reg = rr.vadd(
                rr.vload(self.hist_slot0, hist_row * 512 + 256),
                rr.vload(self.hist_slot1, hist_row * 512 + 256),
                mask=full16,
            )
            self._select_from_prefix_hist_vf(
                sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg
            )

    @jit
    def _find_indices_dispatch_scanned(self, sort_key, valid_len, tmp_idx):
        with vf(mode="simd"):
            histogram_low_reg, histogram_high_reg = self._scan_high_histogram_vf(
                sort_key, valid_len
            )
            self._select_from_prefix_hist_vf(
                sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg
            )

    @jit
    def _select_pass(
        self,
        sort_key,
        valid_len,
        history_prefix,
        current_global_base,
        tmp_idx,
        history_idx_in,
        history_idx_out,
        next_history_key,
    ):
        """Run one ASC radix pass over one trunk or history+trunk."""
        self._find_indices(sort_key, valid_len, tmp_idx)
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 128), unroll=1):
                count = self.topk - chunk * 128
                mask16 = rr.update_mask(count, elem_bits=16)[0]
                pos16 = rr.vload(tmp_idx, chunk * 128)
                selected_key = rr.vgather(sort_key, pos16, mask=mask16)
                rr.vstore(next_history_key, chunk * 128, selected_key, mask16)
            rr.update_mask(64, elem_bits=32)[0]
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                pos16 = rr.vload(tmp_idx, chunk * 64)
                pos32 = rr.vunpack(pos16, dtypes.uint32, part="lower")
                is_current = rr.vges(pos32, history_prefix, mask=mask32)
                is_history = rr.vlts(pos32, history_prefix, mask=mask32)
                old_idx = rr.vgather(history_idx_in, pos32, mask=is_history)
                current_idx = rr.vadds(
                    rr.vreinterpret(pos32, dtypes.int32),
                    current_global_base - history_prefix,
                    mask=mask32,
                )
                global_idx = rr.vselect(current_idx, old_idx, cond_mask=is_current)
                rr.vstore(history_idx_out, chunk * 64, global_idx, mask32)
            rr.vmem_bar("vst_vld")

    @jit
    def store_empty_row(
        self, gm_sparse_indices: Tensor, gm_selected_value_bits: Tensor
    ):
        """Store the public empty-TopK representation without scanning GM."""
        idx_write = self.output_idx_stage.next_write()
        val_write = self.output_value_bits_stage.next_write()
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                mask16 = rr.mask_and(
                    rr.update_mask(count, elem_bits=16)[0],
                    rr.update_mask(64, elem_bits=16)[0],
                    exec_mask=rr.update_mask(64, elem_bits=16)[0],
                )
                rr.vstore(
                    idx_write,
                    chunk * 64,
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    mask32,
                )
                rr.vstore(
                    val_write,
                    chunk * 64,
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    mask16,
                )
            rr.vmem_bar("vst_vld")
        mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())
        mem_copy(gm_selected_value_bits, self.output_value_bits_stage.next_read())

    # 有效项不足TopK时全选；LD只写有效项及最小DMA对齐尾部。
    @jit
    def _select_all(
        self,
        gm_sort_key,
        total_tokens,
        output_valid_count,
        gm_sparse_indices,
        gm_selected_value_bits,
        index_base,
        pad_output,
    ):
        if total_tokens > 0:
            aligned = ((total_tokens + 127) // 128) * 128
            merge = self.workspace.merge_key
            mem_copy(
                reinterpret(merge.next_write(), layout=make_layout((1, aligned))),
                gm_sort_key[0:1, 0:aligned],
            )
            values = merge.next_read()
            output_count = dtypes.int64(self.topk)
            if pad_output == 0:
                output_count = (
                    (total_tokens + LD_CANDIDATE_ALIGNMENT - 1)
                    // LD_CANDIDATE_ALIGNMENT
                ) * LD_CANDIDATE_ALIGNMENT
            indices = self.output_idx_stage.next_write()
            bits = self.output_value_bits_stage.next_write()
            with vf(mode="simd"):
                for chunk in dsl_range(((output_count + 63) // 64), unroll=1):
                    count = min(dtypes.int64(64), output_count - chunk * 64)
                    mask32 = rr.update_mask(count, elem_bits=32)[0]
                    mask16 = rr.update_mask(count, elem_bits=16)[0]
                    positions = rr.varange(chunk * 64, dtypes.uint32)
                    out_indices, out_bits = self._ranked_output_vf(
                        rr.vload(values, chunk * 64),
                        positions,
                        chunk,
                        mask16,
                        mask32,
                        index_base,
                        output_valid_count,
                    )
                    rr.vstore(indices, chunk * 64, out_indices, mask32)
                    rr.vstore(bits, chunk * 64, out_bits, mask16)
                rr.vmem_bar("vst_vld")
            mem_copy(
                gm_sparse_indices[0:1, 0:output_count],
                reinterpret(
                    self.output_idx_stage.next_read(),
                    layout=make_layout((1, output_count)),
                ),
            )
            mem_copy(
                gm_selected_value_bits[0:1, 0:output_count],
                reinterpret(
                    self.output_value_bits_stage.next_read(),
                    layout=make_layout((1, output_count)),
                ),
            )
        elif pad_output != 0:
            self.store_empty_row(gm_sparse_indices, gm_selected_value_bits)

    @jit
    def select_row(
        self,
        gm_sort_key: Tensor,
        total_tokens,
        output_valid_count,
        gm_sparse_indices: Tensor,
        gm_selected_value_bits: Tensor,
        index_base,
        need_values=1,
        cached_hist=0,
        hist_row=0,
        pad_output=1,
    ):
        if total_tokens < self.topk:
            self._select_all(
                gm_sort_key,
                total_tokens,
                output_valid_count,
                gm_sparse_indices,
                gm_selected_value_bits,
                index_base,
                pad_output,
            )
        elif (
            need_values == 0
            and total_tokens >= self.topk
            and (total_tokens <= self.trunk_len)
        ):
            merge_key = self.workspace.merge_key
            self._load_merge(
                gm_sort_key,
                self.workspace.history_key,
                merge_key,
                dtypes.int64(0),
                dtypes.int64(0),
                total_tokens,
            )
            merge_read = merge_key.next_read()
            self._find_indices_dispatch(
                merge_read, total_tokens, self.workspace.tmp_idx, cached_hist, hist_row
            )
            out = self.output_idx_stage.next_write()
            tmp = self.workspace.tmp_idx
            with vf(mode="simd"):
                self._emit_indices_only_vf(tmp, out, output_valid_count, index_base)
                rr.vmem_bar("vst_vld")
            mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())
        elif (
            need_values != 0
            and total_tokens >= self.topk
            and (total_tokens <= self.trunk_len)
        ):
            self._select_row_single_trunk(
                gm_sort_key,
                total_tokens,
                output_valid_count,
                gm_sparse_indices,
                gm_selected_value_bits,
                index_base,
                cached_hist,
                hist_row,
            )
        else:
            self._select_row_values(
                gm_sort_key,
                total_tokens,
                output_valid_count,
                gm_sparse_indices,
                gm_selected_value_bits,
                index_base,
            )

    @jit
    def _select_row_single_trunk(
        self,
        gm_sort_key: Tensor,
        total_tokens,
        output_valid_count,
        gm_sparse_indices: Tensor,
        gm_selected_value_bits: Tensor,
        index_base,
        cached_hist=0,
        hist_row=0,
    ):
        """PV-C8 port: single-trunk fast path WITH values.

        When the entire input fits in one configured trunk and
        this is the first (and only) pass, history stays empty: skip its
        zero-init, skip the next_history_key/next_idx round-trip, and gather
        value bits directly from merge_key at the squeeze positions.
        Mathematically identical to _select_row_values for this case because
        history_prefix == 0 makes the position mapping an identity.
        """
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        self._load_merge(
            gm_sort_key,
            self.workspace.history_key,
            merge_key,
            dtypes.int64(0),
            dtypes.int64(0),
            total_tokens,
        )
        merge_read = merge_key.next_read()
        self._find_indices_dispatch(
            merge_read, total_tokens, tmp_idx, cached_hist, hist_row
        )
        out_idx = self.output_idx_stage.next_write()
        out_val = self.output_value_bits_stage.next_write()
        self._emit_single_trunk(
            index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx
        )
        mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())
        mem_copy(gm_selected_value_bits, self.output_value_bits_stage.next_read())

    @jit
    def _select_row_values(
        self,
        gm_sort_key: Tensor,
        total_tokens,
        output_valid_count,
        gm_sparse_indices: Tensor,
        gm_selected_value_bits: Tensor,
        index_base,
    ):
        if output_valid_count > self.topk:
            output_valid_count = self.topk
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        history_key_storage = self.workspace.history_key
        history_key = history_key_storage
        next_history_key = self.workspace.next_history_key
        history_idx_storage = self.workspace.history_idx
        history_idx = history_idx_storage
        next_idx = self.workspace.next_idx
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()
        with vf(mode="simd"):
            init_mask16 = rr.update_mask(128, elem_bits=16)[0]
            init_mask32 = rr.update_mask(64, elem_bits=32)[0]
            zero16 = rr.vdups(0, dtypes.uint16, mask=init_mask16)
            zero32 = rr.vdups(0, dtypes.int32, mask=init_mask32)
            for chunk in dsl_range(ceil_div(self.topk_pad * 2, 128), unroll=1):
                rr.vstore(history_key, chunk * 128, zero16, init_mask16)
            for chunk in dsl_range(ceil_div(self.topk_pad * 2, 64), unroll=1):
                rr.vstore(history_idx, chunk * 64, zero32, init_mask32)
            rr.vmem_bar("vst_vld")
        full_trunk_count = total_tokens // self.trunk_len
        tail_len = total_tokens % self.trunk_len
        for pass_idx in dsl_range(full_trunk_count, unroll=1):
            parity = pass_idx % 2
            history_key = tile_slice(
                history_key_storage, (1, self.topk_pad), (parity, 0)
            )
            next_history_key = tile_slice(
                history_key_storage, (1, self.topk_pad), (1 - parity, 0)
            )
            history_idx = tile_slice(
                history_idx_storage, (1, self.topk_pad), (parity, 0)
            )
            next_idx = tile_slice(
                history_idx_storage, (1, self.topk_pad), (1 - parity, 0)
            )
            trunk_offset = pass_idx * self.trunk_len
            history_prefix = dtypes.int64(0 if pass_idx == 0 else self.topk_pad)
            self._load_merge(
                gm_sort_key,
                history_key,
                merge_key,
                trunk_offset,
                history_prefix,
                self.trunk_len,
            )
            self._select_pass(
                merge_key.next_read(),
                history_prefix + self.trunk_len,
                history_prefix,
                trunk_offset,
                tmp_idx,
                history_idx,
                next_idx,
                next_history_key,
            )
        if tail_len > 0:
            parity = full_trunk_count % 2
            history_key = tile_slice(
                history_key_storage, (1, self.topk_pad), (parity, 0)
            )
            next_history_key = tile_slice(
                history_key_storage, (1, self.topk_pad), (1 - parity, 0)
            )
            history_idx = tile_slice(
                history_idx_storage, (1, self.topk_pad), (parity, 0)
            )
            next_idx = tile_slice(
                history_idx_storage, (1, self.topk_pad), (1 - parity, 0)
            )
            tail_offset = full_trunk_count * self.trunk_len
            history_prefix = dtypes.int64(self.topk_pad)
            if full_trunk_count == 0 and tail_len >= self.topk:
                history_prefix = dtypes.int64(0)
            (tail_len + 255) // 256 * 256
            self._load_merge(
                gm_sort_key,
                history_key,
                merge_key,
                tail_offset,
                history_prefix,
                tail_len,
            )
            self._select_pass(
                merge_key.next_read(),
                history_prefix + tail_len,
                history_prefix,
                tail_offset,
                tmp_idx,
                history_idx,
                next_idx,
                next_history_key,
            )
        final_slot = (full_trunk_count + dtypes.int64(1 if tail_len > 0 else 0)) % 2
        final_idx = tile_slice(history_idx_storage, (1, self.topk_pad), (final_slot, 0))
        history_key = tile_slice(
            history_key_storage, (1, self.topk_pad), (final_slot, 0)
        )
        self._emit_selected_values(
            final_idx,
            history_key,
            index_base,
            out_value_bits,
            output_idx_stage,
            output_valid_count,
        )
        mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())
        mem_copy(gm_selected_value_bits, self.output_value_bits_stage.next_read())

    @jit
    def _emit_single_trunk(
        self, index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx
    ):
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                mask16 = rr.mask_and(
                    rr.update_mask(count, elem_bits=16)[0],
                    rr.update_mask(64, elem_bits=16)[0],
                    exec_mask=rr.update_mask(64, elem_bits=16)[0],
                )
                pos16 = rr.vload(tmp_idx, chunk * 64)
                pos32 = rr.vunpack(pos16, dtypes.uint32, part="lower")
                keys = rr.vgather(merge_read, pos16, mask=mask16)
                indices, value_bits = self._ranked_output_vf(
                    keys, pos32, chunk, mask16, mask32, index_base, output_valid_count
                )
                rr.vstore(out_idx, chunk * 64, indices, mask32)
                rr.vstore(out_val, chunk * 64, value_bits, mask16)
            rr.vmem_bar("vst_vld")

    @jit
    def _emit_selected_values(
        self,
        final_idx,
        history_key,
        index_base,
        out_value_bits,
        output_idx_stage,
        output_valid_count,
    ):
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                mask16 = rr.mask_and(
                    rr.update_mask(count, elem_bits=16)[0],
                    rr.update_mask(64, elem_bits=16)[0],
                    exec_mask=rr.update_mask(64, elem_bits=16)[0],
                )
                indices = rr.vadds(
                    rr.vload(final_idx, chunk * 64), index_base, mask=mask32
                )
                keys = rr.vload(history_key, chunk * 64)
                value_bits = keys
                valid_rank32 = rr.vlts(
                    rr.varange(chunk * 64, dtypes.uint32),
                    output_valid_count,
                    mask=mask32,
                )
                valid_rank16 = rr.vlts(
                    rr.varange(chunk * 64, dtypes.uint16),
                    output_valid_count,
                    mask=mask16,
                )
                indices = rr.vselect(
                    indices,
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    cond_mask=valid_rank32,
                )
                value_bits = rr.vselect(
                    value_bits,
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    cond_mask=valid_rank16,
                )
                rr.vstore(output_idx_stage, chunk * 64, indices, mask32)
                rr.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            rr.vmem_bar("vst_vld")


class LdTopKSelector(QliRawTopKSelector):
    def __init__(self, topk, workspace, splits):
        self.ub_pool = workspace.ub_pool
        super().__init__(topk, workspace)
        self._init_ld_buffers(splits)

    @jit
    def merge_ld(
        self,
        partial_indices,
        partial_bits,
        gm_sparse_indices,
        gm_selected_value_bits,
        valid_length,
        output_offset=0,
        preloaded=False,
        need_values=1,
        emit_gm=1,
    ):
        trunk_read, ld_idx_read, ld_bits_read = self._prepare_ld_merge(
            partial_indices, partial_bits, valid_length, preloaded
        )
        self.output_idx_stage.next_write()
        self.output_value_bits_stage.next_write()
        dtypes.int32(self.topk)
        if need_values != 0:
            self._emit_ld_values(
                trunk_read,
                ld_idx_read,
                ld_bits_read,
                output_offset,
                gm_sparse_indices,
                gm_selected_value_bits,
                emit_gm,
            )
        else:
            self._emit_ld_indices(
                trunk_read, ld_idx_read, output_offset, gm_sparse_indices, emit_gm
            )

    @jit
    def _emit_ld_indices(
        self, current_trunk, ld_indices, output_offset, gm_sparse_indices, emit_gm=1
    ):
        output_idx_stage = self.output_idx_stage.next_write()
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                count = self.topk - chunk * 64
                mask32 = rr.update_mask(count, elem_bits=32)[0]
                mask16 = rr.mask_and(
                    rr.update_mask(count, elem_bits=16)[0],
                    rr.update_mask(64, elem_bits=16)[0],
                    exec_mask=rr.update_mask(64, elem_bits=16)[0],
                )
                positions16 = rr.vload(self.workspace.tmp_idx, chunk * 64)
                positions32 = rr.vunpack(positions16, dtypes.uint32, part="lower")
                indices = rr.vgather(ld_indices, positions32, mask=mask32)
                keys = rr.vgather(current_trunk, positions16, mask=mask16)
                valid16 = rr.vselect(
                    rr.vdups(1, dtypes.uint16, mask=mask16),
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    cond_mask=rr.vges(keys, 1, mask=mask16),
                )
                valid32 = rr.vunpack(valid16, dtypes.uint32, part="lower")
                indices = rr.vselect(
                    rr.vadds(indices, output_offset, mask=mask32),
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    cond_mask=rr.veqs(valid32, 1, mask=mask32),
                )
                rr.vstore(output_idx_stage, chunk * 64, indices, mask32)
            rr.vmem_bar("vst_vld")
        if emit_gm != 0:
            mem_copy(gm_sparse_indices, self.output_idx_stage.next_read())


class LdMergeStage:
    def __init__(
        self,
        topk,
        splits,
        mask_mode=0,
        enable_dcp=False,
        cp_world=1,
        cp_rank=0,
        cp_stride=1,
        has_seqused_q=False,
    ):
        self.topk = topk
        self.length = topk * splits
        self.mask_mode = int(mask_mode)
        self.enable_dcp = bool(enable_dcp)
        self.cp_world = cp_world
        self.cp_rank = cp_rank
        self.cp_stride = cp_stride
        self.has_seqused_q = has_seqused_q
        self.workspace = QliRawTopKWorkspace(self.length, topk, merge_only=True)
        self.selector = LdTopKSelector(topk, self.workspace, splits)

    # 按真实分片边界和逐Q可见长度拼接候选，缓冲满后保留TopK历史。
    @jit
    def _merge_unpadded(
        self,
        partial_indices,
        partial_bits,
        indices,
        bits,
        metadata,
        fd,
        row,
        batch_idx,
        m,
        workspace_begin,
        part_count,
        query_tile_rows,
        cu_seqlens_q,
        seqused_q,
        seqused_k,
        causal_ends,
        output_offset,
        need_values,
    ):
        begin = dtypes.int64(cu_seqlens_q[batch_idx])
        used_q = dtypes.int64(cu_seqlens_q[batch_idx + 1]) - begin
        if self.has_seqused_q:
            used_q = dtypes.int64(seqused_q[batch_idx])
        length = dtypes.int64(seqused_k[batch_idx])
        visible = length
        if self.mask_mode == 3:
            query_row = dtypes.int64(metadata[fd, 2]) * query_tile_rows + m
            if self.enable_dcp:
                visible = dtypes.int64(
                    _cp_visible_k(
                        length,
                        used_q,
                        query_row,
                        causal_ends[batch_idx],
                        self.cp_world,
                        self.cp_rank,
                        self.cp_stride,
                    )
                )
            else:
                visible = max(
                    dtypes.int64(0), min(length, length - used_q + query_row + 1)
                )
        first_core = dtypes.int64(metadata[fd, LD_FIRST_CORE_FIELD]) - 1
        idx_write = self.selector.ld_indices.next_write()
        bits_write = self.selector.ld_bits.next_write()
        # 空候选或总数不足TopK时，最终槽也必须具有确定的无效标记。
        with vf(mode="simd"):
            for chunk in dsl_range(ceil_div(self.topk, 64), unroll=1):
                n = min(dtypes.int64(64), self.topk - chunk * 64)
                mask32 = rr.update_mask(n, elem_bits=32)[0]
                mask16 = rr.update_mask(n, elem_bits=16)[0]
                rr.vstore(
                    idx_write,
                    chunk * 64,
                    rr.vdups(-1, dtypes.int32, mask=mask32),
                    mask32,
                )
                rr.vstore(
                    bits_write,
                    chunk * 64,
                    rr.vdups(0, dtypes.uint16, mask=mask16),
                    mask16,
                )
            rr.vmem_bar("vst_vld")
        vec_sync_notify(PIPE.V, PIPE.MTE2, 7)
        vec_sync_wait(PIPE.V, PIPE.MTE2, 7)
        filled = dtypes.int64(0)
        previous = dtypes.int64(0)
        for part in dsl_range(part_count, unroll=1):
            boundary = visible
            if part + 1 < part_count:
                boundary = min(
                    visible, dtypes.int64(metadata[first_core + part, 6]) * TILE_N
                )
            count = min(
                dtypes.int64(self.topk), max(dtypes.int64(0), boundary - previous)
            )
            previous = boundary
            aligned = (
                (count + LD_CANDIDATE_ALIGNMENT - 1) // LD_CANDIDATE_ALIGNMENT
            ) * LD_CANDIDATE_ALIGNMENT
            if aligned > 0:
                if filled + aligned > self.length:
                    self.selector.merge_ld(
                        partial_indices,
                        partial_bits,
                        tile_slice(indices, (1, self.topk), (row, 0)),
                        tile_slice(bits, (1, self.topk), (row, 0)),
                        max(dtypes.int64(self.topk), filled),
                        0,
                        True,
                        1,
                        0,
                    )
                    idx_write = self.selector.ld_indices.next_write()
                    bits_write = self.selector.ld_bits.next_write()
                    mem_copy(
                        reinterpret(idx_write, layout=make_layout((1, self.topk))),
                        self.selector.output_idx_stage.next_read(),
                    )
                    mem_copy(
                        reinterpret(bits_write, layout=make_layout((1, self.topk))),
                        self.selector.output_value_bits_stage.next_read(),
                    )
                    filled = dtypes.int64(self.topk)
                source_row = (workspace_begin + part) * query_tile_rows + m
                mem_copy(
                    reinterpret(
                        _offset_view(idx_write, (0, filled)),
                        layout=make_layout((1, aligned)),
                    ),
                    partial_indices[source_row : source_row + 1, 0:aligned],
                )
                mem_copy(
                    reinterpret(
                        _offset_view(bits_write, (0, filled)),
                        layout=make_layout((1, aligned)),
                    ),
                    partial_bits[source_row : source_row + 1, 0:aligned],
                )
                filled += aligned
        self.selector.merge_ld(
            partial_indices,
            partial_bits,
            tile_slice(indices, (1, self.topk), (row, 0)),
            tile_slice(bits, (1, self.topk), (row, 0)),
            max(dtypes.int64(self.topk), filled),
            output_offset,
            True,
            need_values,
            1,
        )

    @jit
    def __call__(
        self,
        partial_indices: Tensor,
        partial_bits: Tensor,
        indices: Tensor,
        bits: Tensor,
        metadata: Tensor,
        rows,
        cu_seqlens_q: Tensor,
        seqused_q: Tensor,
        seqused_k: Tensor,
        causal_ends: Tensor,
        query_tile_rows,
        has_cu,
        output_offset_address=0,
        need_values=1,
    ):
        fd = dtypes.int64(LD_RECORD_START + get_block_idx() * 2 + get_subblock_id())
        if metadata[fd, 0] != 0:
            batch_idx = dtypes.int64(metadata[fd, 1])
            begin = dtypes.int64(0)
            if has_cu:
                begin = dtypes.int64(cu_seqlens_q[batch_idx])
            row_base = begin + dtypes.int64(metadata[fd, 2]) * query_tile_rows
            workspace_begin = dtypes.int64(metadata[fd, 3])
            part_count = dtypes.int64(metadata[fd, 4])
            m_begin = dtypes.int64(metadata[fd, 5])
            m_end = m_begin + dtypes.int64(metadata[fd, 6])
            for m in dsl_range(m_begin, m_end, unroll=1):
                row = row_base + m
                output_offset = dtypes.int32(0)
                if output_offset_address != 0:
                    offsets = make_tensor(
                        make_pointer(
                            dtypes.int32, dtypes.int64(output_offset_address), MemLoc.GM
                        ),
                        make_layout((rows, 1), stride=(1, 1)),
                    )
                    output_offset = offsets[row, 0]
                if (metadata[fd, 0] // LD_UNPADDED) % 2 != 0:
                    self._merge_unpadded(
                        partial_indices,
                        partial_bits,
                        indices,
                        bits,
                        metadata,
                        fd,
                        row,
                        batch_idx,
                        m,
                        workspace_begin,
                        part_count,
                        query_tile_rows,
                        cu_seqlens_q,
                        seqused_q,
                        seqused_k,
                        causal_ends,
                        output_offset,
                        need_values,
                    )
                else:
                    for first in dsl_range(
                        0, part_count, self.length // self.topk - 1, unroll=1
                    ):
                        count = min(part_count - first, self.length // self.topk - 1)
                        carry = dtypes.int64(1 if first > 0 else 0)
                        ld_idx_write = self.selector.ld_indices.next_write()
                        ld_bits_write = self.selector.ld_bits.next_write()
                        if first > 0:
                            mem_copy(
                                reinterpret(
                                    ld_idx_write, layout=make_layout((1, self.topk))
                                ),
                                self.selector.output_idx_stage.next_read(),
                            )
                            mem_copy(
                                reinterpret(
                                    ld_bits_write, layout=make_layout((1, self.topk))
                                ),
                                self.selector.output_value_bits_stage.next_read(),
                            )
                        for part in dsl_range(0, count, unroll=1):
                            source_row = (
                                workspace_begin + first + part
                            ) * query_tile_rows + m
                            if const_expr(self.topk % 16 != 0):
                                for element in dsl_range(self.topk, unroll=1):
                                    destination = (part + carry) * self.topk + element
                                    ld_idx_write[0, destination] = partial_indices[
                                        source_row, element
                                    ]
                                    ld_bits_write[0, destination] = partial_bits[
                                        source_row, element
                                    ]
                            else:
                                mem_copy(
                                    tile_slice(
                                        ld_idx_write, (1, self.topk), (0, part + carry)
                                    ),
                                    tile_slice(
                                        partial_indices, (1, self.topk), (source_row, 0)
                                    ),
                                )
                                mem_copy(
                                    tile_slice(
                                        ld_bits_write, (1, self.topk), (0, part + carry)
                                    ),
                                    tile_slice(
                                        partial_bits, (1, self.topk), (source_row, 0)
                                    ),
                                )
                        offset = dtypes.int32(
                            output_offset if first + count == part_count else 0
                        )
                        self.selector.merge_ld(
                            partial_indices,
                            partial_bits,
                            tile_slice(indices, (1, self.topk), (row, 0)),
                            tile_slice(bits, (1, self.topk), (row, 0)),
                            (count + carry) * self.topk,
                            offset,
                            True,
                            dtypes.int64(
                                need_values if first + count == part_count else 1
                            ),
                            dtypes.int64(1 if first + count == part_count else 0),
                        )


class QliCube:
    """按有效Q子组统一分块，共享四级K预取。"""

    def __init__(self, pa_block_size, n1, query_rows):
        self.key_tile_columns = 256
        self.n1 = int(n1)
        self.tile_m = int(n1) * int(query_rows)
        self.pa_block_size = int(pa_block_size)
        self.copy_rows = gcd(256, self.pa_block_size)
        self.k_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e4m3fn,
            make_layout((256, LOGICAL_D)),
            depth=3,
            data_format="nz",
        )
        self.k_scale_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e8m0,
            make_layout((4, 256)),
            depth=3,
            data_format="nz",
        )
        self.pair_query_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e4m3fn,
            make_layout((self.tile_m, LOGICAL_D)),
            depth=1,
            data_format="nz",
        )
        self.pair_query_scale_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.float8_e8m0,
            make_layout((4, self.tile_m)),
            depth=1,
            data_format="nz",
        )
        self.query_l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.float8_e4m3fn,
            make_layout((self.tile_m, LOGICAL_D)),
            depth=2,
        )
        self.key_l0b = RingBuffer(
            MemLoc.L0B, dtypes.float8_e4m3fn, make_layout((128, LOGICAL_D)), depth=2
        )
        self.l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.tile_m, 128)), depth=2
        )
        self.scale_a = None
        self.scale_b = None

    # Q组整体加载，M维不再按query对拆分。
    @jit
    def load_query(self, query, query_scale, query_token_start, task_span_count):
        qw = self.pair_query_l1.next_write()
        sw = self.pair_query_scale_l1.next_write()
        # 完整 Q 组连续搬运；尾组继续按原映射补齐有效行。
        if task_span_count == self.tile_m // 32:
            source = dtypes.int64(query_token_start) * 32
            mem_copy(qw, query[source : source + self.tile_m, None])
            mem_copy(
                sw.permute(1, 0),
                tile_slice(
                    _offset_view(query_scale, (source, 0, 0)),
                    (self.tile_m, 2, 2),
                    (0, 0, 0),
                ).flatten(1, 2),
                options=self.scale_a,
            )
        else:
            for row in range_constexpr(self.tile_m // 32):
                source = (
                    dtypes.int64(query_token_start)
                    + min(
                        (row // (self.tile_m // 64)) * ((task_span_count + 1) // 2)
                        + row % (self.tile_m // 64),
                        task_span_count - 1,
                    )
                ) * 32
                mem_copy(
                    tile_slice(qw, (32, LOGICAL_D), (row, 0)),
                    query[source : source + 32, None],
                )
                mem_copy(
                    tile_slice(sw, (4, 32), (0, row)).permute(1, 0),
                    tile_slice(
                        _offset_view(query_scale, (source, 0, 0)), (32, 2, 2), (0, 0, 0)
                    ).flatten(1, 2),
                    options=self.scale_a,
                )
        self.pair_query_l1.next_read()
        self.pair_query_scale_l1.next_read().permute(1, 0)

    @jit
    def prefetch_key(
        self,
        key,
        key_scale,
        block_table,
        batch_idx,
        actual_s2,
        key_stride0,
        key_dequant_scale_stride0,
        token_tile,
    ):
        key_write = self.k_l1.next_write()
        scale_write = self.k_scale_l1.next_write()
        for piece in range(self.key_tile_columns // self.copy_rows):
            logical_row = token_tile * TILE_N + piece * self.copy_rows
            safe_row = logical_row
            if logical_row >= dtypes.int64(actual_s2):
                safe_row = 0
            logical_page = safe_row // self.pa_block_size
            page_offset = safe_row % self.pa_block_size
            physical_page = logical_page
            physical_page = dtypes.int64(block_table[batch_idx, logical_page])
            source_row = (
                physical_page * (key_stride0 // KEY_STORAGE_ROW_ELEMENTS) + page_offset
            )
            scale_row = (
                physical_page
                * (key_dequant_scale_stride0 // KEY_SCALE_STORAGE_ROW_ELEMENTS)
                + page_offset
            )
            mem_copy(
                tile_slice(key_write, (self.copy_rows, LOGICAL_D), (piece, 0)),
                key[source_row : source_row + self.copy_rows, None],
                options=copy_options(l2_cache_ctl=(4 if self.tile_m == 128 else 0)),
            )
            mem_copy(
                tile_slice(scale_write, (4, self.copy_rows), (0, piece)),
                key_scale[scale_row : scale_row + self.copy_rows, None, None]
                .flatten(1, 2)
                .permute(1, 0),
                options=copy_options(
                    self.scale_b, l2_cache_ctl=(4 if self.tile_m == 128 else 0)
                ),
            )

    # K在L1保留256列，按128列交替装入L0B双缓冲。
    @jit
    def load_key(self):
        return self.k_l1.next_read(), self.k_scale_l1.next_read()

    @jit
    def compute_half(self, qk_handoff, key_read, scale_read, half, m):
        mem_copy(
            reinterpret(
                self.query_l0a.next_write(), layout=make_layout((m, LOGICAL_D))
            ),
            tile_slice(self.pair_query_l1.next_read(), (m, LOGICAL_D), (0, 0)),
            options=copy_options(
                mx_scale=tile_slice(
                    self.pair_query_scale_l1.next_read().permute(1, 0), (m, 4), (0, 0)
                )
            ),
        )
        mem_copy(
            self.key_l0b.next_write(),
            tile_slice(key_read, (128, LOGICAL_D), (half, 0)),
            options=copy_options(mx_scale=tile_slice(scale_read, (4, 128), (0, half))),
        )
        dsl_matmul(
            reinterpret(
                self.l0c.next_write(), layout=make_layout((m, 128)), data_format="nz"
            ),
            reinterpret(self.query_l0a.next_read(), layout=make_layout((m, LOGICAL_D))),
            self.key_l0b.next_read(),
            init=True,
            mx_mode=True,
        )
        src = reinterpret(
            self.l0c.next_read(), layout=make_layout((m, 128)), data_format="nz"
        )
        mem_copy(
            reinterpret(qk_handoff, layout=make_layout((m // 2, 128))),
            src.partition(dim=0),
        )


class QliVector:
    """保存每个 AIV 的权重和分数键；M128/M256 每个 AIV 最多处理 2/4 行 Q。"""

    def __init__(self, subblock_idx, n1, query_rows, weight_addr):
        self.ub_pool = _UbPool(weight_addr)
        self.n1 = int(n1)
        self.vec_rows = int(query_rows) // 2
        self.subblock_idx = subblock_idx
        self.weight_ub = _ub_ring_buffer(
            self.ub_pool,
            (self.vec_rows, self.n1),
            dtypes.float32,
            depth=1,
            addr=weight_addr,
        )
        self.weight_cache = _ub_buffer(
            self.ub_pool, (self.vec_rows, 64), dtypes.float32
        )
        self.key_ub = _ub_ring_buffer(
            self.ub_pool, (self.vec_rows, QK_COLUMNS), dtypes.uint16, depth=2
        )

    # AIV各自覆盖ceil(span/2)条Q，奇数尾部不读越界weight。
    @jit
    def load_weights(self, weights, public_row_base, task_span_count):
        step = (task_span_count + 1) // 2
        first = dtypes.int32(self.subblock_idx) * step
        count = max(1, min(step, task_span_count - first))
        weight_row = dtypes.int64(public_row_base) + min(first, task_span_count - 1)
        mem_copy(
            self.weight_ub.next_write(),
            weights[weight_row : weight_row + dtypes.int64(count), None],
        )
        weight_read = self.weight_ub.next_read()
        with vf(mode="simd"):
            mask32 = rr.update_mask(self.n1, elem_bits=32)[0]
            for row in range_constexpr(self.vec_rows):
                if row < count:
                    rr.vstore(
                        self.weight_cache,
                        row * 64,
                        rr.vload(weight_read, row * self.n1),
                        mask32,
                    )
            rr.vmem_bar("vst_vld")


class QliFusedKernel:
    def __init__(
        self,
        topk,
        mask_mode,
        pa_block_size,
        n1,
        query_rows,
        metadata,
        output_offset_address,
        return_values,
        enable_dcp=False,
        cp_world=1,
        cp_rank=0,
        cp_stride=1,
        has_seqused_q=False,
    ):
        self.has_seqused_q = has_seqused_q
        self.enable_dcp = bool(enable_dcp)
        self.cp_world = cp_world
        self.cp_rank = cp_rank
        self.cp_stride = cp_stride
        self.ub_pool = _UbPool()
        self.output_offset_address = output_offset_address
        self.metadata = metadata
        self.return_values = return_values
        self.n1 = int(n1)
        self.query_rows = int(query_rows)
        self.vec_rows = int(query_rows) // 2
        self.tile_m = int(n1) * int(query_rows)
        self.topk_count = int(topk)
        self.mask_mode = int(mask_mode)
        self.has_causal_end = self.enable_dcp and self.mask_mode == 3
        self.qk_slot0 = _ub_buffer(self.ub_pool, QK_SLOT_SHAPE, dtypes.float32, addr=0)
        self.qk_slot1 = _ub_buffer(
            self.ub_pool, QK_SLOT_SHAPE, dtypes.float32, addr=QK_SLOT_BYTES
        )
        self.cube = QliCube(pa_block_size, n1, query_rows)
        self.topk_workspace = QliRawTopKWorkspace(
            STREAM_TOPK_TRUNK_LEN,
            self.topk_count,
            live_histogram=(
                HISTOGRAM_UB_OFFSET,
                HISTOGRAM_UB_OFFSET + self.query_rows * QK_ROW_BYTES,
            ),
        )
        self.topk = QliRawTopKSelector(self.topk_count, self.topk_workspace)
        self.vector = QliVector(get_subblock_id(), n1, query_rows, VECTOR_UB_OFFSET)
        self.hist_slot0 = _ub_buffer(
            self.ub_pool,
            (self.vec_rows * 2, 128),
            dtypes.uint16,
            stride=(256, 1),
            addr=HISTOGRAM_UB_OFFSET,
        )
        self.hist_slot1 = _ub_buffer(
            self.ub_pool,
            (self.vec_rows * 2, 128),
            dtypes.uint16,
            stride=(256, 1),
            addr=HISTOGRAM_UB_OFFSET + HISTOGRAM_SLOT_OFFSET,
        )
        self.topk.hist_slot0 = self.hist_slot0
        self.topk.hist_slot1 = self.hist_slot1

    @jit
    def _compute_half(
        self,
        qk,
        key_read,
        scale_read,
        key_write,
        half,
        token_offset,
        workspace_offset,
        visible0,
        visible1,
        visible2,
        visible3,
        actual_s2,
        stream_hist,
        flag,
    ):
        cube_sync_intra_wait(PIPE.FIXPIPE, flag)
        cube_sync_intra_wait(PIPE.FIXPIPE, flag + 16)
        self.cube.compute_half(qk, key_read, scale_read, half, self.tile_m)
        cube_sync_intra_arrive(PIPE.FIXPIPE, flag)
        cube_sync_intra_arrive(PIPE.FIXPIPE, flag + 16)
        vec_sync_intra_wait(PIPE.V, flag)
        with vf(mode="simd"):
            mask32 = rr.update_mask(64, elem_bits=32)[0]
            mask16 = rr.update_mask(128, elem_bits=16)[0]
            w0 = rr.vload(self.vector.weight_cache, 0)
            a00 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            a01 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            w1 = rr.vload(self.vector.weight_cache, 64)
            a10 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            a11 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            w2 = rr.vload(self.vector.weight_cache, 128)
            a20 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            a21 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            w3 = rr.vload(self.vector.weight_cache, 192)
            a30 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            a31 = rr.vdups(0.0, dtypes.float32, mask=mask32)
            # 原位累加避免 VMADD 为保存累加寄存器插入 VMOV。
            for head in dsl_range(32, unroll=1):
                weight0 = rr.vgather_reg(w0, rr.vdups(head, dtypes.uint32, mask=mask32))
                a00 = rr.vmula(
                    a00,
                    rr.vmaxs(rr.vload(qk, (0 + head) * 128 + 0), 0.0, mask=mask32),
                    weight0,
                    mask=mask32,
                )
                a01 = rr.vmula(
                    a01,
                    rr.vmaxs(rr.vload(qk, (0 + head) * 128 + 64), 0.0, mask=mask32),
                    weight0,
                    mask=mask32,
                )
                weight1 = rr.vgather_reg(w1, rr.vdups(head, dtypes.uint32, mask=mask32))
                a10 = rr.vmula(
                    a10,
                    rr.vmaxs(rr.vload(qk, (32 + head) * 128 + 0), 0.0, mask=mask32),
                    weight1,
                    mask=mask32,
                )
                a11 = rr.vmula(
                    a11,
                    rr.vmaxs(rr.vload(qk, (32 + head) * 128 + 64), 0.0, mask=mask32),
                    weight1,
                    mask=mask32,
                )
                if const_expr(self.vec_rows == 4):
                    weight2 = rr.vgather_reg(
                        w2, rr.vdups(head, dtypes.uint32, mask=mask32)
                    )
                    a20 = rr.vmula(
                        a20,
                        rr.vmaxs(rr.vload(qk, (64 + head) * 128 + 0), 0.0, mask=mask32),
                        weight2,
                        mask=mask32,
                    )
                    a21 = rr.vmula(
                        a21,
                        rr.vmaxs(
                            rr.vload(qk, (64 + head) * 128 + 64), 0.0, mask=mask32
                        ),
                        weight2,
                        mask=mask32,
                    )
                if const_expr(self.vec_rows == 4):
                    weight3 = rr.vgather_reg(
                        w3, rr.vdups(head, dtypes.uint32, mask=mask32)
                    )
                    a30 = rr.vmula(
                        a30,
                        rr.vmaxs(rr.vload(qk, (96 + head) * 128 + 0), 0.0, mask=mask32),
                        weight3,
                        mask=mask32,
                    )
                    a31 = rr.vmula(
                        a31,
                        rr.vmaxs(
                            rr.vload(qk, (96 + head) * 128 + 64), 0.0, mask=mask32
                        ),
                        weight3,
                        mask=mask32,
                    )
            score0 = _fp32_pair_to_bf16(a00, a01, mask32)
            score1 = _fp32_pair_to_bf16(a10, a11, mask32)
            score2 = _fp32_pair_to_bf16(a20, a21, mask32)
            score3 = _fp32_pair_to_bf16(a30, a31, mask32)
            for row in range_constexpr(self.vec_rows):
                if const_expr(self.vec_rows == 4):
                    score = rr.vadds(
                        (score0, score1, score2, score3)[row], 0.0, mask=mask16
                    )
                else:
                    score = rr.vadds((score0, score1)[row], 0.0, mask=mask16)
                bits = _encode_bf16_sort_key(score, mask16)
                rr.vstore(key_write, row * TILE_N, bits, mask16)
                if stream_hist:
                    zero = rr.vdups(0, dtypes.uint16, mask=mask16)
                    reset = rr.veqs(
                        rr.vdups(
                            dtypes.int32(workspace_offset == 0),
                            dtypes.uint16,
                            mask=mask16,
                        ),
                        1,
                        mask=mask16,
                    )
                    lo = rr.vselect(
                        zero, rr.vload(self.hist_slot0, row * 512), cond_mask=reset
                    )
                    hi = rr.vselect(
                        zero,
                        rr.vload(self.hist_slot0, row * 512 + 256),
                        cond_mask=reset,
                    )
                    valid = actual_s2
                    if self.mask_mode == 3:
                        valid = max(
                            0,
                            min(
                                actual_s2, (visible0, visible1, visible2, visible3)[row]
                            ),
                        )
                    valid = max(0, min(128, valid - token_offset))
                    hm = rr.update_mask(valid, elem_bits=8)[0]
                    hb = rr.vpack(
                        rr.vshr(bits, 8, mask=mask16), dtypes.uint8, part="lower"
                    )
                    lo = rr.vhistogram_accumulate(lo, hb, mask=hm, bin=0)
                    hi = rr.vhistogram_accumulate(hi, hb, mask=hm, bin=1)
                    rr.vstore(self.hist_slot0, row * 512, lo, mask16)
                    rr.vstore(self.hist_slot0, row * 512 + 256, hi, mask16)
            rr.vmem_bar("vst_vld")
        vec_sync_intra_arrive(PIPE.V, flag)

    @jit
    def _compute_nonempty_task(
        self,
        query: Tensor,
        key: Tensor,
        weights: Tensor,
        query_scale: Tensor,
        key_scale: Tensor,
        key_stride0,
        key_dequant_scale_stride0,
        block_table: Tensor,
        key_out: Tensor,
        sparse_indices: Tensor,
        sparse_value_bits: Tensor,
        batch_idx,
        public_row_base,
        query_offset,
        task_span_count,
        task_active_count,
        used_q,
        actual_s2,
        causal_end,
        workspace_task_idx,
        tokens,
        tile_begin,
        tile_end,
        row_ld,
        previous_phase,
        unpadded_candidates,
    ):
        vector_row_step = dtypes.int32((task_span_count + 1) // 2)
        vector_query = query_offset + dtypes.int32(get_subblock_id()) * vector_row_step
        visible0 = actual_s2
        visible1 = actual_s2
        visible2 = actual_s2
        visible3 = actual_s2
        if self.mask_mode == 3:
            visible0 = self._visible(actual_s2, used_q, vector_query, causal_end)
            visible1 = self._visible(actual_s2, used_q, vector_query + 1, causal_end)
            visible2 = self._visible(actual_s2, used_q, vector_query + 2, causal_end)
            visible3 = self._visible(actual_s2, used_q, vector_query + 3, causal_end)
        task_need_values = dtypes.int64(1 if row_ld != 0 else self.return_values)
        tokens = (tile_end - tile_begin) * TILE_N
        stream_hist = dtypes.int32(0)
        if previous_phase >= 0:  # FP32 QK与TopK临时区复用，同block阶段切换必须排空。
            cube_sync_all()
            cube_sync_intra_arrive(PIPE.FIXPIPE, 14)
            cube_sync_intra_arrive(PIPE.FIXPIPE, 30)
            vec_sync_intra_wait(PIPE.MTE3, 14)
            vec_sync_all()
            vec_sync_intra_arrive(PIPE.MTE3, 14)
            cube_sync_intra_wait(PIPE.FIXPIPE, 14)
            cube_sync_intra_wait(PIPE.FIXPIPE, 30)
        vec_sync_all()
        self.cube.load_query(query, query_scale, public_row_base, task_span_count)
        self.vector.load_weights(weights, public_row_base, task_span_count)
        if const_expr(self.topk_count <= TILE_N):
            with vf(mode="simd"):
                zero_mask16 = rr.update_mask(128, elem_bits=16)[0]
                zero_hist16 = rr.vdups(0, dtypes.uint16, mask=zero_mask16)
                for hist_row in range_constexpr(self.vector.vec_rows * 2):
                    rr.vstore(self.hist_slot0, hist_row * 256, zero_hist16, zero_mask16)
                    rr.vstore(self.hist_slot1, hist_row * 256, zero_hist16, zero_mask16)
                rr.vmem_bar("vst_vld")
        tokens = (tile_end - tile_begin) * TILE_N
        stream_hist = dtypes.int32(0)
        stream_hist = dtypes.int32(
            tokens >= self.topk_count and tokens <= self.topk_workspace.max_trunk_len
        )
        if stream_hist:
            with vf(mode="simd"):
                mask16 = rr.update_mask(128, elem_bits=16)[0]
                zero16 = rr.vdups(0, dtypes.uint16, mask=mask16)
                for row in range_constexpr(self.vec_rows):
                    rr.vstore(self.hist_slot1, row * 512, zero16, mask16)
                    rr.vstore(self.hist_slot1, row * 512 + 256, zero16, mask16)
                rr.vmem_bar("vst_vld")
        vec_sync_intra_arrive(PIPE.V, 8)
        vec_sync_intra_arrive(PIPE.V, 9)
        pair_begin = tile_begin // 2
        pair_end = (tile_end + 1) // 2
        for preload in dsl_range(pair_begin, min(pair_end, pair_begin + 2), unroll=1):
            self.cube.prefetch_key(
                key,
                key_scale,
                block_table,
                batch_idx,
                actual_s2,
                key_stride0,
                key_dequant_scale_stride0,
                preload * 2,
            )
        for pair in dsl_range(pair_begin, pair_end, unroll=1):
            if pair + 2 < pair_end:
                self.cube.prefetch_key(
                    key,
                    key_scale,
                    block_table,
                    batch_idx,
                    actual_s2,
                    key_stride0,
                    key_dequant_scale_stride0,
                    (pair + 2) * 2,
                )
            key_read, scale_read = self.cube.load_key()
            for half in range_constexpr(2):
                token_tile = pair * 2 + half
                if token_tile >= tile_begin and token_tile < tile_end:
                    key_write = self.vector.key_ub.next_write()
                    if (token_tile - tile_begin) % 2 == 0:
                        self._compute_half(
                            self.qk_slot0,
                            key_read,
                            scale_read,
                            key_write,
                            half,
                            token_tile * TILE_N,
                            (token_tile - tile_begin) * TILE_N,
                            visible0,
                            visible1,
                            visible2,
                            visible3,
                            actual_s2,
                            stream_hist,
                            8,
                        )
                    else:
                        self._compute_half(
                            self.qk_slot1,
                            key_read,
                            scale_read,
                            key_write,
                            half,
                            token_tile * TILE_N,
                            (token_tile - tile_begin) * TILE_N,
                            visible0,
                            visible1,
                            visible2,
                            visible3,
                            actual_s2,
                            stream_hist,
                            9,
                        )
                    rows_to_store = max(
                        0,
                        min(
                            vector_row_step,
                            task_span_count
                            - dtypes.int32(get_subblock_id()) * vector_row_step,
                        ),
                    )
                    workspace_row = (
                        workspace_task_idx * self.query_rows
                        + dtypes.int32(get_subblock_id()) * vector_row_step
                    )
                    scored_key = self.vector.key_ub.next_read()
                    mem_copy(
                        tile_slice(
                            _offset_view(
                                key_out,
                                (workspace_row, (token_tile - tile_begin) * TILE_N),
                            ),
                            (self.vec_rows, TILE_N),
                            (0, 0),
                        ),
                        reinterpret(
                            scored_key,
                            layout=make_layout(
                                (dtypes.int64(rows_to_store), TILE_N),
                                stride=(TILE_N, 1),
                            ),
                        ),
                    )
        cube_sync_intra_wait(PIPE.FIXPIPE, 8)
        cube_sync_intra_wait(PIPE.FIXPIPE, 24)
        cube_sync_intra_wait(PIPE.FIXPIPE, 9)
        cube_sync_intra_wait(PIPE.FIXPIPE, 25)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 0)
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 0)
        topk_rows = vector_row_step
        for row_in_subblock in dsl_range(topk_rows, unroll=1):
            local_row = dtypes.int32(
                get_subblock_id() * vector_row_step + row_in_subblock
            )
            public_row = dtypes.int64(public_row_base) + dtypes.int64(local_row)
            workspace_row = workspace_task_idx * self.query_rows + local_row
            valid_s2 = actual_s2
            if self.mask_mode == 3:
                query_in_batch = query_offset + local_row
                valid_s2 = self._visible(actual_s2, used_q, query_in_batch, causal_end)
                if valid_s2 < 0:
                    valid_s2 = 0
                if valid_s2 > actual_s2:
                    valid_s2 = actual_s2
            if local_row >= task_active_count:
                valid_s2 = 0
            valid_s2 = valid_s2 - dtypes.int32(tile_begin * TILE_N)
            if valid_s2 < 0:
                valid_s2 = dtypes.int32(0)
            if valid_s2 > dtypes.int32(tokens):
                valid_s2 = dtypes.int32(tokens)
            if local_row < task_span_count:
                output_offset = dtypes.int32(0)
                if self.output_offset_address != 0 and row_ld == 0:
                    offsets = make_tensor(
                        make_pointer(
                            dtypes.int32,
                            dtypes.int64(self.output_offset_address),
                            MemLoc.GM,
                        ),
                        make_layout((weights.shape[0], 1), stride=(1, 1)),
                    )
                    output_offset = offsets[public_row, 0]
                self.topk.select_row(
                    _offset_view(key_out, (workspace_row, 0)),
                    dtypes.int64(valid_s2),
                    valid_s2,
                    tile_slice(
                        sparse_indices,
                        (1, self.topk_count),
                        (dtypes.int64(local_row), 0),
                    ),
                    tile_slice(
                        sparse_value_bits,
                        (1, self.topk_count),
                        (dtypes.int64(local_row), 0),
                    ),
                    dtypes.int32(tile_begin * TILE_N) + output_offset,
                    task_need_values,
                    stream_hist,
                    row_in_subblock,
                    dtypes.int32(0 if unpadded_candidates else 1),
                )

    @jit
    def _compute_task(
        self,
        query: Tensor,
        key: Tensor,
        weights: Tensor,
        query_scale: Tensor,
        key_scale: Tensor,
        key_stride0,
        key_dequant_scale_stride0,
        block_table: Tensor,
        key_out: Tensor,
        sparse_indices: Tensor,
        sparse_value_bits: Tensor,
        batch_idx,
        public_row_base,
        query_offset,
        task_span_count,
        task_active_count,
        used_q,
        actual_s2,
        causal_end,
        workspace_task_idx,
        tokens,
        tile_begin,
        tile_end,
        task_valid_s2,
        row_ld,
        previous_phase,
        unpadded_candidates,
    ):
        if task_valid_s2 > dtypes.int32(tile_begin * TILE_N) and tile_end > tile_begin:
            self._compute_nonempty_task(
                query,
                key,
                weights,
                query_scale,
                key_scale,
                key_stride0,
                key_dequant_scale_stride0,
                block_table,
                key_out,
                sparse_indices,
                sparse_value_bits,
                batch_idx,
                public_row_base,
                query_offset,
                task_span_count,
                task_active_count,
                used_q,
                actual_s2,
                causal_end,
                workspace_task_idx,
                tokens,
                tile_begin,
                tile_end,
                row_ld,
                previous_phase,
                unpadded_candidates,
            )
        else:
            self._store_empty_rows(
                sparse_indices, sparse_value_bits, dtypes.int64(0), task_span_count
            )

    @jit
    def _store_empty_rows(
        self, sparse_indices, sparse_value_bits, public_row_base, task_span_count
    ):
        for row_in_subblock in range_constexpr(self.query_rows // 2):
            local_row = dtypes.int32(
                get_subblock_id() * (self.query_rows // 2) + row_in_subblock
            )
            public_row = dtypes.int64(public_row_base) + dtypes.int64(local_row)
            if local_row < task_span_count:
                self.topk.store_empty_row(
                    tile_slice(sparse_indices, (1, self.topk_count), (public_row, 0)),
                    tile_slice(
                        sparse_value_bits, (1, self.topk_count), (public_row, 0)
                    ),
                )

    @jit
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        weights: Tensor,
        query_scale: Tensor,
        key_scale: Tensor,
        key_stride0,
        key_dequant_scale_stride0,
        cu_seqlens_q: Tensor,
        seqused_q: Tensor,
        seqused_k: Tensor,
        causal_seqlens_kv_global: Tensor,
        block_table: Tensor,
        key_out: Tensor,
        total_q,
        batch_count,
        tokens,
        metadata: Tensor,
        partial_indices: Tensor,
        partial_bits: Tensor,
        final_indices: Tensor,
        final_bits: Tensor,
    ):
        previous_phase = dtypes.int32(-1)
        worker = dtypes.int64(get_block_idx())
        workspace_cursor = dtypes.int64(metadata[worker, 7])
        if metadata[worker, 0] != 0:
            first_b = dtypes.int64(metadata[worker, 1])
            last_b = dtypes.int64(metadata[worker, 4])
            for batch_idx in dsl_range(first_b, min(last_b + 1, batch_count), unroll=1):
                query_begin = dtypes.int64(0)
                query_end = dtypes.int64(total_q)
                query_begin = dtypes.int64(cu_seqlens_q[batch_idx])
                query_end = dtypes.int64(cu_seqlens_q[batch_idx + 1])
                query_length = query_end - query_begin
                used_q = dtypes.int32(query_length)
                if self.has_seqused_q:
                    used_q = seqused_q[batch_idx]
                    query_length = dtypes.int64(used_q)
                actual_s2 = dtypes.int32(tokens)
                actual_s2 = seqused_k[batch_idx]
                remainder = dtypes.int32(0)
                if self.has_causal_end:
                    remainder = causal_seqlens_kv_global[batch_idx]
                first_m = dtypes.int64(0)
                last_m = (query_length + self.query_rows - 1) // self.query_rows
                if batch_idx == first_b:
                    first_m = dtypes.int64(metadata[worker, 2])
                if batch_idx == last_b:
                    last_m = dtypes.int64(metadata[worker, 5]) + dtypes.int64(
                        1 if metadata[worker, 6] > 0 else 0
                    )
                for m_idx in dsl_range(first_m, last_m, unroll=1):
                    query_offset = dtypes.int32(m_idx * self.query_rows)
                    public_row = dtypes.int32(query_begin + dtypes.int64(query_offset))
                    span = dtypes.int32(
                        min(self.query_rows, query_end - dtypes.int64(public_row))
                    )
                    active = min(span, max(dtypes.int32(0), used_q - query_offset))
                    visible = actual_s2
                    if self.mask_mode == 3:
                        visible = min(
                            actual_s2,
                            max(
                                dtypes.int32(0),
                                self._visible(
                                    actual_s2,
                                    used_q,
                                    -1 + query_offset + active,
                                    remainder,
                                ),
                            ),
                        )
                    if active == 0:
                        visible = dtypes.int32(0)
                    tile_begin = dtypes.int64(0)
                    tile_end = (dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    if batch_idx == first_b and m_idx == first_m:
                        tile_begin = dtypes.int64(metadata[worker, 3])
                    if batch_idx == last_b and m_idx == dtypes.int64(
                        metadata[worker, 5]
                    ):
                        tile_end = min(tile_end, dtypes.int64(metadata[worker, 6]))
                    row_ld = (
                        tile_begin > 0
                        or tile_end < (dtypes.int64(visible) + TILE_N - 1) // TILE_N
                    )
                    row_indices = tile_slice(
                        _offset_view(final_indices, (public_row, 0)),
                        (self.query_rows, self.topk_count),
                        (0, 0),
                    )
                    row_bits = tile_slice(
                        _offset_view(final_bits, (public_row, 0)),
                        (self.query_rows, self.topk_count),
                        (0, 0),
                    )
                    if row_ld:
                        row_indices = tile_slice(
                            _offset_view(
                                partial_indices, (workspace_cursor * self.query_rows, 0)
                            ),
                            (self.query_rows, self.topk_count),
                            (0, 0),
                        )
                        row_bits = tile_slice(
                            _offset_view(
                                partial_bits, (workspace_cursor * self.query_rows, 0)
                            ),
                            (self.query_rows, self.topk_count),
                            (0, 0),
                        )
                    unpadded_flag = LI_UNPADDED_TAIL
                    if batch_idx == first_b and m_idx == first_m:
                        unpadded_flag = LI_UNPADDED_HEAD
                    unpadded_candidates = (
                        row_ld and (metadata[worker, 0] // unpadded_flag) % 2 != 0
                    )
                    self._compute_task(
                        query,
                        key,
                        weights,
                        query_scale,
                        key_scale,
                        key_stride0,
                        key_dequant_scale_stride0,
                        block_table,
                        key_out,
                        row_indices,
                        row_bits,
                        batch_idx,
                        public_row,
                        query_offset,
                        span,
                        active,
                        used_q,
                        actual_s2,
                        remainder,
                        worker,
                        tokens,
                        tile_begin,
                        tile_end,
                        visible,
                        row_ld,
                        previous_phase,
                        unpadded_candidates,
                    )
                    # 本组CV或空TopK已经访问UB，下一组必须完成阶段握手。
                    previous_phase = dtypes.int32(0)
                    if row_ld and tile_begin == 0:
                        for local in range_constexpr(self.query_rows // 2):
                            r = dtypes.int32(
                                get_subblock_id() * (self.query_rows // 2) + local
                            )
                            if r >= active and r < span:
                                self.topk.store_empty_row(
                                    tile_slice(
                                        final_indices,
                                        (1, self.topk_count),
                                        (dtypes.int64(public_row) + dtypes.int64(r), 0),
                                    ),
                                    tile_slice(
                                        final_bits,
                                        (1, self.topk_count),
                                        (dtypes.int64(public_row) + dtypes.int64(r), 0),
                                    ),
                                )
                    if row_ld:
                        workspace_cursor += 1
        vec_sync_all()
        if self.metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1] != 0:
            self._initialize_zero_groups(
                cu_seqlens_q,
                seqused_q,
                seqused_k,
                causal_seqlens_kv_global,
                worker,
                dtypes.int64(get_block_num()),
                batch_count,
                final_indices,
                final_bits,
            )
        if self.has_seqused_q:
            self._initialize_unscheduled_padding(
                cu_seqlens_q,
                seqused_q,
                worker,
                dtypes.int64(get_block_num()),
                batch_count,
                final_indices,
                final_bits,
            )

    # 与普通QLI一致：有效尾组自身刷padding，遗漏的整组按Cube worker分配。
    @jit
    def _initialize_unscheduled_padding(
        self,
        cu_seqlens_q,
        seqused_q,
        worker,
        workers,
        batches,
        indices: Tensor,
        bits: Tensor,
    ):
        for batch in dsl_range(batches, unroll=1):
            begin = dtypes.int64(cu_seqlens_q[batch])
            span = dtypes.int64(cu_seqlens_q[batch + 1]) - begin
            used = dtypes.int64(seqused_q[batch])
            offset = (
                (used + self.query_rows - 1) // self.query_rows
            ) * self.query_rows + worker * self.query_rows
            while offset < span:
                self._store_empty_rows(
                    indices,
                    bits,
                    begin + offset,
                    dtypes.int32(min(self.query_rows, span - offset)),
                )
                offset += workers * self.query_rows

    @jit
    def _initialize_zero_groups(
        self,
        cu_seqlens_q,
        seqused_q,
        seqused_k,
        causal_ends,
        worker,
        workers,
        batches,
        indices: Tensor,
        bits: Tensor,
    ):
        """仅初始化 metadata 完全不调度的零可见分组，其他行由 CV/TopK 写回。"""
        batch_start = worker
        batch_step = workers
        row_start = dtypes.int64(0)
        row_step = dtypes.int64(self.query_rows)
        if batches == 1:
            batch_start = dtypes.int64(0)
            batch_step = dtypes.int64(1)
            row_start = worker * self.query_rows
            row_step = workers * self.query_rows
        for batch in dsl_range(batch_start, batches, batch_step, unroll=1):
            begin = dtypes.int64(cu_seqlens_q[batch])
            span = dtypes.int64(cu_seqlens_q[batch + 1]) - begin
            length = span
            if self.has_seqused_q:
                length = dtypes.int64(seqused_q[batch])
            actual = dtypes.int64(seqused_k[batch])
            first_visible = dtypes.int64(0)
            if actual == 0:
                first_visible = length
            elif self.mask_mode == 3:
                if self.enable_dcp:
                    first_visible = min(
                        length,
                        max(
                            dtypes.int64(0),
                            self.cp_rank * self.cp_stride
                            - dtypes.int64(causal_ends[batch])
                            + length,
                        ),
                    )
                else:
                    first_visible = min(length, max(dtypes.int64(0), length - actual))
            limit = first_visible // self.query_rows * self.query_rows
            if first_visible == length:
                limit = length
                if self.has_seqused_q:
                    limit = min(
                        span,
                        ((length + self.query_rows - 1) // self.query_rows)
                        * self.query_rows,
                    )
            offset = row_start
            while offset < limit:
                self._store_empty_rows(
                    indices,
                    bits,
                    begin + offset,
                    dtypes.int32(min(self.query_rows, span - offset)),
                )
                offset += row_step

    @jit
    def _visible(self, length, query_length, query_row, causal_end):
        """逐行求本地可见长度，CP 平台段不能使用首行长度加行号。"""
        visible = dtypes.int32(
            min(
                dtypes.int64(length),
                max(
                    dtypes.int64(0),
                    dtypes.int64(length)
                    - dtypes.int64(query_length)
                    + dtypes.int64(query_row)
                    + 1,
                ),
            )
        )
        if self.enable_dcp:
            visible = _cp_visible_k(
                length,
                query_length,
                query_row,
                causal_end,
                self.cp_world,
                self.cp_rank,
                self.cp_stride,
            )
        return visible


_COMPILED_KERNEL: dict[tuple[object, ...], object] = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


def _build_compiled_fused_runner(
    topk,
    mask_mode,
    pa_block_size,
    split_count,
    n1=32,
    query_tile_rows=QUERY_TILE_ROWS,
    streaming_mode=False,  # noqa: ARG001 -- 保留已有 Native profile 轴的兼容性。
    enable_dcp=False,
):
    """Compile tensor inputs and public profiling views with dynamic TensorSpecs."""
    N1 = int(n1)
    topk = int(topk)
    mask_mode = int(mask_mode)

    @kernel(
        profile=ProfileSpec(
            name="Quant_lightning_indexer",
            op_type="Quant_lightning_indexer",
            inputs=(
                "query_data",
                "profile_key",
                "weights",
                "query_scale_data",
                "profile_key_scale",
                "cu_seqlens_q",
                "seqused_q",
                "seqused_k",
                "causal_seqlens_kv_global",
                "block_table",
            ),
            outputs=("final_sparse_indices_data", "profile_sparse_values"),
        )
    )
    def Quant_lightning_indexer(
        query_data: Tensor,
        key_data: Tensor,
        weights: Tensor,
        query_scale_data: Tensor,
        key_scale_data: Tensor,
        key_stride0,
        key_dequant_scale_stride0,
        cu_seqlens_q: Tensor,
        seqused_q: Tensor,
        seqused_k: Tensor,
        causal_seqlens_kv_global: Tensor,
        block_table: Tensor,
        key_out: Tensor,
        partial_indices_data: Tensor,
        partial_values_data: Tensor,
        worker_count,
        total_q,
        batch_count,
        tokens,
        metadata: Tensor,
        final_sparse_indices_data: Tensor,
        final_sparse_values_data: Tensor,
        return_values,
        output_offset_address,
        cp_world,
        cp_rank,
        cp_stride,
        profile_key: Tensor,  # noqa: ARG001 -- ProfileSpec 需要原始公开视图。
        profile_key_scale: Tensor,  # noqa: ARG001 -- ProfileSpec 需要原始公开视图。
        profile_sparse_values: Tensor,  # noqa: ARG001 -- ProfileSpec 需要原始公开视图。
    ):
        ld_enabled = metadata[LD_RECORD_START, 0] != 0
        final_sparse_indices = final_sparse_indices_data.view(total_q, topk)
        final_sparse_bits = final_sparse_values_data.view(total_q, topk).view(
            dtype=dtypes.uint16
        )
        sparse_indices = partial_indices_data
        sparse_value_bits = partial_values_data.view(dtype=dtypes.uint16)
        query = query_data.flatten(0, 1)
        query_scale = query_scale_data.flatten(0, 1)
        QliFusedKernel(
            topk,
            mask_mode,
            pa_block_size,
            N1,
            query_tile_rows,
            metadata,
            output_offset_address,
            return_values,
            enable_dcp,
            cp_world,
            cp_rank,
            cp_stride,
            seqused_q.shape[0] > 0,
        )(
            query,
            key_data,
            weights,
            query_scale,
            key_scale_data,
            key_stride0,
            key_dequant_scale_stride0,
            cu_seqlens_q,
            seqused_q,
            seqused_k,
            causal_seqlens_kv_global,
            block_table,
            key_out,
            total_q,
            batch_count,
            tokens,
            metadata,
            sparse_indices,
            sparse_value_bits,
            final_sparse_indices,
            final_sparse_bits,
        )
        if ld_enabled:
            global_sync_all()
            LdMergeStage(
                topk,
                split_count,
                mask_mode,
                enable_dcp,
                cp_world,
                cp_rank,
                cp_stride,
                seqused_q.shape[0] > 0,
            )(
                sparse_indices,
                sparse_value_bits,
                final_sparse_indices,
                final_sparse_bits,
                metadata,
                total_q,
                cu_seqlens_q,
                seqused_q,
                seqused_k,
                causal_seqlens_kv_global,
                query_tile_rows,
                True,
                output_offset_address,
                return_values,
            )
        # 仅在公开返回分数时，将最终排序键恢复为BF16；索引路径不做转换。
        if return_values != 0:
            global_sync_all()
            final_stage = _ub_ring_buffer(
                _UbPool(), (1, topk), dtypes.uint16, depth=1, addr=0
            )
            for row in dsl_range(
                get_block_idx() * 2 + get_subblock_id(),
                total_q,
                worker_count * 2,
                unroll=1,
            ):
                mem_copy(
                    final_stage.next_write(),
                    tile_slice(final_sparse_bits, (1, topk), (row, 0)),
                )
                values = final_stage.next_read()
                with vf(mode="simd"):
                    for chunk in dsl_range(ceil_div(topk, 128), unroll=1):
                        mask = rr.update_mask(topk - chunk * 128, elem_bits=16)[0]
                        keys = rr.vload(values, chunk * 128)
                        decoded = _decode_bf16_sort_key(keys, mask)
                        bits = rr.vselect(
                            decoded,
                            rr.vdups(BF16_NEG_INF_BITS, dtypes.uint16, mask=mask),
                            cond_mask=rr.vges(keys, 1, mask=mask),
                        )
                        rr.vstore(values, chunk * 128, bits, mask)
                    rr.vmem_bar("vst_vld")
                mem_copy(tile_slice(final_sparse_bits, (1, topk), (row, 0)), values)

    @host
    def run_fused_cv(
        query_data: Tensor,
        key_data: Tensor,
        weights: Tensor,
        query_scale_data: Tensor,
        key_scale_data: Tensor,
        key_stride0,
        key_dequant_scale_stride0,
        cu_seqlens_q: Tensor,
        seqused_q: Tensor,
        seqused_k: Tensor,
        causal_seqlens_kv_global: Tensor,
        block_table: Tensor,
        key_out: Tensor,
        partial_indices_data: Tensor,
        partial_values_data: Tensor,
        worker_count,
        total_q,
        batch_count,
        tokens,
        metadata: Tensor,
        final_sparse_indices_data: Tensor,
        final_sparse_values_data: Tensor,
        return_values,
        output_offset_address,
        cp_world,
        cp_rank,
        cp_stride,
        profile_key: Tensor,
        profile_key_scale: Tensor,
        profile_sparse_values: Tensor,
    ):
        Quant_lightning_indexer[worker_count](
            query_data,
            key_data,
            weights,
            query_scale_data,
            key_scale_data,
            key_stride0,
            key_dequant_scale_stride0,
            cu_seqlens_q,
            seqused_q,
            seqused_k,
            causal_seqlens_kv_global,
            block_table,
            key_out,
            partial_indices_data,
            partial_values_data,
            worker_count,
            total_q,
            batch_count,
            tokens,
            metadata,
            final_sparse_indices_data,
            final_sparse_values_data,
            return_values,
            output_offset_address,
            cp_world,
            cp_rank,
            cp_stride,
            profile_key,
            profile_key_scale,
            profile_sparse_values,
        )

    query_rows_dim = cannbotdsl.Dim("T1")
    batch_dim = cannbotdsl.Dim("B")
    block_table_width_dim = cannbotdsl.Dim("MAX_BLOCKS")
    token_capacity_dim = cannbotdsl.Dim("S2_PAD")
    workspace_rows = cannbotdsl.Dim(
        "WORKSPACE_ROWS", min=1, max=MAX_CUBE_WORKERS * query_tile_rows
    )
    partial_rows = cannbotdsl.Dim(
        "PARTIAL_ROWS", min=1, max=2 * MAX_CUBE_WORKERS * query_tile_rows
    )
    profile_blocks = cannbotdsl.Dim("PROFILE_KEY_BLOCKS")
    profile_key_stride = cannbotdsl.Dim("PROFILE_KEY_STRIDE")
    profile_scale_stride = cannbotdsl.Dim("PROFILE_SCALE_STRIDE")
    fake = TensorSpec
    compiled = cannbotdsl.compile(
        run_fused_cv,
        fake((query_rows_dim, N1, LOGICAL_D), dtypes.float8_e4m3fn),
        fake((cannbotdsl.Dim("KEY_STORAGE_ROWS"), LOGICAL_D), dtypes.float8_e4m3fn),
        fake((query_rows_dim, N1), dtypes.float32),
        fake((query_rows_dim, N1, 2, 2), dtypes.float8_e8m0),
        fake((cannbotdsl.Dim("SCALE_STORAGE_ROWS"), 2, 2), dtypes.float8_e8m0),
        dtypes.int64,
        dtypes.int64,
        fake((batch_dim + 1,), dtypes.int32),
        fake((cannbotdsl.Dim("SEQUSED_Q_LENGTH", min=0),), dtypes.int32),
        fake((batch_dim,), dtypes.int32),
        fake((cannbotdsl.Dim("CAUSAL_LENGTH", min=0),), dtypes.int32),
        fake((batch_dim, block_table_width_dim), dtypes.int32),
        fake((workspace_rows, token_capacity_dim), dtypes.uint16),
        fake((partial_rows, topk), dtypes.int32),
        fake((partial_rows, topk), dtypes.bfloat16),
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        fake((METADATA_ROWS, METADATA_FIELDS), dtypes.int32),
        fake((query_rows_dim, N2, topk), dtypes.int32),
        fake((query_rows_dim, N2, topk), dtypes.bfloat16),
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        # 与普通QLI一致：原始PA视图用于profiling，计算仍访问零拷贝storage视图。
        fake(
            (profile_blocks, pa_block_size, N2, STORAGE_D),
            dtypes.float8_e4m3fn,
            stride=(profile_key_stride, STORAGE_D, STORAGE_D, 1),
        ),
        fake(
            (profile_blocks, pa_block_size, N2, 2, 2),
            dtypes.float8_e8m0,
            stride=(profile_scale_stride, 4, 4, 2, 1),
        ),
        fake((cannbotdsl.Dim("PROFILE_VALUE_ROWS", min=0), N2, topk), dtypes.bfloat16),
    )
    _COMPILED_HOSTS.append(run_fused_cv)
    return compiled


_COMPILED_HOSTS = []


def clear_caches():
    """Close cached dynamic executables before and after native export."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNEL.values():
            compiled.close()
        _COMPILED_KERNEL.clear()
        _COMPILED_HOSTS.clear()


def _get_compiled_fused_runner(*config):
    """Cache the dynamic QLI executable, independently of B/T/S2."""
    # 无 causal mask 时 CP 属性不改变设备程序，共用同一编译变体。
    if len(config) == 8 and int(config[1]) == 0:
        config = (*config[:7], False)
    cache_key = tuple(config)
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNEL.get(cache_key)
        if compiled is None:
            compiled = _build_compiled_fused_runner(*config)
            _COMPILED_KERNEL[cache_key] = compiled
        return compiled


def _validate_sequence_tensor(name, tensor, shape, device):
    if tensor is None:
        return
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be int32")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same NPU as q")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_qli_pa_sequences(
    query,
    cu_seqlens_q,
    seqused_k,
    causal_seqlens_kv_global,
    block_table,
    output_idx_offset,
):
    """仅校验形状与设备，序列内容由 AICPU/设备读取。"""
    t = int(query.shape[0])
    batch = cu_seqlens_q.numel() - 1
    if batch < 1:
        raise ValueError("cu_seqlens_q must contain B+1 entries")
    _validate_sequence_tensor("cu_seqlens_q", cu_seqlens_q, (batch + 1,), query.device)
    _validate_sequence_tensor("seqused_k", seqused_k, (batch,), query.device)
    _validate_sequence_tensor(
        "causal_seqlens_kv_global", causal_seqlens_kv_global, (batch,), query.device
    )
    _validate_sequence_tensor(
        "output_idx_offset", output_idx_offset, (t, 1), query.device
    )
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.dtype != torch.int32
        or (block_table.device != query.device)
        or (not block_table.is_contiguous())
    ):
        raise ValueError(
            "block_table must be contiguous int32 [B,max_blocks] on the query device"
        )
    return t, batch


def _validate_qli_compute_attributes(topk, mask_mode):
    """校验 Host 侧的 TopK 容量和 mask 模式，不读取 Device Tensor 内容。"""
    if type(topk) is not int or not 1 <= topk <= 8192:
        raise ValueError("topk must be a Python int in [1,8192]")
    if type(mask_mode) is not int or mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 or 3")


def _prepare_key_storage(key, key_dequant_scale):
    key_stride0, key_storage_rows = _pa_axis0_storage_rows(
        key, "k", (STORAGE_D, STORAGE_D, 1), KEY_STORAGE_ROW_ELEMENTS
    )
    key_dequant_scale_stride0, key_dequant_scale_storage_rows = _pa_axis0_storage_rows(
        key_dequant_scale,
        "descale_k",
        (KEY_SCALE_STORAGE_ROW_ELEMENTS, 4, 2, 1),
        KEY_SCALE_STORAGE_ROW_ELEMENTS,
    )
    key_storage = torch.as_strided(
        key, (key_storage_rows, STORAGE_D), (KEY_STORAGE_ROW_ELEMENTS, 1)
    )
    key_dequant_scale_storage = torch.as_strided(
        key_dequant_scale,
        (key_dequant_scale_storage_rows, 4),
        (KEY_SCALE_STORAGE_ROW_ELEMENTS, 1),
    )
    return (
        key_storage,
        key_dequant_scale_storage,
        key_stride0,
        key_dequant_scale_stride0,
    )


def _validate_public_tensor_contract(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    quant_mode,
    layout_q,
    layout_k,
):
    if int(quant_mode) != 3:
        raise ValueError(
            "Quant_lightning_indexer public contract supports quant_mode=3 only"
        )
    if layout_q != "TND":
        raise ValueError("Layout_q must be TND under the current xlsx contract")
    if layout_k not in ("PA_BBND", "TND"):
        raise ValueError("Layout_k must be PA_BBND under the current xlsx contract")
    if query.device.type != "npu" or key.device.type != "npu":
        raise ValueError("Quant_lightning_indexer requires NPU q/k tensors")
    if query.dtype != torch.float8_e4m3fn or key.dtype != torch.float8_e4m3fn:
        raise TypeError("Public q/k must use torch.float8_e4m3fn")
    if key.ndim != 4:
        raise ValueError(
            "Q must be [T1,32,128], k must be [block_num,block_size,1,128]"
        )
    if key.shape[-2] != N2 or key.shape[-1] != STORAGE_D:
        raise ValueError("Public static axes require N1=32, N2=1 and logical D=128")
    if tuple(weights.shape) != tuple(query.shape[:2]) or weights.dtype != torch.float32:
        raise ValueError("W must be FP32 with shape (T1,N1)")
    if query_dequant_scale is None:
        raise ValueError("Descale_q is a required xlsx input")
    expected_q_scale = (*query.shape[:2], LOGICAL_D // 64, 2)
    if tuple(query_dequant_scale.shape) != expected_q_scale:
        raise ValueError("Descale_q must have corrected xlsx shape (T1,N1,D/64,2)")
    if key_dequant_scale is None:
        raise ValueError("Descale_k is a required xlsx input")
    expected_k_scale = tuple(key.shape[:-1]) + (2, 2)
    if tuple(key_dequant_scale.shape) != expected_k_scale:
        raise ValueError("Descale_k must have xlsx shape (block_num,block_size,N2,2,2)")
    if key.device != query.device or key_dequant_scale.device != query.device:
        raise ValueError("Q, k and descale_k must share an NPU device")


@export("qli")
def export_qli():
    """导出独立 Kimi 二进制；P/r/S 是运行时标量，不进入 profile。"""
    import json

    profiles = [
        dict(
            topk=topk,
            mask_mode=mask,
            pa_block_size=page,
            enable_dcp=cp,
            query_tile_rows=rows,
            streaming_mode=False,
        )
        for topk in (2048,)
        for mask in (0, 3)
        for page in (64, 128)
        for cp in (False, True)
        for rows in (4, 8)
    ]
    path = os.environ.get("CANNBOTDSL_QLI_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            profiles = json.load(stream)["qli"]
    # 未指定Q切块的自定义profile也覆盖M128和M256。
    profiles = [
        dict(profile, query_tile_rows=rows)
        for profile in profiles
        for rows in (
            (profile["query_tile_rows"],) if "query_tile_rows" in profile else (4, 8)
        )
    ]
    clear_caches()
    try:
        for profile in profiles:
            unknown = set(profile) - {
                "topk",
                "mask_mode",
                "pa_block_size",
                "enable_dcp",
                "streaming_mode",
                "query_tile_rows",
            }
            if unknown:
                raise ValueError(f"Unknown Kimi export axes: {sorted(unknown)}")
            topk = int(profile.get("topk", 2048))
            query_tile_rows = profile["query_tile_rows"]
            if type(query_tile_rows) is not int or query_tile_rows not in (4, 8):
                raise ValueError("Kimi export query_tile_rows must be 4 or 8")
            _get_compiled_fused_runner(
                topk,
                int(profile.get("mask_mode", 3)),
                int(profile.get("pa_block_size", 128)),
                max(
                    2,
                    min(
                        MAX_MERGE_PARTS,
                        1
                        + max(
                            0,
                            (248 * 1024 - 20 * ceil_div(topk, 256) * 256 - 3840)
                            // 8
                            // 256
                            * 256,
                        )
                        // topk,
                    ),
                ),
                32,
                query_tile_rows,
                bool(profile.get("streaming_mode", False)),
                bool(profile.get("enable_dcp", True)),
            )
    finally:
        clear_caches()


def quant_lightning_indexer(
    q,
    k,
    w,
    descale_q,
    descale_k,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    causal_seqlens_kv_global=None,
    *,
    topk,
    quant_mode=3,
    max_seqlen_q=-1,
    mask_mode=0,
    layout_q="TND",
    layout_k="PA_BBND",
    cmp_ratio=1,
    return_value=False,
    enable_dcp=False,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=1,
) -> tuple[torch.Tensor, ...]:
    """计算CP/MTP 本地 TopK；cu定义存储区间，非空seqused_q定义各请求有效前缀。"""
    for name, value in (
        ("cu_seqlens_k", cu_seqlens_k),
        ("cmp_residual_k", cmp_residual_k),
    ):
        if value is not None and (
            not isinstance(value, torch.Tensor) or value.numel() != 0
        ):
            raise ValueError(f"{name} only supports None or an empty tensor")
    if type(cmp_ratio) is not int or cmp_ratio != 1:
        raise ValueError("Kimi QLI only supports cmp_ratio=1 (no compression)")
    _validate_qli_compute_attributes(topk, mask_mode)
    if layout_q != "TND" or layout_k != "PA_BBND":
        raise ValueError("Kimi QLI requires TND / PA_BBND")
    if (
        any(
            (
                type(x) is not int
                for x in (cp_world, cp_rank, cp_kv_cache_interleave_size)
            )
        )
        or cp_world < 1
        or (not 0 <= cp_rank < cp_world)
        or (cp_kv_cache_interleave_size < 1)
        or (cp_world * cp_kv_cache_interleave_size > 9223372036854775807)
    ):
        raise ValueError("Invalid CP world/rank/interleave or int64 cycle overflow")
    if seqused_q is not None and seqused_q.numel() == 0:
        seqused_q = None
    has_seqused_q = seqused_q is not None
    if output_idx_offset is not None and output_idx_offset.numel() == 0:
        output_idx_offset = None
    if enable_dcp and output_idx_offset is not None:
        raise ValueError("CP output_idx_offset must be None or empty")
    if cu_seqlens_q is None or seqused_k is None or block_table is None:
        raise ValueError("cu_seqlens_q, seqused_k and block_table are required")
    if enable_dcp and mask_mode == 3 and (causal_seqlens_kv_global is None):
        raise ValueError("CP causal mask requires causal_seqlens_kv_global")
    if not (enable_dcp and mask_mode == 3):
        causal_seqlens_kv_global = None
    if q.ndim != 3 or tuple(q.shape[1:]) != (N1, STORAGE_D):
        raise ValueError("QLI requires N1=32 and logical D=128")
    if int(max_seqlen_q) < -1:
        raise ValueError("Max_seqlen_q must be -1 or non-negative")
    if metadata is None:
        raise ValueError(
            "Metadata is required; call quant_lightning_indexer_metadata before this operator"
        )
    query_heads = int(q.shape[1])
    query, key, weights = (q, k, w)
    query_dequant_scale, key_dequant_scale = (descale_q, descale_k)
    _validate_public_tensor_contract(
        query,
        key,
        weights,
        query_dequant_scale,
        key_dequant_scale,
        quant_mode,
        layout_q,
        layout_k,
    )
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = int(get_platform_info(stream=stream).cube_core_num)
    if not 1 <= worker_count <= LD_RECORD_START:
        raise RuntimeError(
            f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{LD_RECORD_START}"
        )
    query_tile_rows = 4 if q.shape[0] < worker_count else 8
    t, batch = _validate_qli_pa_sequences(
        query,
        cu_seqlens_q,
        seqused_k,
        causal_seqlens_kv_global,
        block_table,
        output_idx_offset,
    )
    _validate_sequence_tensor("seqused_q", seqused_q, (batch,), query.device)
    if (
        key.shape[1] <= 0
        or key.shape[1] > MAX_PA_BLOCK_SIZE
        or key.shape[1] % PA_BLOCK_ALIGNMENT
    ):
        raise ValueError("PA block_size must be a multiple of 16 in (0,1024]")
    if q.shape[0] == 0 or k.shape[0] == 0 or block_table.shape[1] == 0:
        batch = cu_seqlens_q.numel() - 1
        _validate_sequence_tensor("cu_seqlens_q", cu_seqlens_q, (batch + 1,), q.device)
        _validate_sequence_tensor("seqused_k", seqused_k, (batch,), q.device)
        _validate_sequence_tensor(
            "causal_seqlens_kv_global", causal_seqlens_kv_global, (batch,), q.device
        )
        indices = torch.full(
            (q.shape[0], 1, int(topk)), -1, dtype=torch.int32, device=q.device
        )
        values = (
            torch.full(
                (q.shape[0], 1, int(topk)),
                -float("inf"),
                dtype=torch.bfloat16,
                device=q.device,
            )
            if return_value
            else torch.empty((0,), dtype=torch.bfloat16, device=q.device)
        )
        return (indices, values if return_value else values.reshape(-1)[:0])
    (
        key_storage,
        key_dequant_scale_storage,
        key_stride0,
        key_dequant_scale_stride0,
    ) = _prepare_key_storage(key, key_dequant_scale)
    pa_block_size = int(key.shape[1])
    if query_dequant_scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("Descale_q must use torch.float8_e8m0fnu")
    if key_dequant_scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("Descale_k must use torch.float8_e8m0fnu")
    for name, tensor in (("w", weights), ("descale_q", query_dequant_scale)):
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on the same NPU as q")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if not query.is_contiguous():
        raise ValueError("Q must be contiguous")
    has_causal_end = enable_dcp and mask_mode == 3
    logical_k_capacity = int(block_table.shape[1]) * pa_block_size
    tokens_pad = ceil_div(logical_k_capacity, TILE_N) * TILE_N
    if tokens_pad <= 0:
        raise ValueError("K storage must expose at least one PA page")
    dummy_i32 = torch.empty((1,), dtype=torch.int32, device=query.device)
    seqused_q_kernel = seqused_q if has_seqused_q else dummy_i32[:0]
    causal_kernel = causal_seqlens_kv_global if has_causal_end else dummy_i32[:0]
    split_count = max(
        2,
        min(
            MAX_MERGE_PARTS,
            1
            + max(
                0,
                (248 * 1024 - 20 * ceil_div(topk, 256) * 256 - 3840) // 8 // 256 * 256,
            )
            // int(topk),
        ),
    )
    if (
        metadata.dtype != torch.int32
        or metadata.ndim != 1
        or metadata.numel() != METADATA_ELEMENTS
        or (not metadata.is_contiguous())
    ):
        raise ValueError(
            "Metadata must be contiguous int32 [1024] in ASC LI/LD boundary format"
        )
    if metadata.device != q.device:
        raise ValueError("Metadata must be on the same device as q")
    metadata = metadata.view(METADATA_ROWS, METADATA_FIELDS)
    sparse_indices_2d = torch.empty(
        (worker_count * 2 * query_tile_rows, int(topk)),
        dtype=torch.int32,
        device=query.device,
    )
    sparse_values_2d = torch.empty(
        (worker_count * 2 * query_tile_rows, int(topk)),
        dtype=torch.bfloat16,
        device=weights.device,
    )
    key_workspace = torch.empty(
        (worker_count * query_tile_rows, tokens_pad),
        dtype=torch.uint16,
        device=query.device,
    )
    key_dequant_scale_storage = key_dequant_scale_storage.view(-1, 2, 2)
    final_sparse_indices = torch.empty(
        (t, N2, int(topk)), dtype=torch.int32, device=query.device
    )
    final_sparse_values = torch.empty(
        (t, N2, int(topk)), dtype=torch.bfloat16, device=query.device
    )
    _get_compiled_fused_runner(
        int(topk),
        int(mask_mode),
        pa_block_size,
        split_count,
        query_heads,
        query_tile_rows,
        False,
        enable_dcp,
    )(
        query,
        key_storage,
        weights,
        query_dequant_scale,
        key_dequant_scale_storage,
        key_stride0,
        key_dequant_scale_stride0,
        cu_seqlens_q,
        seqused_q_kernel,
        seqused_k,
        causal_kernel,
        block_table,
        key_workspace,
        sparse_indices_2d,
        sparse_values_2d,
        worker_count,
        t,
        batch,
        logical_k_capacity,
        metadata,
        final_sparse_indices,
        final_sparse_values,
        int(return_value),
        0 if output_idx_offset is None else output_idx_offset.data_ptr(),
        cp_world,
        cp_rank,
        cp_kv_cache_interleave_size,
        key,
        key_dequant_scale,
        final_sparse_values if return_value else final_sparse_values[:0],
    )
    return (
        final_sparse_indices,
        final_sparse_values if return_value else final_sparse_values.reshape(-1)[:0],
    )
