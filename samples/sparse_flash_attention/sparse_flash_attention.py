# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import math
import os
import threading
from types import SimpleNamespace
from typing import Optional
import cannbotdsl
from cannbotdsl.aot import export
import torch

from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.ops.arch import get_subblock_id, get_block_idx
from cannbotdsl import dtypes
from cannbotdsl import Dim, ProfileSpec, TensorSpec, host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl import MemLoc, PIPE, Tensor, is_aic, CArray, datastruct, make_layout
from cannbotdsl.tensor import (
    tile_slice,
    reinterpret,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    cube_sync_intra_wait,
    global_sync_all,
    dci,
    vec_sync_block_wait,
    vec_sync_all,
    vec_sync_intra_arrive,
)
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.ops import reg as rr

# Query hardware directly; the attention entry does not require a metadata kernel.
AIC_CORE_MAX_NUM = 36


def _get_cube_core_num(device=None):
    return int(torch.npu.get_device_properties(device).cube_core_num)


_ADDR_VEC_OVERRIDE = None
_Q_DTYPE_OVERRIDE = None
_PA_NARROW_OVERRIDE = True
_PA_INPUT_ELEMS = 20992
_PA_OUTPUT_ELEMS = 5760
_NZ_ROW = 16

# Compile-time shape contract.
D = 512  # V/output dimension.
D_QK = 576
N2 = 1  # KV heads; the query-to-KV head ratio is 64.
TILE_N = 128  # KV tokens per S2 task.

KV_ROW_BYTES_ORI = 1024
KV_ROW_BYTES_ROPE = 128
# Empirical midpoint for the selected-KV payload upper bound, not hardware L2
# capacity or a measured transition point.
_KV_NOALLOC_THRESHOLD_BYTES = 256 * 1024 * 1024
# Empirical prefill reuse threshold per batch; cache hints do not affect math.
_KV_L2_PREFILL_MIN_QUERIES = 128

# Preserve the existing GM bytes per Cube: its size encodes the launch grid.
# This allocation is not used for split-query partial results.
_LAUNCH_BYTES_PER_CORE = 263168

# BF16/FP16 KV is laid out in UB then written directly to the shared L1 ring.

_TILE_ROWS = 16  # Rows per dequantization subtile and per NZ face.
# Sentinel beyond every valid query index; prevents reads past the final cu_q span.
_ADDR_M_INF = 1 << 40


TILE = 64

# L1 per AIC: KV 432 KiB + Q/reserved tail 72 KiB + bank gap 4 KiB = 508 KiB.
# KV remains live through QK/PV; P aliases the KV rope area after QK.
_KV_RING = 3  # KV slots shared by QK and PV.


# Cross-core RingBuffer slots occupy sync ids below 9. The address-table
# publication barrier uses id 9; AIV1's intra-core token is offset by 16.
_AIV1_ID_OFFSET = 16

_COMBINE_DIM = 576

# Rank contracts and hardware limits (not tensor data values).
_TENSOR_RANK_1D = 1
_TENSOR_RANK_2D = 2
_TENSOR_RANK_3D = 3
_TENSOR_RANK_4D = 4
_MAX_PA_BLOCK_SIZE = 1024
# UB/GM paired-copy source stride is encoded in an unsigned 39-bit field.
_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1

_COMPILED_KERNELS = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


def _q_storage_dtype():
    """ASC Q_T governs Q, dequantized KV, P and the final output."""
    return dtypes.float16 if _Q_DTYPE_OVERRIDE == "float16" else dtypes.bfloat16


def _addr_vec_mode():
    return _ADDR_VEC_OVERRIDE or "off"


def _addr_tab_w(k):
    return ((k + 127) // 128) * 128


def _pa_input_view(slot, begin, count):
    return reinterpret(slot, layout=make_layout((1, _PA_INPUT_ELEMS)))[0:1, begin:begin+count]


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return dtypes.int64(raw)


class Kvcache:
    """Resolve PA_BSND block-table indices to physical pages and row offsets.

    Block-table values are global physical page indices; batch selects the table.
    Runtime page sizes need not be powers of two.
    """

    @jit
    def pa_blk_off(self, gm_block_table, s2_idx, bo_idx, bs):
        # Common page size avoids runtime division; all other sizes remain valid.
        blk = dtypes.int64(0)
        off = dtypes.int64(0)
        if bs == 128:
            blk = s2_idx // 128
            off = s2_idx % 128
        else:
            blk = s2_idx // bs
            off = s2_idx % bs
        return _i64(gm_block_table, bo_idx, blk), off


def _rope_p_alias_ring(kv_ring, heads):
    """Give P a producer/consumer identity over ordinary allocated KV rope.

    No storage is allocated and no on-chip-space/manual placement is used.
    The source allocation remains owned by the KV ring, including rewind.
    The independent resource prevents auto-sync from merging QK and PV reads.
    """
    from cannbotdsl._mlir import ir
    from cannbotdsl._mlir.dialects import cannir
    from cannbotdsl.core.ir_transport import unwrap_operand
    from cannbotdsl.buffer import _captured_layout_policy

    slots = tuple(
        reinterpret(
            Tensor._from_ir(value),
            layout=make_layout((heads, 64)),
            offset=64 * 512 * 2,
            data_format="nz",
        )
        for value in kv_ring._slot_storage_values
    )
    alias = object.__new__(RingBuffer)
    alias._depth, alias._mem_loc = len(slots), MemLoc.L1
    alias._size_bytes, alias._alignment = ((heads + 15) // 16 * 16) * 64 * 2, 512
    alias._layout_policy = _captured_layout_policy(slots[0])
    alias._logical_layout_value = unwrap_operand(slots[0].layout)
    alias._physical_layout_value = unwrap_operand(slots[0].physical_layout)
    alias._layout_ir_value = unwrap_operand(slots[0])
    alias._resource = cannir.RingBufferResourceOp.build_generic(
        results=[ir.NoneType.get()], operands=[]
    ).results[0]
    bound = []
    for index, slot in enumerate(slots):
        marker = cannir.RingBufferSlotOp.build_generic(
            results=[unwrap_operand(slot).type],
            operands=[unwrap_operand(slot), alias._resource],
            attributes={
                "slot": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
            },
        )
        bound.append(unwrap_operand(marker.results[0]))
    alias._root_ir_value = alias._ir_value = cannir.MakeRingBufferOp.build_generic(
        operands=bound
    ).results[0]
    return alias


def _head_c_view(tensor, rows, cols):
    return reinterpret(
        tensor, layout=make_layout((rows, cols)), data_format=tensor.data_format
    )


def _head_nz_view(tensor, rows, cols):
    return reinterpret(tensor, layout=make_layout((rows, cols)), data_format="nz")


def _qk_tail_b_operand(tensor, rows, aligned_rows, row_start):
    # Pack each D16 plane to the aligned live N pitch used by MMAD.
    return reinterpret(
        tensor,
        layout=make_layout((rows, 64)),
        offset=row_start * 16 * 2,
        physical_layout=make_layout(
            (4, (rows + 15) // 16, 16, 16),
            stride=(aligned_rows * 16, 256, 16, 1),
        ),
    )


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two head halves for M64, or D384/D192 segments for M48.
    Lower/upper KV each use three [64,576] slots, with P aliasing the rope area.
    C1/C2 share four L0A and four L0B slots. QK has one [64,128]
    accumulator; PV has eight independent [64,64] accumulators.
    """

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, general_heads=False):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D

        self.q_lower_heads_l1 = Buffer(
            MemLoc.L1,
            _q_storage_dtype(),
            make_layout(
                (tile_cube_m, 384)
                if general_heads or tile_cube_m % 32 != 0
                else (tile_vec_m, D_QK)
            ),
            data_format="nz",
        )
        self.kv_channels = [
            RingBuffer(
                MemLoc.L1,
                _q_storage_dtype(),
                make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        ]
        # Ordinary allocation preserves rewind management and the 4 KiB bank gap.
        self.l1_pad = Buffer(
            MemLoc.L1, dtypes.uint8, make_layout((4096,)), data_format="nd"
        )
        self.kv_channels.append(
            RingBuffer(
                MemLoc.L1,
                _q_storage_dtype(),
                make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        )
        self.q_upper_heads_l1 = Buffer(
            MemLoc.L1,
            _q_storage_dtype(),
            make_layout(
                (tile_cube_m, 192)
                if general_heads or tile_cube_m % 32 != 0
                else (tile_vec_m, D_QK)
            ),
            data_format="nz",
        )
        # Preserve the N96 tail reservation. M>48 already has a full M64 Q footprint.
        if tile_cube_m % 32 != 0 and tile_cube_m <= 48:
            self.q_tail_pad = Buffer(
                MemLoc.L1, dtypes.uint8, make_layout((18432,)), data_format="nd"
            )
        self.p_channels = [
            _rope_p_alias_ring(channel, tile_cube_m) for channel in self.kv_channels
        ]
        self.l0a = RingBuffer(
            MemLoc.L0A,
            _q_storage_dtype(),
            make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=make_layout(
                (8, (tile_cube_m + 15) // 16, 16, 16),
                stride=(((tile_cube_m + 15) // 16 * 16) * 16, 256, 16, 1),
            ),
        )
        self.l0b = [
            Buffer(
                MemLoc.L0B,
                dtype=_q_storage_dtype(),
                data_format="nz",
                layout=make_layout((tile_n, 64)),
                physical_layout=make_layout(
                    (4, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1)
                ),
            )
            for _ in range(4)
        ]
        self.l0c_pv = [
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, TILE)))
            for _ in range(8)
        ]
        self.l0c_qk = Buffer(
            MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, tile_n))
        )

    @jit
    def load_q(self, q_tile_gm, qr_tile_gm):
        split_rope = qr_tile_gm is not None
        q_cols = D if const_expr(split_rope) else D_QK
        q = q_tile_gm.view(self.tile_cube_m, q_cols)
        if const_expr(split_rope):
            qr = qr_tile_gm.view(self.tile_cube_m, D_QK - D)
        if const_expr(self.general_heads or self.tile_cube_m % 32 != 0):
            rows = self.valid_heads
            mem_copy(self.q_lower_heads_l1[0:rows, 0:384], q[0:rows, 0:384], copy_options(l2_cache_ctl=4))
            if const_expr(split_rope):
                mem_copy(self.q_upper_heads_l1[0:rows, 0:128], q[0:rows, 384:D], copy_options(l2_cache_ctl=4))
                mem_copy(self.q_upper_heads_l1[0:rows, 128:192], qr[0:rows, 0:64], copy_options(l2_cache_ctl=4))
            else:
                mem_copy(self.q_upper_heads_l1[0:rows, 0:192], q[0:rows, 384:D_QK], copy_options(l2_cache_ctl=4))
        else:
            for half in range_constexpr(2):
                target = self.q_lower_heads_l1 if half == 0 else self.q_upper_heads_l1
                lo = half * self.tile_vec_m
                hi = lo + self.tile_vec_m
                mem_copy(target[0:self.tile_vec_m, 0:q_cols], q[lo:hi, 0:q_cols], copy_options(l2_cache_ctl=4))
                if const_expr(split_rope):
                    mem_copy(target[0:self.tile_vec_m, D:D_QK], qr[lo:hi, 0:64], copy_options(l2_cache_ctl=4))



    @jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_rows):
        if const_expr(self.general_heads):
            self.bmm1_heads(
                kv_lower_rows_l1, kv_upper_rows_l1,
                self.valid_heads, self.tile_n, False,
            )
        else:
            self.bmm1_heads(
                kv_lower_rows_l1, kv_upper_rows_l1,
                self.front_heads, valid_rows, True,
            )

    @jit
    def bmm1_heads(
        self, kv_lower_rows_l1, kv_upper_rows_l1, actual_heads, valid_rows, tail
    ):
        set_mmad_direction("m")
        if const_expr(tail):
            half_rows = self.tile_n // 2
            aligned_rows = (valid_rows + 15) // 16 * 16
            lower_rows = aligned_rows if aligned_rows < half_rows else half_rows
            upper_rows = aligned_rows - half_rows if aligned_rows > half_rows else 0
            # Both AIVs publish a ring slot. Read a dummy upper face beyond the
            # live L0B extent when the score uses only the lower half.
            upper_copy_rows = upper_rows if upper_rows > 0 else 16
            upper_row_start = half_rows if upper_rows > 0 else aligned_rows * 4
            score = _head_c_view(self.l0c_qk, actual_heads, valid_rows)
        q_lo, q_hi = self.q_lower_heads_l1, self.q_upper_heads_l1
        for col in range_constexpr(9):
            a_raw = self.l0a.next_write()
            a_slot = reinterpret(
                a_raw, layout=make_layout((self.tile_cube_m, 64)), data_format="nz"
            )
            if const_expr(self.general_heads):
                a_slot = reinterpret(
                    a_raw,
                    layout=make_layout((actual_heads, 64)),
                    data_format="nz",
                    physical_layout=make_layout(
                        (4, (actual_heads + 15) // 16, 16, 16),
                        stride=(((actual_heads + 15) // 16) * 256, 256, 16, 1),
                    ),
                )
                source = q_lo if const_expr(col < 6) else q_hi
                source_col = col if const_expr(col < 6) else col - 6
                mem_copy(
                    a_slot,
                    tile_slice(source, (self.tile_cube_m, 64), (0, source_col))[
                        0:actual_heads, 0:64
                    ],
                )
            elif const_expr(self.tile_cube_m % 32 != 0):
                if const_expr(col < 6):
                    mem_copy(a_slot, tile_slice(q_lo, (self.tile_cube_m, 64), (0, col)))
                else:
                    mem_copy(
                        a_slot, tile_slice(q_hi, (self.tile_cube_m, 64), (0, col - 6))
                    )
            else:
                q_col = col
                # Slice the full L0 tile so both halves retain its physical pitch.
                mem_copy(
                    tile_slice(a_slot, (self.tile_vec_m, 64), (0, 0)),
                    tile_slice(q_lo, (self.tile_vec_m, 64), (0, q_col)),
                )
                mem_copy(
                    tile_slice(a_slot, (self.tile_vec_m, 64), (1, 0)),
                    tile_slice(q_hi, (self.tile_vec_m, 64), (0, q_col)),
                )
            if const_expr(tail):
                b_raw = self.l0b[col % 4]
                kv_lower_tile = tile_slice(
                    _head_nz_view(kv_lower_rows_l1, half_rows, D_QK),
                    (half_rows, 64),
                    (0, col),
                )
                kv_upper_tile = tile_slice(
                    _head_nz_view(kv_upper_rows_l1, half_rows, D_QK),
                    (half_rows, 64),
                    (0, col),
                )
                mem_copy(
                    _qk_tail_b_operand(b_raw, lower_rows, aligned_rows, 0),
                    kv_lower_tile[0:lower_rows, 0:64],
                )
                mem_copy(
                    _qk_tail_b_operand(
                        b_raw, upper_copy_rows, aligned_rows, upper_row_start
                    ),
                    kv_upper_tile[0:upper_copy_rows, 0:64],
                )
                score = matmul(
                    score,
                    a_slot,
                    _head_nz_view(b_raw, valid_rows, 64),
                    init=(col == 0),
                    unit_flag=3 if col == 8 else 2,
                )
            else:
                b_slot = reinterpret(
                    self.l0b[col % 4],
                    layout=make_layout((self.tile_n, 64)),
                    data_format="nz",
                )
                mem_copy(
                    tile_slice(b_slot, (self.tile_n // 2, 64), (0, 0)),
                    tile_slice(
                        reinterpret(
                            kv_lower_rows_l1,
                            layout=make_layout((self.tile_n // 2, D_QK)),
                            data_format="nz",
                        ),
                        (self.tile_n // 2, 64),
                        (0, col),
                    ),
                )
                mem_copy(
                    tile_slice(b_slot, (self.tile_n // 2, 64), (1, 0)),
                    tile_slice(
                        reinterpret(
                            kv_upper_rows_l1,
                            layout=make_layout((self.tile_n // 2, D_QK)),
                            data_format="nz",
                        ),
                        (self.tile_n // 2, 64),
                        (0, col),
                    ),
                )
                if const_expr(self.general_heads):
                    matmul(
                        _head_c_view(self.l0c_qk, actual_heads, self.tile_n),
                        _head_nz_view(a_slot, actual_heads, 64),
                        b_slot,
                        init=(col == 0),
                        unit_flag=3 if col == 8 else 2,
                    )
                else:
                    matmul(
                        self.l0c_qk,
                        a_slot,
                        b_slot,
                        init=(col == 0),
                        unit_flag=3 if col == 8 else 2,
                    )

    @jit
    def store_s(self, buf_score, valid_rows):
        if const_expr(self.general_heads):
            view = _head_c_view(self.l0c_qk, self.valid_heads, self.tile_n)
            mem_copy(
                buf_score[0 : (self.valid_heads + 1) // 2, 0 : self.tile_n],
                view.partition(dim=0),
                options=copy_options(unit_flag=3),
            )
        else:
            score = _head_c_view(self.l0c_qk, self.front_heads, valid_rows)
            mem_copy(
                buf_score[0 : self.tile_vec_m, 0:valid_rows],
                score.partition(dim=0),
                options=copy_options(unit_flag=3),
            )

    @jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first, valid_rows
    ):
        if const_expr(self.general_heads):
            self.pv_heads(
                p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first,
                self.valid_heads, self.tile_n, False,
            )
        else:
            self.pv_heads(
                p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first,
                self.front_heads, valid_rows, True,
            )

    @jit
    def pv_heads(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first,
        actual_heads, valid_rows, tail,
    ):
        set_mmad_direction("n")
        a_slot = self.l0a.next_write()
        if const_expr(self.general_heads):
            a_slot = reinterpret(
                a_slot,
                layout=make_layout((actual_heads, self.tile_n)),
                data_format="nz",
                physical_layout=make_layout(
                    (self.tile_n // 16, (actual_heads + 15) // 16, 16, 16),
                    stride=(((actual_heads + 15) // 16) * 256, 256, 16, 1),
                ),
            )
        if const_expr(tail):
            half_rows = self.tile_n // 2
            aligned_rows = (valid_rows + 15) // 16 * 16
            lower_rows = aligned_rows if aligned_rows < half_rows else half_rows
            upper_rows = aligned_rows - half_rows if aligned_rows > half_rows else 0
            upper_copy_rows = upper_rows if upper_rows > 0 else 16
        for col in range_constexpr(8):
            if const_expr(tail):
                b_raw = self.l0b[col % 4]
                kv_lower_tile = tile_slice(
                    _head_nz_view(kv_lower_rows_l1, half_rows, D_QK),
                    (half_rows, 64),
                    (0, col),
                )
                kv_upper_tile = tile_slice(
                    _head_nz_view(kv_upper_rows_l1, half_rows, D_QK),
                    (half_rows, 64),
                    (0, col),
                )
                mem_copy(
                    _head_nz_view(b_raw, 64, lower_rows),
                    kv_lower_tile[0:lower_rows, 0:64].permute(1, 0),
                )
                # Dummy upper reads keep both L1 ring transactions balanced.
                mem_copy(
                    reinterpret(
                        b_raw,
                        layout=make_layout((64, upper_copy_rows)),
                        offset=64 * half_rows * 2,
                        data_format="nz",
                    ),
                    kv_upper_tile[0:upper_copy_rows, 0:64].permute(1, 0),
                )
                if const_expr(col == 0):
                    mem_copy(
                        a_slot[0:actual_heads, 0:lower_rows],
                        p_l1[0][0:actual_heads, 0:lower_rows],
                    )
                    mem_copy(
                        a_slot[0:actual_heads, half_rows : half_rows + upper_copy_rows],
                        p_l1[1][0:actual_heads, 0:upper_copy_rows],
                    )
                matmul(
                    self.l0c_pv[col],
                    _head_nz_view(a_slot, actual_heads, aligned_rows),
                    _head_nz_view(b_raw, 64, aligned_rows),
                    init=True,
                    unit_flag=0,
                )
            else:
                b_slot = reinterpret(
                    self.l0b[col % 4],
                    layout=make_layout((64, self.tile_n)),
                    data_format="nz",
                )
                mem_copy(
                    reinterpret(
                        b_slot,
                        layout=make_layout((64, self.tile_n // 2)),
                        offset=0,
                        data_format="nz",
                    ),
                    tile_slice(
                        reinterpret(
                            kv_lower_rows_l1,
                            layout=make_layout((self.tile_n // 2, D_QK)),
                            data_format="nz",
                        ),
                        (self.tile_n // 2, 64),
                        (0, col),
                    ).permute(1, 0),
                )
                mem_copy(
                    reinterpret(
                        b_slot,
                        layout=make_layout((64, self.tile_n // 2)),
                        offset=64 * (self.tile_n // 2) * 2,
                        data_format="nz",
                    ),
                    tile_slice(
                        reinterpret(
                            kv_upper_rows_l1,
                            layout=make_layout((self.tile_n // 2, D_QK)),
                            data_format="nz",
                        ),
                        (self.tile_n // 2, 64),
                        (0, col),
                    ).permute(1, 0),
                )
                if const_expr(col == 0):
                    for p_half in range_constexpr(2):
                        mem_copy(
                            a_slot[
                                0:actual_heads,
                                p_half * (self.tile_n // 2) : (p_half + 1)
                                * (self.tile_n // 2),
                            ]
                            if const_expr(self.general_heads)
                            else tile_slice(
                                a_slot, (self.tile_cube_m, self.tile_n // 2), (0, p_half)
                            ),
                            p_l1[p_half][0:actual_heads, 0 : self.tile_n // 2]
                            if const_expr(self.general_heads)
                            else p_l1[p_half],
                        )
                if const_expr(self.general_heads):
                    matmul(
                        _head_c_view(self.l0c_pv[col], actual_heads, 64),
                        _head_nz_view(a_slot, actual_heads, self.tile_n),
                        b_slot,
                        init=True,
                        unit_flag=0,
                    )
                else:
                    matmul(self.l0c_pv[col], a_slot, b_slot, init=True, unit_flag=0)
            acc_target, pv_target = results[(col // 4) * 2], results[(col // 4) * 2 + 1]
            if is_first == 1:
                mem_copy(
                    tile_slice(acc_target, (self.tile_vec_m, 64), (0, col % 4))[
                        0 : (actual_heads + 1) // 2, 0:64
                    ]
                    if const_expr(self.general_heads)
                    else tile_slice(acc_target, (self.tile_vec_m, 64), (0, col % 4)),
                    _head_c_view(self.l0c_pv[col], actual_heads, 64).partition(dim=0)
                    if const_expr(self.general_heads)
                    else self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )
            else:
                mem_copy(
                    tile_slice(pv_target, (self.tile_vec_m, 64), (0, col % 4))[
                        0 : (actual_heads + 1) // 2, 0:64
                    ]
                    if const_expr(self.general_heads)
                    else tile_slice(pv_target, (self.tile_vec_m, 64), (0, col % 4)),
                    _head_c_view(self.l0c_pv[col], actual_heads, 64).partition(dim=0)
                    if const_expr(self.general_heads)
                    else self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )


class Vector:
    """Compute online softmax and output accumulation for this AIV head tile.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + Q_T(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    Q_T(o/l), with max/sum statistics. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick. The two output
    halves serve consecutive queries, with copy completion before reuse.
    """

    def __init__(self, tile_vec_m, tile_n, tile_d, subblock_idx, sinks_span):
        self.sinks_span = sinks_span
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = tile_d
        self.subblock_idx = subblock_idx

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((32 if tile_vec_m == 24 else tile_vec_m), 2)),
            )
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((32 if tile_vec_m == 24 else tile_vec_m), 2)),
            )
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(((32 if tile_vec_m == 24 else tile_vec_m), 2)),
            )
            for _ in range(2)
        ]

        self.lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, 64 if tile_vec_m == 24 else self.sinks_span)),
        )

    def bind_result(self, results):
        self.result_views = results
        self.out_halves = [
            reinterpret(
                results[half * 2 + 1],
                _q_storage_dtype(),
                layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            )
            for half in range(2)
        ]

    @jit
    def softmax_rest_full(
        self,
        job,
        tile,
        scale,
        first,
        all_valid,
        buf_score,
        buf_p,
        valid_tile_kv_rows,
        has_sink,
    ):
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        # VF softmax: reduce QK scores, update online state and pack Q_T P in NZ order.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            mask16 = rr.full_mask(elem_bits=16)
            state_mask, _ = rr.update_mask(2 * self.tile_vec_m, elem_bits=32)
            heads_mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            # Keep two FP32 copies per head for the interleaved online softmax state.
            two_lanes, _ = rr.update_mask(2, elem_bits=32)
            softmax_state_offset = 0
            if const_expr(first and has_sink):
                sink = rr.vload(self.sinks_ub)
                neg_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=heads_mask
                )
                pos_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=heads_mask
                )
                unscaled_sink_reg = rr.vmuls(sink, 1.0 / scale, mask=heads_mask)
                unscaled_sink_reg = rr.vdups(
                    (-3.4028234663852886e38),
                    dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                unscaled_sink_reg = rr.vdups(
                    -(-3.4028234663852886e38),
                    dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                replicated, unused = rr.vinterleave(
                    unscaled_sink_reg, unscaled_sink_reg
                )
                rr.vstore(sm_max, softmax_state_offset, replicated, state_mask)
                initial_sum = rr.vdups(1.0, dtypes.float32)
                initial_sum = rr.vdups(
                    0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum
                )
                replicated, unused = rr.vinterleave(initial_sum, initial_sum)
                rr.vstore(sm_sum, softmax_state_offset, replicated, state_mask)
                # Order these state stores before the following state loads.
                rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                old_max = rr.vload(sm_max, softmax_state_offset)
                rr.vmem_bar("vld_vst")
                old_sum = rr.vload(sm_sum, softmax_state_offset)
                old_max = rr.vmuls(old_max, scale, mask=state_mask)

            neg_inf_reg = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if const_expr(not all_valid):
                even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=mask)
                odd_index_reg = rr.vadds(even_index_reg, 1, mask=mask)
                invalid_even = rr.vges(
                    even_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
                invalid_odd = rr.vges(
                    odd_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask
                )
            max_cursor = rr.vstore_unalign_begin(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.valid_heads)
                if const_expr(self.general_heads)
                else dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmax(
                    rr.vreduce_max(score_even_reg, mask=mask),
                    rr.vreduce_max(score_odd_reg, mask=mask),
                    mask=mask,
                )
                row_max_reg = rr.vdup(row_max_reg, mask=mask)
                if const_expr(first and not has_sink):
                    prior_max_reg = rr.vdups((-3.4028234663852886e38), dtypes.float32)
                else:
                    prior_max_reg = rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    )
                row_max_reg = rr.vmax(row_max_reg, prior_max_reg, mask=mask)
                squeezed = rr.vsqueeze_and_storeunalign_init(
                    row_max_reg, mask=two_lanes
                )
                rr.vsqueeze_and_storeunalign(
                    sm_max, softmax_state_offset, squeezed, max_cursor
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_max, softmax_state_offset, max_cursor
            )
            rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                row_max_reg = rr.vmuls(
                    rr.vload(sm_max, softmax_state_offset),
                    scale,
                    mask=state_mask,
                )
                rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=state_mask)
                rr.vstore(
                    sm_exp,
                    0,
                    rescale_factor_reg,
                    state_mask,
                )
            sum_cursor = rr.vstore_unalign_begin(sm_sum)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.valid_heads)
                if const_expr(self.general_heads)
                else dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmuls(
                    rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    ),
                    scale,
                    mask=mask,
                )
                exp_even_reg = rr.vexp_sub(
                    rr.vmuls(score_even_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                exp_odd_reg = rr.vexp_sub(
                    rr.vmuls(score_odd_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                row_sum_reg = rr.vadd(
                    rr.vreduce_sum(exp_even_reg, mask=mask),
                    rr.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                row_sum_reg = rr.vdup(row_sum_reg, mask=mask)
                squeezed = rr.vsqueeze_and_storeunalign_init(
                    row_sum_reg, mask=two_lanes
                )
                rr.vsqueeze_and_storeunalign(
                    sm_sum, softmax_state_offset, squeezed, sum_cursor
                )
                p_even_reg = rr.vcast(
                    exp_even_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ZERO,
                )
                p_odd_reg = rr.vcast(
                    exp_odd_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ONE,
                )
                packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=mask16)
                rr.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=self.tile_vec_m + 1,
                    repeat_stride=0,
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_sum, softmax_state_offset, sum_cursor
            )
            if const_expr(not first or has_sink):
                rr.vmem_bar("vst_vld")
                row_sum_reg = rr.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    rr.vload(sm_sum, softmax_state_offset),
                    mask=state_mask,
                )
                rr.vstore(sm_sum, softmax_state_offset, row_sum_reg, state_mask)

    @jit
    def finalize_softmax_state(self, sum_idx: int, scale):
        # Compact duplicated head state; retain scaled max/sum for statistics.
        sm_max = self.sm_max_tb[sum_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            maximum = rr.vload(sm_max, 0)
            total = rr.vload(sm_sum, 0)
            maximum, unused = rr.vdeinterleave(maximum, maximum)
            total, unused = rr.vdeinterleave(total, total)
            rr.vstore(sm_max, 0, rr.vmuls(maximum, scale, mask=mask), mask)
            rr.vstore(sm_sum, 0, total, mask)
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(
        self, half, first, last, exp_idx: int, sum_idx: int, pack_output=False
    ):
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(
                self.valid_heads if const_expr(self.general_heads) else self.tile_vec_m
            ):
                alpha = rr.vdups(1.0, dtypes.float32)
                denorm = rr.vdups(1.0, dtypes.float32)
                if const_expr(not first):
                    alpha = rr.vload_broadcast(sm_exp, row * 2)
                if const_expr(last):
                    denorm = rr.vdiv(
                        rr.vdups(1.0, dtypes.float32),
                        rr.vload_broadcast(sm_sum, row),
                        mask=mask,
                    )
                for col in range_constexpr(4):
                    offset = row * 256 + col * 64
                    if const_expr(first):
                        value = rr.vload(accumulator, offset)
                    else:
                        value = rr.vload(partial, offset)
                        old = rr.vmul(rr.vload(accumulator, offset), alpha, mask=mask)
                        value = rr.vadd(old, value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(
                            value, _q_storage_dtype(), mask=mask, rounding="rn"
                        )
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
                    else:
                        rr.vstore(accumulator, offset, value, mask)

    @jit
    def finalize_general(self, out, start, half, sum_idx, lse, enable_lse):
        if self.valid_heads > 0:
            mem_copy(
                out[start : start + self.valid_heads, half * 256 : (half + 1) * 256],
                self.out_halves[half][0 : self.valid_heads, 0:256],
                options=copy_options(l2_cache_ctl=4),
            )
            if const_expr(half == 0):
                if enable_lse != 0:
                    for statistic in range_constexpr(2):
                        source = (
                            self.sm_max_tb[sum_idx]
                            if const_expr(statistic == 0)
                            else self.sm_sum_tb[sum_idx]
                        )
                        with vf(mode="simd"):
                            mk, _ = rr.update_mask(self.valid_heads, elem_bits=32)
                            rr.vstore(self.lse_ub, 0, rr.vload(source, 0), mk)
                        base = start + statistic * (lse.shape[0] // 2)
                        mem_copy(
                            lse[base : base + self.valid_heads,],
                            reinterpret(
                                self.lse_ub, layout=make_layout((self.tile_vec_m,))
                            )[0 : self.valid_heads,],
                        )

    @jit
    def empty_general(self, out, start, lse, enable_lse):
        if self.valid_heads > 0:
            zero = Buffer(MemLoc.UB, _q_storage_dtype(), make_layout((1, 512)))
            with vf(mode="simd"):
                zero_mask = rr.full_mask(elem_bits=16)
                for col in range(0, 512, 128):
                    rr.vstore(
                        zero,
                        col,
                        rr.vdups(0.0, _q_storage_dtype(), mask=zero_mask),
                        zero_mask,
                    )
            for row in range(self.valid_heads):
                mem_copy(out[start + row : start + row + 1, 0:512], zero)
            if enable_lse != 0:
                for statistic in range_constexpr(2):
                    with vf(mode="simd"):
                        stats_mask, _ = rr.update_mask(self.valid_heads, elem_bits=32)
                        val = (
                            rr.vreinterpret_lanes(
                                rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                            )
                            if const_expr(statistic == 0)
                            else rr.vdups(0.0, dtypes.float32)
                        )
                        rr.vstore(self.lse_ub, 0, val, stats_mask)
                    base = start + statistic * (lse.shape[0] // 2)
                    mem_copy(
                        lse[base : base + self.valid_heads,],
                        reinterpret(
                            self.lse_ub, layout=make_layout((self.tile_vec_m,))
                        )[0 : self.valid_heads,],
                    )

    @jit
    def finalize_o(
        self,
        o_tile_gm,
        half,
        sum_idx: int,
        lse_gm=None,
        lse_base=None,
        enable_lse: dtypes.int32 = 0,
    ):
        # Copy each completed half immediately. The output RingBuffer owns the
        # V-to-MTE3 dependency and protects this alias from the next PV write.
        if const_expr(half == 0 and lse_gm is not None):
            if enable_lse != 0:
                self._finalize_lse_vf(lse_gm, lse_base, sum_idx)
        heads = tile_slice(
            o_tile_gm, (self.tile_vec_m, self.tile_d), (self.subblock_idx, 0)
        )
        mem_copy(
            tile_slice(heads, (self.tile_vec_m, 256), (0, half)),
            self.out_halves[half],
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def finalize_empty(
        self, o_tile_gm, lse_gm=None, lse_base=None, enable_lse: dtypes.int32 = 0, has_sink=False, visible=True
    ):
        # ASC SFA empty-row statistics follow query visibility and optional sinks.
        half = tile_slice(
            o_tile_gm, (self.tile_vec_m, self.tile_d), (self.subblock_idx, 0)
        )
        empty_out = Buffer(MemLoc.UB, _q_storage_dtype(), make_layout((1, self.tile_d)))
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            zero = rr.vdups(0.0, _q_storage_dtype(), mask=full)
            for col in range(0, self.tile_d, 128):
                rr.vstore(empty_out, col, zero, full)
        for row in range(self.tile_vec_m):
            mem_copy(tile_slice(half, (1, self.tile_d), (row, 0)), empty_out)
        if enable_lse != 0:
            for statistic in range_constexpr(2):
                with vf(mode="simd"):
                    mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                    value = rr.vdups(0.0, dtypes.float32)
                    if const_expr(has_sink):
                        if visible:
                            value = rr.vload(self.sinks_ub) if const_expr(statistic == 0) else rr.vdups(1.0, dtypes.float32)
                    rr.vstore(self.lse_ub, 0, value, mask)
                mem_copy(
                    tile_slice(
                        lse_gm,
                        (self.tile_vec_m,),
                        (
                            lse_base
                            + statistic * (lse_gm.shape[0] // (2 * self.tile_vec_m)),
                        ),
                    ),
                    reinterpret(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
                )

    @jit
    def _finalize_lse_vf(self, lse_gm, lse_base, sum_idx: int):
        for statistic in range_constexpr(2):
            source = (
                self.sm_max_tb[sum_idx]
                if const_expr(statistic == 0)
                else self.sm_sum_tb[sum_idx]
            )
            with vf(mode="simd"):
                mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                rr.vstore(self.lse_ub, 0, rr.vload(source, 0), mask)
            mem_copy(
                tile_slice(
                    lse_gm,
                    (self.tile_vec_m,),
                    (
                        lse_base
                        + statistic * (lse_gm.shape[0] // (2 * self.tile_vec_m)),
                    ),
                ),
                reinterpret(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
            )

    @jit
    def _cast_output(self):
        # Cast FP32 res_o in place to the first 32 KiB Q_T output view.
        # Each 64-element read precedes its packed write; that write ends before
        # the next unread FP32 chunk, preserving forward traversal safety.
        with vf(mode="simd"):
            full = rr.full_mask()
            for offset in range(0, self.tile_vec_m * self.tile_d, 64):
                value = rr.vload(self.res_o, offset)
                result = rr.vcast(value, _q_storage_dtype(), mask=full)
                rr.vstore_pack(
                    self.out_view,
                    offset,
                    result,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, 64]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
        self.fields = ("m", "n", "t", "last", "first", "sum_slot", "valid", "ori_tiles")

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % 8 * 8
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = dtypes.int64(kwargs[field])

    def tap(self, lag):
        metadata_slot_offset = (self.state.clock[0] + 8 - lag) % 8 * 8
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


@kernel(profile=ProfileSpec(name="sparse_flash_attention"))
class SfaKernel:
    """Device attention pipeline; tensor views and launch live in _run_qsfa."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, head_groups=1, total_heads=64):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        # N96 converts 16-row raw slots through two NZ17 output slots.
        # Its gather/convert runs on the current tile without cross-tile prefetch.
        self._v0_rows = 32 if tile_vec_m == 16 else 16
        self.tile_n = tile_n
        self.tile_d = D
        self.head_groups = head_groups
        self.total_heads = total_heads
        self.general_heads = total_heads not in (64, 96, 128)
        self.group_heads = (total_heads + head_groups - 1) // head_groups
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = get_block_idx()
        self.subblock_idx = get_subblock_id()
        self._head_group = self.block_idx % head_groups

        self.sinks_span = tile_vec_m

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n, self.general_heads)
        self.matmul.front_heads = self.group_heads
        self.matmul.back_heads = (
            total_heads - self.group_heads if head_groups == 2 else self.group_heads
        )
        self.kvcache = Kvcache()

    def __call__(
        self,
        out_gm: Tensor,
        q_gm: Tensor,
        sinks_gm: Tensor,
        pa_phys_gm: Tensor = None,
        pa_bt_gm: Tensor = None,
        ws_gm: Tensor = None,
        ori_idx_gm: Tensor = None,
        cu_seqlens_q: Tensor = None,
        softmax_lse: Tensor = None,
        ori_topk_length: Tensor = None,
        actual_kv_gm: Tensor = None,
        softmax_scale: dtypes.float32 = 1.0,
        batch_consistency: dtypes.int32 = 0,
        sparse_mode: dtypes.int32 = 0,
        q_s1: dtypes.int32 = 0,
        q_actual_provided: dtypes.int32 = 1,
        dynamic_flags: dtypes.int32 = 0,
        addr_ws_gm: Tensor = None,
        pa_rows: dtypes.int32 = 1,
        pa_window: dtypes.int32 = 128,
        query_rope_gm: Tensor = None,
        key_rope_gm: Tensor = None,
    ):
        # Scalar GM reads are cached. Reused allocations may contain old input
        # lines from earlier launches; invalidate before reading this invocation.
        dci()
        # Workspace capacity encodes the launch grid.
        self._b_rt = cu_seqlens_q.shape[1]
        self._scale = softmax_scale
        self._batch_consistency = batch_consistency
        self._ori_page_stride = pa_phys_gm.stride[0]
        self._pa_bs_rt = pa_phys_gm.shape[1]
        self.head_start = self._head_group * self.group_heads
        self.valid_cube_heads = min(
            self.group_heads, self.total_heads - self.head_start
        )
        self.vec_heads = (self.valid_cube_heads + 1) // 2
        self.vec_head_start = self.head_start + self.subblock_idx * self.vec_heads
        self.valid_vec_heads = max(
            0,
            min(
                self.vec_heads,
                self.valid_cube_heads - self.subblock_idx * self.vec_heads,
            ),
        )
        self.matmul.general_heads = self.general_heads
        self.matmul.head_start = self.head_start
        self.matmul.valid_heads = self.valid_cube_heads
        self.matmul.head_group = self._head_group
        self.matmul.total_heads = self.total_heads
        self._q = q_gm
        self._qr = query_rope_gm
        self._kr = key_rope_gm
        self.split_rope = key_rope_gm is not None
        self.q_cols = D if const_expr(self.split_rope) else D_QK
        self.kv_row_bytes = self.q_cols * 2
        self.pa_sides = 2 if const_expr(self.split_rope) else 1
        self._sinks = sinks_gm
        self._out = out_gm
        self._lse = softmax_lse
        self._ori_topk_length = ori_topk_length

        self._cu_q = cu_seqlens_q
        self._q_s1 = q_s1
        self._q_actual_provided = q_actual_provided
        self._dynamic_flags = dynamic_flags
        self._actual_kv = actual_kv_gm
        self._sparse_mode = sparse_mode

        self._pa_phys, self._pa_bt = pa_phys_gm, pa_bt_gm
        self._ori_idx = ori_idx_gm
        if const_expr(_addr_vec_mode() != "off"):
            self.pa_rows = pa_rows
            self.pa_window = pa_window
            self.pa_narrow = _PA_NARROW_OVERRIDE
            self.pa_cols = _addr_tab_w(self._ori_idx.shape[1])
            self.pa_bt_width = max(64, ((self._pa_bt.shape[1] + 7) // 8) * 8)
            self.pa_index_offset = self.pa_bt_width
            self.pa_length_offset = self.pa_index_offset + ((pa_rows * pa_window + 7) // 8) * 8
            self.pa_input_ring = RingBuffer(MemLoc.UB, dtypes.int32, make_layout((1, _PA_INPUT_ELEMS)), depth=2)
            self.pa_output_ring = RingBuffer(MemLoc.UB, dtypes.int64, make_layout((1, _PA_OUTPUT_ELEMS)), depth=2)
            self._addr_tab = addr_ws_gm.view(dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64).view(self._ori_idx.shape[0], self.pa_sides * self.pa_cols)

        # ASC arch35 InitCalcParamsEach: each query is one basic task (S2 is
        # not a scheduling weight). Split-G pairs share the same query interval.
        # Fixed ceil-sized chunks differ from metadata's quotient/remainder plan.
        total_rows = dtypes.int64(0)
        if (self._dynamic_flags % 2) != 0:
            total_rows = dtypes.int64(self._ori_idx.shape[0])
        else:
            total_rows = _i64(self._cu_q, 0, self._b_rt - 1)
        logical_cores = (ws_gm.shape[0] // _LAUNCH_BYTES_PER_CORE) // self.head_groups
        rows_per_core = (total_rows + logical_cores - 1) // logical_cores
        logical_core = self.block_idx // self.head_groups
        self._m_start = min(logical_core * rows_per_core, total_rows)
        m_end = min(self._m_start + rows_per_core, total_rows)
        row_count = m_end - self._m_start
        bn2_start = self._batch_of(self._m_start)
        bn2_end = self._batch_of(m_end)
        if const_expr(_addr_vec_mode() != "off"):
            if not is_aic():
                self.pa_precompute(row_count)
            if const_expr(self.head_groups == 2):
                global_sync_all(flag_ids=(10, 11, 12))
            else:
                if is_aic():
                    cube_sync_intra_wait(PIPE.MTE1, 15)
                    cube_sync_intra_wait(PIPE.MTE1, 31)
                    cube_sync_block_arrive(PIPE.MTE1, 9, mode=2)
            onchip_rewind(reset_sync_id=False)

        self._setup_main_ub()

        if is_aic():
            self.pipeline_cube(row_count)
        else:
            self.pipeline_vector(row_count)

        # Empty queries never enter the delay line. Write their outputs after
        # draining so the shared output buffer cannot disturb pending PVs.
        for m_seq in range(0, row_count):
            m_idx = self._m_idx(m_seq)
            if self._n_end_rt(m_idx) == 0:
                if const_expr(self.general_heads):
                    start = m_idx * self.total_heads + self.vec_head_start
                    self.vector.empty_general(
                        self._out, start, self._lse, (self._dynamic_flags // 2) % 2
                    )
                else:
                    o_tile = tile_slice(
                        self._out,
                        (self.tile_cube_m, self.tile_d),
                        (self._q_tile(m_seq), 0),
                    )
                    lse_base = (
                        self._q_tile(m_seq) * 2 + self.subblock_idx
                        if const_expr(self._lse is not None)
                        else None
                    )
                    self.vector.finalize_empty(
                        o_tile, self._lse, lse_base, (self._dynamic_flags // 2) % 2,
                        self._sinks is not None, self._query_visible(self._m_idx(m_seq)) > 0
                    )

    @jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        if const_expr(self.total_heads == 96):
            self._ori_l2_hint = dtypes.int32(0)
        else:
            self._ori_l2_hint = self.kv_l2_hints()
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # 两个 256 列半区分别交接，每个 channel 的前/后 32 行为累加区/部分结果。
        self.result_channels = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * tile_vec_m, 256)),
                depth=1,
                data_format="nd",
            )
            for half in range(2)
        ]
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((tile_vec_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.p_out = Buffer(
            MemLoc.UB, _q_storage_dtype(), make_layout(((tile_vec_m + 1) * tile_n,))
        )
        self.vector = Vector(
            tile_vec_m,
            tile_n,
            self.tile_d,
            self.subblock_idx,
            sinks_span=self.sinks_span,
        )

        self.vector.general_heads = self.general_heads
        self.vector.valid_heads = self.valid_vec_heads
        if const_expr(self.general_heads and self._sinks is not None):
            if self.valid_vec_heads > 0:
                mem_copy(
                    self.vector.sinks_ub[0:1, 0 : self.valid_vec_heads],
                    self._sinks[
                        0:1,
                        self.vec_head_start : self.vec_head_start
                        + self.valid_vec_heads,
                    ],
                )
        elif const_expr(self._sinks is not None):
            mem_copy(
                tile_slice(self.vector.sinks_ub, (1, self.sinks_span), (0, 0)),
                tile_slice(
                    self._sinks,
                    (1, self.sinks_span),
                    (0, self._head_group * 2 + self.subblock_idx),
                ),
            )

        # The existing scalar PA path accepts runtime page sizes and does not
        # allocate an on-chip buffer proportional to the block-table capacity.
        ch_rows = _TILE_ROWS
        self._raw_rows = 16 if tile_vec_m in (24, 32) else 32
        # N64/N96/N128 use three 16-row raw slots.
        # The tile_vec_m=16 specialization retains its original prefetch schedule.
        self.raw_kv_ring = RingBuffer(
            MemLoc.UB,
            _q_storage_dtype(),
            make_layout((self._raw_rows, _COMBINE_DIM)),
            depth=3 if tile_vec_m in (16, 24, 32) else 2,
        )
        # DMA and VF share one typed 576-column RingBuffer.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = RingBuffer(
            MemLoc.UB,
            _q_storage_dtype(),
            make_layout((D_QK // 16, self._v0_rows + 1, 16)),
            depth=2 if tile_vec_m in (24, 32) else 1,
        )

    # m_seq is core-local; m_idx is global. Tick increases across queries.
    # Gather and softmax use the same valid sparse prefix.
    # S2 start values are sparse-index column offsets, not token values.

    def _m_idx(self, m_seq: int):
        # Map the local query index using the kernel-computed query start.
        return self._m_start + m_seq

    def _q_tile(self, m_seq: int):
        return self._m_idx(m_seq) * self.head_groups + self._head_group

    @jit
    def _bsnd_query_length(self, batch: int):
        # None actualQ uses storage S1; the placeholder values are never read.
        length = dtypes.int64(self._q_s1)
        if self._q_actual_provided != 0:
            length = _i64(self._cu_q, 0, batch)
        return length

    @jit
    def _batch_of(self, m_idx: int):
        result = dtypes.int64(0)
        if (self._dynamic_flags % 2) != 0:
            result = m_idx // dtypes.int64(self._q_s1)
        else:
            lo, hi = dtypes.int64(0), dtypes.int64(self._b_rt)
            while lo < hi:
                mid = (lo + hi) // 2
                take = _i64(self._cu_q, 0, mid) <= m_idx
                lo = mid + 1 if take else lo
                hi = hi if take else mid
            result = lo
        return result

    @jit
    def _bound_after(self, batch: int, b_last: int):
        bound = dtypes.int64(_ADDR_M_INF)
        if batch < b_last:
            if (self._dynamic_flags % 2) != 0:
                bound = (batch + 1) * dtypes.int64(self._q_s1)
            else:
                bound = _i64(self._cu_q, 0, batch)
        return bound

    @jit
    def _ori_valid_w(self, m_idx: int):
        return self._ori_width_for_batch(m_idx, self._batch_of(m_idx))

    @jit
    def _ori_width_for_batch(self, m_idx: int, batch: int):
        # Move the former AICPU length normalization into the attention kernel.
        # Queries with an empty causal window still own a scheduling task and
        # are zeroed after the original pipeline drains.
        limit = dtypes.int64(self._ori_idx.shape[1])
        visible = _i64(self._actual_kv, batch)
        if (self._dynamic_flags % 2) != 0:
            q_position = m_idx - batch * dtypes.int64(self._q_s1)
            q_length = self._bsnd_query_length(batch)
            if self._sparse_mode == 3:
                visible = visible - q_length + q_position + 1
            # Keep all storage tasks; actualQ padding and mask-empty rows drain to zero.
            if q_position >= q_length:
                visible = dtypes.int64(0)
        elif self._sparse_mode == 3:
            q_begin = dtypes.int64(0)
            if batch > 0:
                q_begin = _i64(self._cu_q, 0, batch - 1)
            q_end = _i64(self._cu_q, 0, batch)
            visible = visible - (q_end - q_begin) + (m_idx - q_begin) + 1
        limit = min(limit, visible)
        if const_expr(self._ori_topk_length is not None):
            limit = min(limit, _i64(self._ori_topk_length, m_idx))
        limit = max(limit, dtypes.int64(0))
        if limit > 0:
            if _i64(self._ori_idx, m_idx, limit - 1) < 0:
                lo, hi = dtypes.int64(0), limit
                while lo < hi:
                    mid = (lo + hi) // 2
                    missing = _i64(self._ori_idx, m_idx, mid) < 0
                    hi = mid if missing else hi
                    lo = lo if missing else mid + 1
                limit = lo
        return limit

    @jit
    def _addr_write_effective_lengths(self, lens, first, nr, batch):
        # Existing address UB owns a length lane per staged row. Populate it on
        # device; retain vectorized page/address arithmetic and the same buffers.
        for row in range(nr):
            width = dtypes.int32(self._ori_width_for_batch(first + row, batch))
            with vf(mode="simd"):
                one, _ = rr.update_mask(1, elem_bits=32)
                value = rr.vdups(width, dtypes.int32)
                # Width rows are 4B apart, so StoreAlign is invalid after row0.
                cursor = rr.vstore_unalign_begin(lens)
                packed = rr.vsqueeze_and_storeunalign_init(value, mask=one)
                rr.vsqueeze_and_storeunalign(lens, row, packed, cursor)
                rr.vsqueeze_and_storeunalign_finalize(lens, row, cursor)

    def _ori_tiles_rt(self, m_idx: int):
        w = self._ori_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    def _n_end_rt(self, m_idx: int):
        return self._ori_tiles_rt(m_idx)

    @jit
    def _kv_nd_to_nz_vf(self, raw, out, valid_rows):
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            tail, _ = rr.update_mask(64, elem_bits=16)
            for row in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(valid_rows), dtypes.int32(1), unroll=1
            ):
                for col in range_constexpr(4):
                    value = rr.vload_strided(raw, row * 576 + col * 128, full, block_stride=1, repeat_stride=0)
                    self._v0_store(out, row, col * 128, value, full)
                value = rr.vload_strided(raw, row * 576 + 512, tail, block_stride=1, repeat_stride=0)
                self._v0_store(out, row, 512, value, tail)
            padded_rows = (dtypes.int32(valid_rows) + 15) // 16 * 16
            # PV consumes complete 16-token groups. Clear their inactive rows.
            zero = rr.vdups(0.0, _q_storage_dtype(), mask=full)
            for row in cannbotdsl.range(
                dtypes.int32(valid_rows), padded_rows, dtypes.int32(1), unroll=1
            ):
                for col in range_constexpr(4):
                    self._v0_store(out, row, col * 128, zero, full)
                self._v0_store(out, row, 512, zero, tail)

    def _v0_store(self, out, i, col, val, mask):
        # i is the token row and col the D column; offsets use BF16 elements.
        # NZ(rows+1): each face includes one padding row to retain bank skew.
        # All stores retain the original per-row BF16 conversion and feature order.
        rr.vstore_strided(
            out,
            (col // 16) * ((self._v0_rows + 1) * _NZ_ROW) + i * _NZ_ROW,
            val,
            mask,
            block_stride=self._v0_rows + 1,
            repeat_stride=0,
        )

    @jit
    def kv_l2_hints(self):
        ori_hint = dtypes.int32(0)
        # Bound selected KV bytes from existing shapes; promote before multiplying.
        selected_kv_upperbound_bytes = min(
            dtypes.int64(self._ori_idx.shape[0]) * dtypes.int64(self._ori_idx.shape[1]),
            dtypes.int64(self._pa_phys.shape[0]) * dtypes.int64(self._pa_phys.shape[1]),
        ) * dtypes.int64(KV_ROW_BYTES_ORI)
        if selected_kv_upperbound_bytes >= dtypes.int64(_KV_NOALLOC_THRESHOLD_BYTES):
            # For a large upper bound, require at most one query in every batch.
            if self._ori_idx.shape[0] <= 1:
                ori_hint = dtypes.int32(4)
            elif dtypes.int64(self._ori_idx.shape[0]) <= dtypes.int64(self._b_rt):
                longest_q = dtypes.int64(0)
                for batch in range(self._b_rt):
                    q_span = dtypes.int64(0)
                    if (self._dynamic_flags % 2) != 0:
                        q_span = self._bsnd_query_length(batch)
                    else:
                        q_begin = dtypes.int64(0)
                        if batch > 0:
                            q_begin = _i64(self._cu_q, 0, batch - 1)
                        q_span = _i64(self._cu_q, 0, batch) - q_begin
                    longest_q = max(longest_q, q_span)
                if longest_q <= 1:
                    ori_hint = dtypes.int32(4)
        return ori_hint

    @jit
    def _fragment_rows(self, half, chunk_start, actual_n):
        if const_expr(self.general_heads):
            return self._raw_rows
        row_start = half * 64 + self.subblock_idx * 32 + chunk_start * 16
        return max(0, min(self._raw_rows, actual_n - row_start))

    @jit
    def gather_batch(self, raw_half, half, kv_pool, blk_table, blk_size,
                     s2_start: int, valid_rows, actual_n, idx_tab=None, idx_row=None, batch=None, chunk_start=0):
        raw_bytes = reinterpret(raw_half, dtype=dtypes.uint8, layout=make_layout((self._raw_rows, 1152)))
        row_bytes = self.kv_row_bytes
        key_bytes = kv_pool.view((kv_pool.shape[0]-1)*kv_pool.stride[0] + blk_size*row_bytes)
        if const_expr(self.split_rope):
            rope_bytes = self._kr.view((self._kr.shape[0]-1)*self._kr.stride[0] + blk_size*KV_ROW_BYTES_ROPE)
        full_chunks = valid_rows // 4
        fragment_start = s2_start + half * 64 + self.subblock_idx * 32 + chunk_start * 16
        for chunk in range(full_chunks):
            key_addrs = []
            pair_key_lo = []
            pair_key_hi = []
            rope_addrs = []
            pair_rope_lo = []
            pair_rope_hi = []
            all_pairs_ok = dtypes.int32(1)
            for pair in range_constexpr(2):
                c0 = fragment_start + chunk * 4 + pair * 2
                c1 = c0 + 1
                if const_expr(self.general_heads):
                    c0 = min(c0, s2_start + actual_n - 1)
                    c1 = min(c1, s2_start + actual_n - 1)
                a0, a1 = dtypes.int64(0), dtypes.int64(0)
                if const_expr(self.split_rope):
                    r0, r1 = dtypes.int64(0), dtypes.int64(0)
                if const_expr(_addr_vec_mode() != "off"):
                    a0, a1 = self.pa_load_pair(idx_row, c0, c1, 0)
                    if const_expr(self.split_rope):
                        r0, r1 = self.pa_load_pair(idx_row, c0, c1, self.pa_cols)
                else:
                    i0, i1 = _i64(idx_tab, idx_row, c0), _i64(idx_tab, idx_row, c1)
                    p0, o0 = self.kvcache.pa_blk_off(blk_table, i0, batch, blk_size)
                    p1, o1 = self.kvcache.pa_blk_off(blk_table, i1, batch, blk_size)
                    a0, a1 = p0*kv_pool.stride[0]+o0*row_bytes, p1*kv_pool.stride[0]+o1*row_bytes
                    if const_expr(self.split_rope):
                        r0 = p0*self._kr.stride[0]+o0*KV_ROW_BYTES_ROPE
                        r1 = p1*self._kr.stride[0]+o1*KV_ROW_BYTES_ROPE
                ka, kb = min(a0, a1), max(a0, a1)
                kgap = kb-ka-row_bytes
                key_addrs.append(a0)
                key_addrs.append(a1)
                pair_key_lo.append(ka)
                pair_key_hi.append(kb)
                if const_expr(self.split_rope):
                    # Apply the NoPE token permutation to the RoPE rows.
                    ra = r0 if a0 <= a1 else r1
                    rb = r1 if a0 <= a1 else r0
                    rgap = rb-ra-KV_ROW_BYTES_ROPE
                    rope_addrs.append(r0)
                    rope_addrs.append(r1)
                    pair_rope_lo.append(ra)
                    pair_rope_hi.append(rb)
                    all_pairs_ok = all_pairs_ok if kgap >= 0 and kgap <= _DMA_SOURCE_STRIDE_MAX_BYTES and rgap >= 0 and rgap <= _DMA_SOURCE_STRIDE_MAX_BYTES else dtypes.int32(0)
                else:
                    all_pairs_ok = all_pairs_ok if kgap >= 0 and kgap <= _DMA_SOURCE_STRIDE_MAX_BYTES else dtypes.int32(0)
            all_pairs_ok = dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            if all_pairs_ok != 0:
                for pair in range_constexpr(2):
                    row = chunk * 4 + pair * 2
                    ka,kb = pair_key_lo[pair],pair_key_hi[pair]
                    mem_copy(raw_bytes[row:row+2, 0:row_bytes],
                             (key_bytes[ka:ka+row_bytes,].view(1,row_bytes), key_bytes[kb:kb+row_bytes,].view(1,row_bytes)),
                             copy_options(l2_cache_ctl=self._ori_l2_hint))
                    if const_expr(self.split_rope):
                        dma_ra, dma_rb = pair_rope_lo[pair], pair_rope_hi[pair]
                        mem_copy(raw_bytes[row:row+2, row_bytes:1152],
                                 (rope_bytes[dma_ra:dma_ra+KV_ROW_BYTES_ROPE,].view(1,KV_ROW_BYTES_ROPE),
                                  rope_bytes[dma_rb:dma_rb+KV_ROW_BYTES_ROPE,].view(1,KV_ROW_BYTES_ROPE)),
                                 copy_options(l2_cache_ctl=self._ori_l2_hint))
            else:
                for lane in range_constexpr(4):
                    row = chunk * 4 + lane
                    ka = key_addrs[lane]
                    mem_copy(raw_bytes[row:row+1, 0:row_bytes], key_bytes[ka:ka+row_bytes,].view(1,row_bytes),
                             copy_options(l2_cache_ctl=self._ori_l2_hint))
                    if const_expr(self.split_rope):
                        single_ra = rope_addrs[lane]
                        mem_copy(raw_bytes[row:row+1, row_bytes:1152], rope_bytes[single_ra:single_ra+KV_ROW_BYTES_ROPE,].view(1,KV_ROW_BYTES_ROPE),
                                 copy_options(l2_cache_ctl=self._ori_l2_hint))

        # Fewer than four rows remain. These copies use only live indices.
        for row in range(full_chunks * 4, valid_rows):
            col = fragment_start + row
            ka = dtypes.int64(0)
            if const_expr(self.split_rope):
                tail_ra = dtypes.int64(0)
            if const_expr(_addr_vec_mode() != "off"):
                ka = dtypes.int64(self._addr_tab[idx_row, col])
                if const_expr(self.split_rope):
                    tail_ra = dtypes.int64(self._addr_tab[idx_row, self.pa_cols + col])
            else:
                index = _i64(idx_tab, idx_row, col)
                page, off = self.kvcache.pa_blk_off(blk_table, index, batch, blk_size)
                ka = page * kv_pool.stride[0] + off * row_bytes
                if const_expr(self.split_rope):
                    tail_ra = page * self._kr.stride[0] + off * KV_ROW_BYTES_ROPE
            mem_copy(raw_bytes[row:row+1, 0:row_bytes], key_bytes[ka:ka+row_bytes,].view(1,row_bytes),
                     copy_options(l2_cache_ctl=self._ori_l2_hint))
            if const_expr(self.split_rope):
                mem_copy(raw_bytes[row:row+1, row_bytes:1152], rope_bytes[tail_ra:tail_ra+KV_ROW_BYTES_ROPE,].view(1,KV_ROW_BYTES_ROPE),
                         copy_options(l2_cache_ctl=self._ori_l2_hint))


    @jit
    def copy_kv_nz_batch(self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, valid_rows, chunk_start=0):
        # Consume the raw slot; chunk_start positions a 16-row N96 subtile in L1.
        subtile_rows = self._v0_rows
        for chunk in range_constexpr(self._raw_rows // self._v0_rows):
            v0_out = self._v0_out.next_write()
            rslot_bytes = tile_slice(
                raw_half, (self._v0_rows, _COMBINE_DIM), (chunk, 0)
            )

            rows = max(0, min(subtile_rows, valid_rows - chunk * subtile_rows))
            self._kv_nd_to_nz_vf(rslot_bytes, v0_out, rows)

            # NZ faces become one regular strided UB-to-L1 copy.
            src = reinterpret(
                v0_out,
                layout=make_layout(
                    (D_QK // 16, subtile_rows * 16),
                    stride=((self._v0_rows + 1) * _NZ_ROW, 1),
                ),
            )
            lt = self.subblock_idx * (2 * _TILE_ROWS // self._v0_rows) + chunk + chunk_start
            if half == 0:
                l1_nd = reinterpret(
                    kv_lower_rows_l1,
                    layout=make_layout((D_QK // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D_QK // 16, subtile_rows * 16), (0, lt))
                self._copy_kv_nz_fragment(dst, src, rows)
            else:
                l1_nd = reinterpret(
                    kv_upper_rows_l1,
                    layout=make_layout((D_QK // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D_QK // 16, subtile_rows * 16), (0, lt))
                self._copy_kv_nz_fragment(dst, src, rows)

    @jit
    def _copy_kv_nz_fragment(self, dst, src, rows):
        if const_expr(self.general_heads):
            mem_copy(dst, src)
        elif rows > 0:
            mem_copy(dst, src)
        else:
            # Keep an MTE3 transaction for the shared lower/upper KV ring.
            mem_copy(dst[None, 0:16], src[None, 0:16])

    @jit
    def _query_visible(self, m_idx):
        batch = self._batch_of(m_idx)
        # An actual mode-0 query may normalize over the sink with zero KV.
        visible = max(_i64(self._actual_kv, batch), dtypes.int64(self._sparse_mode == 0))
        if (self._dynamic_flags % 2) != 0:
            position = m_idx - batch * dtypes.int64(self._q_s1)
            q_length = self._bsnd_query_length(batch)
            if self._sparse_mode == 3:
                visible = visible - q_length + position + 1
            if position >= q_length:
                visible = dtypes.int64(0)
        elif self._sparse_mode == 3:
            start = dtypes.int64(0)
            if batch > 0:
                start = _i64(self._cu_q, 0, batch - 1)
            end = _i64(self._cu_q, 0, batch)
            visible = visible - (end - start) + (m_idx - start) + 1
        return visible

    @jit
    def pa_load_group(self, first, nr, batch, col):
        slot = self.pa_input_ring.next_write()
        bt = _pa_input_view(slot, 0, self._pa_bt.shape[1])
        mem_copy(bt, self._pa_bt[batch:batch+1, 0:self._pa_bt.shape[1]])
        width = self._ori_idx.shape[1]
        if self.pa_window == width:
            sp = _pa_input_view(slot, self.pa_index_offset, nr * width)
            mem_copy(sp, self._ori_idx[first:first+nr, 0:width].view(1, nr * width))
        lengths = _pa_input_view(slot, self.pa_length_offset, 24)
        for row in range(nr):
            valid = self._ori_width_for_batch(first + row, batch)
            count = max(dtypes.int64(0), min(dtypes.int64(self.pa_window), valid-col))
            lengths[0, row] = dtypes.int32(count)
            if self.pa_window != width:
                copy_cols = min(dtypes.int64(self.pa_window), width-col)
                if count > 0:
                    sp = _pa_input_view(slot, self.pa_index_offset + row*self.pa_window, copy_cols)
                    mem_copy(sp, self._ori_idx[first+row:first+row+1, col:col+copy_cols])

    def pa_store_byte_offsets(self, out, offset, page, in_page,
                              stride_low, stride_high, row_bytes, mask):
        page = rr.vreinterpret(page, dtypes.uint32)
        row_offset = rr.vmuls(in_page, row_bytes, mask=mask)
        if const_expr(self.pa_narrow):
            value = rr.vadd(rr.vmul(page, stride_low, mask=mask), row_offset, mask=mask)
            rr.vstore(out, offset, value, mask)
        else:
            low, high = rr.vmull(page, stride_low, dtypes.uint32, mask=mask)
            carry, low = rr.vaddco(low, row_offset, mask=mask)
            unused, high = rr.vaddc(high, rr.vmul(page, stride_high, mask=mask), carry, mask=mask)
            rr.vstore_interleave(out, offset*2, low, high)

    @jit
    def pa_compute_store_group(self, first, nr, col):
        slot = self.pa_input_ring.next_read()
        out = self.pa_output_ring.next_write()
        words = reinterpret(out, dtype=dtypes.uint32, layout=make_layout((1, _PA_OUTPUT_ELEMS*2)))
        sp = _pa_input_view(slot, self.pa_index_offset, self.pa_rows*self.pa_window)
        lengths = _pa_input_view(slot, self.pa_length_offset, 24)
        bt = _pa_input_view(slot, 0, self.pa_bt_width)
        win = dtypes.int32(self.pa_window)
        win_cols = (win+127)//128*128
        cols = win_cols * self.pa_sides
        page_size = dtypes.uint32(self._pa_bs_rt)
        reciprocal = dtypes.uint32((dtypes.int64(4294967296)+self._pa_bs_rt-1)//self._pa_bs_rt)
        ks = dtypes.int64(self._pa_phys.stride[0])
        klo, khi = dtypes.uint32(ks), dtypes.uint32(ks//4294967296)
        if const_expr(self.split_rope):
            rs = dtypes.int64(self._kr.stride[0])
            rlo, rhi = dtypes.uint32(rs), dtypes.uint32(rs//4294967296)
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            lane = rr.varange(0, dtypes.uint32)
            kl = rr.vdups(klo, dtypes.uint32)
            kh = rr.vdups(khi, dtypes.uint32)
            if const_expr(self.split_rope):
                rl = rr.vdups(rlo, dtypes.uint32)
                rh = rr.vdups(rhi, dtypes.uint32)
            for row in cannbotdsl.range(dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1):
                length = rr.vload_broadcast(lengths, row)
                active = rr.vgts(length, 0, mask=mask)
                last = rr.vreinterpret(rr.vadds(rr.vmaxs(length, 1, mask=mask), -1, mask=mask), dtypes.uint32)
                for chunk in cannbotdsl.range(dtypes.int32(0), win_cols//64, dtypes.int32(1), unroll=1):
                    column = rr.vmin(rr.vadds(lane, chunk*64, mask=mask), last, mask=mask)
                    source = rr.vadds(column, row*win, mask=mask)
                    raw = rr.vgather(sp, source, mask=active)
                    logical = rr.vreinterpret(rr.vmaxs(raw, 0, mask=mask), dtypes.uint32)
                    logical = rr.vselect(logical, rr.vdups(0, dtypes.uint32), cond_mask=active)
                    page = logical
                    in_page = rr.vdups(0, dtypes.uint32)
                    if page_size != dtypes.uint32(1):
                        unused, page = rr.vmull(logical, rr.vdups(reciprocal, dtypes.uint32), dtypes.uint32, mask=mask)
                        product = rr.vmuls(page, page_size, mask=mask)
                        page = rr.vselect(rr.vsub(page, rr.vdups(1,dtypes.uint32), mask=mask), page, cond_mask=rr.vgt(product,logical,mask=mask))
                        in_page = rr.vsub(logical,rr.vmuls(page,page_size,mask=mask),mask=mask)
                    physical = rr.vgather(bt,page,mask=active)
                    physical = rr.vselect(rr.vreinterpret(physical,dtypes.uint32),rr.vdups(0,dtypes.uint32),cond_mask=active)
                    self.pa_store_byte_offsets(words,row*cols+chunk*64,physical,in_page,kl,kh,self.kv_row_bytes,mask)
                    if const_expr(self.split_rope):
                        self.pa_store_byte_offsets(words,row*cols+win_cols+chunk*64,physical,in_page,rl,rh,KV_ROW_BYTES_ROPE,mask)
        ready = self.pa_output_ring.next_read()
        source = reinterpret(ready, dtype=dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64, layout=make_layout((nr, cols)))
        if self.pa_window == self._ori_idx.shape[1]:
            mem_copy(self._addr_tab[first:first+nr, 0:self.pa_sides*self.pa_cols], source)
        else:
            count = min(dtypes.int64(win_cols), self.pa_cols-col)
            mem_copy(self._addr_tab[first:first+nr,col:col+count],source[0:nr,0:count])
            if const_expr(self.split_rope):
                mem_copy(self._addr_tab[first:first+nr,self.pa_cols+col:self.pa_cols+col+count],source[0:nr,win_cols:win_cols+count])

    @jit
    def pa_precompute(self, m_count):
        worker = dtypes.int64(self._head_group*2+self.subblock_idx)
        workers = 2*self.head_groups
        per, tail = m_count//workers, m_count%workers
        current = per*worker+min(worker,tail)
        end = current+per+(dtypes.int64(1) if worker<tail else dtypes.int64(0))
        while current < end:
            first = self._m_idx(current)
            batch = self._batch_of(first)
            bound = self._bound_after(batch,dtypes.int64(self._b_rt))
            nr = min(dtypes.int64(self.pa_rows), min(end-current,bound-first))
            col = dtypes.int64(0)
            while col < self._ori_idx.shape[1]:
                self.pa_load_group(first,nr,batch,col)
                self.pa_compute_store_group(first,nr,col)
                col = col+self.pa_window
            current = current+nr
        if const_expr(self.head_groups == 2):
            vec_sync_all()
        else:
            vec_sync_intra_arrive(PIPE.MTE3,15)
            vec_sync_block_wait(PIPE.S,9,mode=2)

    @jit
    def pa_load_pair(self, row, col0, col1, side):
        a0, a1 = dtypes.int64(0), dtypes.int64(0)
        if const_expr(self.pa_narrow):
            if col0 % 2 == 0 and col1 == col0+1:
                packed = self._addr_tab.view(dtypes.uint64).view(self._ori_idx.shape[0],self.pa_sides*self.pa_cols//2)[row,(side+col0)//2]
                a0 = dtypes.int64(dtypes.uint32(packed))
                a1 = dtypes.int64(packed//dtypes.uint64(4294967296))
            else:
                a0 = dtypes.int64(self._addr_tab[row,side+col0])
                a1 = dtypes.int64(self._addr_tab[row,side+col1])
        else:
            a0 = dtypes.int64(self._addr_tab[row,side+col0])
            a1 = dtypes.int64(self._addr_tab[row,side+col1])
        return a0,a1


    @jit
    def gather_kv(self, m_seq: int, n, half, actual_n):
        # 每次选择一个32-token原始KV槽，保持原有生产游标。
        raw_half = self.raw_kv_ring.next_write()
        m_idx = self._m_idx(m_seq)
        # Only scalar addressing needs a per-tile batch lookup.
        batch = None
        if const_expr(_addr_vec_mode() == "off"):
            batch = self._batch_of(m_idx)

        self.gather_batch(
            raw_half,
            half,
            self._pa_phys,
            self._pa_bt,
            self._pa_bs_rt,
            n * self.tile_n,
            self._fragment_rows(half, 0, actual_n),
            actual_n,
            idx_tab=self._ori_idx,
            idx_row=m_idx,
            batch=batch,
        )

    @jit
    def stage_kv_nz(self, half, actual_n, kv_lower_rows_l1, kv_upper_rows_l1):
        # 每半块消费一次原始KV槽，保持原有流水顺序。
        raw_half = self.raw_kv_ring.next_read()
        self.copy_kv_nz_batch(raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1,
                              self._fragment_rows(half, 0, actual_n))

    @jit
    def gather_stage16(self, m_seq, n, half, actual_n, lower, upper):
        m_idx = self._m_idx(m_seq)
        batch = None
        if const_expr(_addr_vec_mode() == "off"):
            batch = self._batch_of(m_idx)
        for chunk in range(2):
            rows = self._fragment_rows(half, chunk, actual_n)
            raw = self.raw_kv_ring.next_write()
            self.gather_batch(raw, half, self._pa_phys, self._pa_bt, self._pa_bs_rt,
                              n*self.tile_n, rows, actual_n, idx_tab=self._ori_idx,
                              idx_row=m_idx, batch=batch, chunk_start=chunk)
            ready = self.raw_kv_ring.next_read()
            self.copy_kv_nz_batch(ready, half, lower, upper, rows, chunk_start=chunk)

    @jit
    def stage_softmax(
        self,
        tick: int,
        is_first: int,
        job: int,
        is_last: int,
        score,
        p_l1_write,
        actual_n,
    ):
        if actual_n == self.tile_n:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    True,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
        else:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    True,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
        p_groups = 8 if const_expr(self.general_heads) else (actual_n + 15) // 16
        if const_expr(self.general_heads):
            for p_half in range_constexpr(2):
                # Each P ring still needs a write when its half has no live group.
                groups = max(1, min(4, p_groups - p_half * 4))
                for head in range(self.valid_vec_heads):
                    src = reinterpret(
                        self.p_out,
                        layout=make_layout(
                            (groups, 16), stride=((self.tile_vec_m + 1) * 16, 1)
                        ),
                        offset=(p_half * 4 * (self.tile_vec_m + 1) * 16 + head * 16)
                        * 2,
                        data_format="nd",
                    )
                    offset = (self.subblock_idx * self.vec_heads + head) * 16
                    target = reinterpret(
                        p_l1_write[p_half],
                        layout=make_layout(
                            (groups, 16), stride=(((self.tile_cube_m + 15) // 16) * 256, 1)
                        ),
                        offset=offset * 2,
                        data_format="nd",
                    )
                    mem_copy(target, src)

        else:
            source = self.p_out.view(self.tile_n // 16, (self.tile_vec_m + 1) * 16)
            for p_half in range_constexpr(2):
                src = source[p_half * 4 : p_half * 4 + 4, 0 : self.tile_vec_m * 16]
                dst = tile_slice(
                    reinterpret(
                        p_l1_write[p_half],
                        layout=make_layout(
                            (4, ((self.tile_cube_m + 15) // 16 * 16) * 16)
                        ),
                        data_format="nd",
                    ),
                    (4, self.tile_vec_m * 16),
                    (0, self.subblock_idx),
                )
                groups = max(1, min(4, p_groups - p_half * 4))
                mem_copy(dst[0:groups, None], src[0:groups, None])
        if is_last == 1:
            self.vector.finalize_softmax_state(job, self._scale)

    def next_p(self, write):
        return (
            (
                self.matmul.p_channels[0].next_write(),
                self.matmul.p_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.p_channels[0].next_read(),
                self.matmul.p_channels[1].next_read(),
            )
        )

    def next_kv(self, write):
        return (
            (
                self.matmul.kv_channels[0].next_write(),
                self.matmul.kv_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.kv_channels[0].next_read(),
                self.matmul.kv_channels[1].next_read(),
            )
        )

    def next_result(self, write):
        lo = (
            self.result_channels[0].next_write()
            if write
            else self.result_channels[0].next_read()
        )
        hi = (
            self.result_channels[1].next_write()
            if write
            else self.result_channels[1].next_read()
        )
        return (
            tile_slice(lo, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(lo, (self.tile_vec_m, 256), (1, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (1, 0)),
        )

    @jit
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_rows):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1, valid_rows)
        self.matmul.store_s(self.qk_ub.next_write(), valid_rows)

    @jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, is_first: int, valid_rows):
        self.matmul.compute_pv_fanout(
            self.next_p(False),
            self.next_result(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            valid_rows,
        )

    @jit
    def next_query(self, m_seq, row_count):
        width = dtypes.int64(0)
        while m_seq < row_count and width == 0:
            width = self._ori_valid_w(self._m_idx(m_seq))
            m_seq = m_seq if width > 0 else m_seq + 1
        return m_seq, width

    def query_view(self, m_seq):
        start = self._m_idx(m_seq) * self.total_heads + self.head_start
        return self._q[start:start+self.tile_cube_m, 0:self.q_cols]

    def query_rope_view(self, m_seq):
        qr = None
        if const_expr(self.split_rope):
            start = self._m_idx(m_seq) * self.total_heads + self.head_start
            qr = self._qr[start:start+self.tile_cube_m, 0:64]
        return qr

    @jit
    def pipeline_cube(self, row_count):
        m_seq, width = self.next_query(dtypes.int64(0), row_count)
        if m_seq < row_count:
            self.matmul.load_q(self.query_view(m_seq), self.query_rope_view(m_seq))
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1, min(self.tile_n, width))
            active_rows = dtypes.int64(0)
            if const_expr(_addr_vec_mode() == "pipe"):
                active_rows = self._pipe_active_queries
            if active_rows <= 0:
                active_rows = dtypes.int64(0)
                for row in range(row_count):
                    active_rows += 1 if self._ori_valid_w(self._m_idx(row)) > 0 else 0
            for _ in range(active_rows):
                next_m, next_width = self.next_query(m_seq + 1, row_count)
                end = (width + self.tile_n - 1) // self.tile_n
                for n in range(end - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    qk_width = min(self.tile_n, width - (n + 1) * self.tile_n)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1, qk_width)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        1 if n == 0 else 0,
                        self.tile_n,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_m < row_count:
                    self.matmul.load_q(self.query_view(next_m), self.query_rope_view(next_m))
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1, min(self.tile_n, next_width))
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    1 if end == 1 else 0,
                    width - (end - 1) * self.tile_n,
                )
                m_seq, width = next_m, next_width

    @jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        # N96 gathers and converts current-stage 16-row chunks.
        # Only tile_vec_m=16 retains next-tile raw prefetch; math taps stay 1/3/4.
        prefetch = delay.tap(0)
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        kv_stage = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if tick >= 1 and kv_stage.n >= 0:
            if const_expr(self.tile_vec_m in (24, 32)):
                self.gather_stage16(kv_stage.m, kv_stage.n, 0, kv_stage.valid, kv_lower_rows_l1, kv_upper_rows_l1)
            else:
                if const_expr(self.tile_vec_m != 16):
                    self.gather_kv(kv_stage.m, kv_stage.n, 0, kv_stage.valid)
                self.stage_kv_nz(0, kv_stage.valid, kv_lower_rows_l1, kv_upper_rows_l1)
        if const_expr(self.tile_vec_m == 16):
            if not draining and prefetch.n >= 0:
                self.gather_kv(prefetch.m, prefetch.n, 0, prefetch.valid)
        if tick >= 3 and softmax.n >= 0:
            p_l1_write = self.next_p(True)
            self.stage_softmax(
                softmax.t,
                softmax.first,
                softmax.sum_slot,
                softmax.last,
                score,
                p_l1_write,
                softmax.valid,
            )
        if const_expr(self.tile_vec_m == 16):
            if not draining and prefetch.n >= 0:
                self.gather_kv(prefetch.m, prefetch.n, 1, prefetch.valid)
        if tick >= 1 and kv_stage.n >= 0:
            if const_expr(self.tile_vec_m in (24, 32)):
                self.gather_stage16(kv_stage.m, kv_stage.n, 1, kv_stage.valid, kv_lower_rows_l1, kv_upper_rows_l1)
            else:
                if const_expr(self.tile_vec_m != 16):
                    self.gather_kv(kv_stage.m, kv_stage.n, 1, kv_stage.valid)
                self.stage_kv_nz(1, kv_stage.valid, kv_lower_rows_l1, kv_upper_rows_l1)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 4 and update.n >= 0:
            self.vector.bind_result(results)
            if update.first == 1:
                for half in range_constexpr(2):
                    with vf(mode="simd"):
                        mask, _ = rr.update_mask(1, elem_bits=32)
                        value = rr.vload(results[half * 2], 0)
                        rr.vstore(results[half * 2], 0, value, mask)
            for half in range_constexpr(2):
                self.stage_update(
                    update.t, update.m, update.last, update.first, update.sum_slot, half
                )
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def pipeline_vector(self, row_count):
        delay = SlotMajorDelayLineGroup()
        tick = dtypes.int64(0)
        job = dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        for m_seq in range(row_count):
            ori_length = self._ori_valid_w(self._m_idx(m_seq))
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            for n in range(ori_tiles):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1 if n == ori_tiles - 1 else 0,
                    first=1 if n == 0 else 0,
                    sum_slot=job % 2,
                    valid=valid,
                    ori_tiles=ori_tiles,
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_lower_rows_l1, kv_upper_rows_l1
                )
                tick = tick + 1
            job = job + (1 if ori_tiles > 0 else 0)
        for _ in range(4):
            delay.push(
                m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, ori_tiles=0
            )
            kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                delay, tick, True, kv_lower_rows_l1, kv_upper_rows_l1
            )
            tick = tick + 1

    @jit
    def stage_update(
        self, tick: int, m_seq: int, is_last: int, is_first: int, sum_slot: int, half
    ):
        # At the final tile, normalize O and write the complete query output.
        # Empty rows bypass the pipeline and are finalized after draining.
        exp_idx = tick % 2
        sum_idx = sum_slot

        m_idx = self._m_idx(m_seq)  # noqa: F841 - preserve validated DSL binding
        o_row_tile = self._q_tile(m_seq)
        lse_tile_base = (
            (o_row_tile * (self.tile_cube_m // self.tile_vec_m) + self.subblock_idx)
            if const_expr(self._lse is not None)
            else None
        )
        # Statistics coordinates follow the actual per-Cube/per-Vec head tiles.
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, exp_idx, sum_idx, True)
            else:
                self.vector.update_o(half, False, True, exp_idx, sum_idx, True)
            if const_expr(self.general_heads):
                start = self._m_idx(m_seq) * self.total_heads + self.vec_head_start
                self.vector.finalize_general(
                    self._out,
                    start,
                    half,
                    sum_idx,
                    self._lse,
                    (self._dynamic_flags // 2) % 2,
                )
            else:
                o_tile_gm = tile_slice(
                    self._out, (self.tile_cube_m, self.tile_d), (o_row_tile, 0)
                )
                self.vector.finalize_o(
                    o_tile_gm,
                    half,
                    sum_idx,
                    lse_gm=self._lse,
                    lse_base=lse_tile_base,
                    enable_lse=(self._dynamic_flags // 2) % 2,
                )

        else:
            if is_first == 1:
                pass
            else:
                self.vector.update_o(half, False, False, exp_idx, sum_idx, False)


def _batch_consistency_enabled():
    """Enable batch consistency at torch_npu deterministic level 3.

    This selects per-row sparse KV copies instead of paired-row DMA.
    """
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (AttributeError, ImportError):
        return False


def _validate_pa_side(kv, block_table, *, name, row_bytes):
    if not isinstance(kv, torch.Tensor) or not isinstance(block_table, torch.Tensor):
        raise TypeError(
            f"Invalid input: {name} and {name}_block_table must be torch.Tensor"
        )
    if (
        kv.dtype != torch.uint8
        or kv.dim() != _TENSOR_RANK_4D
        or int(kv.shape[2]) != N2
        or int(kv.shape[-1]) != row_bytes
    ):
        side = "FP8/INT8"
        raise ValueError(
            f"Invalid input: {name} must be a uint8 [blocknum, blocksize, 1, {row_bytes}] "
            f"tensor ({side} byte view); got shape {tuple(kv.shape)}, "
            f"dtype {kv.dtype}"
        )
    if int(kv.shape[0]) <= 0 or int(kv.shape[1]) <= 0:
        raise ValueError(f"Invalid input: {name} must be non-empty")
    if (
        block_table.dtype != torch.int32
        or block_table.dim() != _TENSOR_RANK_2D
        or int(block_table.shape[0]) <= 0
        or int(block_table.shape[1]) <= 0
    ):
        raise ValueError(
            f"Invalid input: {name}_block_table must be a non-empty int32 "
            f"[batch, num_blocks] tensor"
        )
    bs = int(kv.shape[1])
    strides = tuple(kv.stride())
    page_stride = int(
        kv.stride(0)
    )  # The uint8 page stride is measured in bytes, independently of page length.
    if strides[1:] != (N2 * row_bytes, row_bytes, 1):
        raise ValueError(
            f"Invalid input: {name} only supports axis-0 non-contiguity; "
            f"page dimensions must be contiguous, got strides {strides}"
        )
    if page_stride < bs * N2 * row_bytes:
        raise ValueError(
            f"Invalid input: {name} page stride must be at least {bs * N2 * row_bytes} "
            "bytes (positive, non-overlapping pages)"
        )
    if bs > _MAX_PA_BLOCK_SIZE:
        raise ValueError("PA block size must be in 1..1024")


def _validate_indices(idx, *, name, rows):
    if not isinstance(idx, torch.Tensor) or idx.dtype != torch.int32:
        raise ValueError(f"Invalid input: {name} must be an int32 torch.Tensor")
    if (
        idx.dim() != _TENSOR_RANK_3D
        or int(idx.shape[0]) != rows
        or int(idx.shape[1]) != N2
    ):
        raise ValueError(
            f"Invalid input: {name} must be int32 with shape [T1, 1, K] "
            f"(one row per query token, {rows} rows)"
        )
    k = int(idx.shape[2])
    if k <= 0:
        raise ValueError(f"Invalid input: {name} must have at least one index column")


def _validate_lengths(x, *, name, rows):
    if x is None:
        return
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int32:
        raise ValueError(f"Invalid input: {name} must be an int32 torch.Tensor")
    if x.dim() != _TENSOR_RANK_2D or int(x.shape[0]) != rows or int(x.shape[1]) != N2:
        raise ValueError(f"Invalid input: {name} must be int32 with shape [T1, 1]")


def construct_workspace(device_tensor, addr_bytes=0):
    # Preserve the launch-grid encoding in the per-Cube workspace allocation.
    blocks = _get_cube_core_num(device_tensor.device)
    if not 0 < blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(
            f"Invalid input: core count must be in 1..{AIC_CORE_MAX_NUM}, got {blocks}"
        )
    ws_bytes = blocks * _LAUNCH_BYTES_PER_CORE
    # Allocation only: avoid a zeros device op during ACLGraph capture.
    # Append the prepass row-index table to the same device allocation.
    # The kernel writes and reads the table without host staging or H2D copies.
    return torch.empty(
        ws_bytes + addr_bytes, dtype=torch.uint8, device=device_tensor.device
    )


def _kernel_head_tile(total_heads):
    heads = (total_heads + _kernel_head_groups(total_heads) - 1) // _kernel_head_groups(
        total_heads
    )
    return heads


def _kernel_head_groups(total_heads):
    return 2 if total_heads > 64 else 1


@host
def _run_sfa(q_gm: Tensor, key_gm: Tensor,
             idx_gm: Tensor, bt_gm: Tensor, out_gm: Tensor, sinks_gm: Tensor,
             cu_q_gm: Tensor, actual_kv_gm: Tensor, workspace_gm: Tensor,
             lse_gm: Tensor, scale: dtypes.float32, consistency: dtypes.int32,
             sparse_mode: dtypes.int32, q_s1: dtypes.int32,
             q_actual_provided: dtypes.int32, flags: dtypes.int32,
             pa_rows: dtypes.int32, pa_window: dtypes.int32,
             addr_gm: Tensor = None, qr_gm: Tensor = None, kr_gm: Tensor = None):
    rows = q_gm.shape[0]*q_gm.shape[1]
    qr = qr_gm.view(rows, D_QK - D) if const_expr(qr_gm is not None) else None
    sinks = sinks_gm.view(1,q_gm.shape[1]) if const_expr(sinks_gm is not None) else None
    op = SfaKernel(_kernel_head_tile(q_gm.shape[1]), (_kernel_head_tile(q_gm.shape[1])+1)//2,
                    TILE_N, _kernel_head_groups(q_gm.shape[1]), q_gm.shape[1])
    blocks = workspace_gm.shape[0]//_LAUNCH_BYTES_PER_CORE
    op[blocks](out_gm.view(rows,D),q_gm.view(rows,q_gm.shape[2]),sinks,key_gm,bt_gm,workspace_gm,
               idx_gm.view(idx_gm.shape[0],idx_gm.shape[2]),cu_q_gm.view(1,cu_q_gm.shape[0]),
               lse_gm.view(2*lse_gm.shape[1]*lse_gm.shape[2]),None,actual_kv_gm,
               scale,consistency,sparse_mode,q_s1,q_actual_provided,flags,addr_gm,
               pa_rows,pa_window,qr,kr_gm)


def _pa_configuration(key, rope, table, indices):
    k = indices.shape[-1]
    bt = max(64, (table.shape[1]+7)//8*8)
    sides = (key,) if rope is None else (key, rope)
    span_bytes = max(
        ((tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1] * tensor.shape[-1])
        * tensor.element_size() for tensor in sides
    )
    narrow = span_bytes <= 2**32 and os.environ.get('SFA_PA_OFFSET_WIDTH', 'auto') != '64'
    size = (4 if narrow else 8) * len(sides)
    cols = _addr_tab_w(k)
    rows = min(18 if narrow else 9, (_PA_INPUT_ELEMS-bt-64)//k, 46080//(cols*size))
    window = k
    if rows < 1:
        rows = 1
        window = min(k, min(_PA_INPUT_ELEMS-bt-64,46080//size)//128*128)
    forced_window = int(os.environ.get('SFA_PA_WINDOW','0'))
    if forced_window:
        if forced_window % 128 or forced_window <= 0:
            raise ValueError('SFA_PA_WINDOW must be a positive multiple of 128')
        window = min(window,forced_window)
    if window <= 0:
        return 'off',narrow,1,128
    packed = bt+(rows*window+7)//8*8+24
    if packed > _PA_INPUT_ELEMS or rows*_addr_tab_w(window)*size > 46080:
        raise ValueError('PA staging exceeds fixed SMLA slot capacity')
    mode = 'off' if os.environ.get('SFA_PA_MODE','auto') == 'off' else 'vector'
    return mode,narrow,rows,window


def _compile_sfa(heads,dtype,has_sink,mode,narrow,split_rope):
    qtype = _q_storage_dtype()
    rows,batch = Dim('T',min=1),Dim('B',min=1)
    bs,pages = Dim('BS',min=1,max=1024),Dim('PAGES',min=1)
    k,bt = Dim('K',min=1),Dim('BT',min=1)
    ks = Dim('KS', min=1)
    ws = Dim('WS',min=_LAUNCH_BYTES_PER_CORE,multiple_of=_LAUNCH_BYTES_PER_CORE)
    q_cols = D if split_rope else D_QK
    row_bytes = q_cols * 2
    specs = [TensorSpec((rows,heads,q_cols),qtype),
             TensorSpec((pages,bs,1,row_bytes),dtypes.uint8,stride=(ks,row_bytes,row_bytes,1)),
             TensorSpec((rows,1,k),dtypes.int32),TensorSpec((batch,bt),dtypes.int32),
             TensorSpec((rows,heads,512),qtype),
             TensorSpec((heads,),dtypes.float32) if has_sink else None,
             TensorSpec((batch,),dtypes.int32),TensorSpec((batch,),dtypes.int32),
             TensorSpec((ws,),dtypes.uint8),TensorSpec((2,Dim('STATS_ROWS',min=1),heads),dtypes.float32),
             dtypes.float32,*([dtypes.int32]*7),
             TensorSpec((Dim('ADDR',min=1),),dtypes.uint8) if mode!='off' else None]
    qr_spec = TensorSpec((rows,heads,D_QK-D),qtype) if split_rope else None
    kr_spec = None
    if split_rope:
        rope_stride = Dim('RS', min=1)
        kr_spec = TensorSpec((pages,bs,1,KV_ROW_BYTES_ROPE), dtypes.uint8,
                             stride=(rope_stride,KV_ROW_BYTES_ROPE,KV_ROW_BYTES_ROPE,1))
    return cannbotdsl.compile(_run_sfa,*specs,qr_spec,kr_spec)


def _get_compiled_sfa(heads,dtype,has_sink,mode,narrow,split_rope):
    key = heads,dtype,has_sink,mode,narrow if mode != "off" else False,split_rope
    with _COMPILED_KERNEL_LOCK:
        if key not in _COMPILED_KERNELS:
            global _Q_DTYPE_OVERRIDE,_ADDR_VEC_OVERRIDE,_PA_NARROW_OVERRIDE
            old = _Q_DTYPE_OVERRIDE,_ADDR_VEC_OVERRIDE,_PA_NARROW_OVERRIDE
            _Q_DTYPE_OVERRIDE,_ADDR_VEC_OVERRIDE,_PA_NARROW_OVERRIDE = dtype,mode,narrow
            try:
                _COMPILED_KERNELS[key] = _compile_sfa(*key)
            finally:
                _Q_DTYPE_OVERRIDE,_ADDR_VEC_OVERRIDE,_PA_NARROW_OVERRIDE = old
        return _COMPILED_KERNELS[key]


def sparse_flash_attention(query,key,value,sparse_indices,scale_value,*,
                           block_table=None,actual_seq_lengths_query=None,actual_seq_lengths_kv=None,
                           query_rope=None,key_rope=None,sinks=None,sparse_block_size=1,
                           layout_query='BSND',layout_kv='BSND',sparse_mode=3,
                           pre_tokens=(1<<63)-1,next_tokens=(1<<63)-1,
                           attention_mode=2,return_softmax_lse=False):
    """Launch SFA for split (key width 512) or packed (key width 576) RoPE."""
    if layout_query not in ('BSND','TND') or layout_kv!='PA_BSND':
        raise ValueError('requires BSND/TND Q and PA_BSND KV')
    if (sparse_block_size,attention_mode)!=(1,2) or sparse_mode not in (0,3):
        raise ValueError('requires sparse_block_size=1, attention_mode=2, sparse_mode=0/3')
    if pre_tokens!=(1<<63)-1 or next_tokens!=(1<<63)-1:
        raise ValueError('pre_tokens/next_tokens must be INT64_MAX')
    if not math.isfinite(scale_value) or scale_value<=0:
        raise ValueError('scale must be finite and positive')
    if key.ndim != 4 or key.shape[2] != 1 or key.shape[3] not in (D, D_QK) or key.dtype != query.dtype:
        raise ValueError('key must be [pages,page_size,1,512 or 576] in Q dtype')
    q_cols = key.shape[-1]
    split_rope = q_cols == D
    expected_rank = 4 if layout_query == 'BSND' else 3
    if query.ndim != expected_rank or query.dtype not in (torch.bfloat16, torch.float16) or query.shape[-1] != q_cols:
        raise ValueError(f'query requires the layout rank, BF16/FP16 and {q_cols} dimensions to match key')
    heads = query.shape[-2]
    if heads not in (64, 96, 128):
        raise ValueError('requires N64/N96/N128')
    device = query.device
    if split_rope:
        if query_rope is None or query_rope.shape != query.shape[:-1] + (D_QK-D,) or query_rope.dtype != query.dtype:
            raise ValueError('query_rope must match Q with 64 features in split mode')
        if key_rope is None or key_rope.shape != key.shape[:-1] + (D_QK-D,) or key_rope.dtype != key.dtype:
            raise ValueError('key_rope must match K with 64 features in split mode')
        if value is not None and (value.shape != key.shape or value.dtype != key.dtype):
            raise ValueError('MLA value must match key shape and dtype')
        _validate_pa_side(key_rope.view(torch.uint8),block_table,name='key_rope',row_bytes=KV_ROW_BYTES_ROPE)
    else:
        if query_rope is not None or key_rope is not None:
            raise ValueError('query_rope and key_rope must be None when key has 576 packed dimensions')
        if value is not None:
            raise ValueError('packed SFA requires value=None and uses the first 512 key columns for PV')
    _validate_pa_side(key.view(torch.uint8),block_table,name='key',row_bytes=q_cols*2)
    batch=block_table.shape[0]
    s1=query.shape[1] if layout_query=='BSND' else 0
    if layout_query=='BSND' and query.shape[0]!=batch:
        raise ValueError('invalid query batch size')
    rows=query.numel()//(heads*q_cols)
    if sparse_indices.shape!=query.shape[:-2]+(1,sparse_indices.shape[-1]):
        raise ValueError('invalid sparse_indices shape')
    idx=sparse_indices.contiguous().view(rows,1,-1)
    _validate_indices(idx,name='sparse_indices',rows=rows)
    if actual_seq_lengths_kv is None or (layout_query=='TND' and actual_seq_lengths_query is None):
        raise ValueError('PA requires actualKV; TND requires cumulative actualQ')
    for name,x in [('actualQ',actual_seq_lengths_query),('actualKV',actual_seq_lengths_kv)]:
        if x is not None and (x.dtype!=torch.int32 or tuple(x.shape)!=(batch,) or x.device!=device):
            raise ValueError(name+' must be int32[B] on Q device')
    if sinks is not None and (sinks.dtype!=torch.float32 or tuple(sinks.shape)!=(heads,)):
        raise ValueError('sinks must be FP32[N1]')
    for x in (query_rope,key,key_rope,value,sparse_indices,block_table,sinks):
        if x is not None and x.device!=device:
            raise ValueError('all tensors must be on Q device')
    mode,narrow,pa_rows,window=_pa_configuration(key,key_rope,block_table,idx)
    size=(4 if narrow else 8)*(2 if split_rope else 1)
    addr_bytes=rows*_addr_tab_w(idx.shape[-1])*size if mode!='off' else 0
    whole=construct_workspace(query,addr_bytes)
    ws=whole[:-addr_bytes] if addr_bytes else whole
    addr=whole[-addr_bytes:] if addr_bytes else None
    out=torch.empty((*query.shape[:-1],512),device=device,dtype=query.dtype)
    stats=torch.empty((2,rows,heads),device=device,dtype=torch.float32) if return_softmax_lse else whole[:2*heads*4].view(torch.float32).view(2,1,heads)
    actual_q_provided=actual_seq_lengths_query is not None
    cu_q=actual_seq_lengths_query if actual_q_provided else actual_seq_lengths_kv
    dtype='float16' if query.dtype==torch.float16 else 'bfloat16'
    compiled=_get_compiled_sfa(heads,dtype,sinks is not None,mode,narrow,split_rope)
    qr=query_rope.contiguous().view(rows,heads,D_QK-D) if split_rope else None
    kr=key_rope.view(torch.uint8) if split_rope else None
    args=[query.contiguous().view(rows,heads,q_cols),
          key.view(torch.uint8),idx,block_table.contiguous(),out.view(rows,heads,512),
          sinks.contiguous() if sinks is not None else None,cu_q.contiguous(),actual_seq_lengths_kv.contiguous(),ws,stats,
          float(scale_value),int(_batch_consistency_enabled()),int(sparse_mode),s1,int(actual_q_provided),
          (1 if layout_query=='BSND' else 0)|(2 if return_softmax_lse else 0),pa_rows,window,addr,qr,kr]
    compiled(*(x for x in args if x is not None))
    global _LAST_PA_CONFIG,_LAST_ADDR_TABLE
    _LAST_PA_CONFIG=dict(mode=mode,narrow=narrow,rows=pa_rows,window=window,bytes=addr_bytes)
    _LAST_ADDR_TABLE=addr
    if not return_softmax_lse:
        empty=torch.empty((0,),device=device,dtype=torch.float32)
        return out,empty,empty
    shape=(batch,1,s1,heads) if layout_query=='BSND' else (1,rows,heads)
    return out,stats[0].view(shape),stats[1].view(shape)


def clear_caches():
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNELS.values():
            compiled.close()
        _COMPILED_KERNELS.clear()


@export("sfa")
def export_sfa():
    """Collect the 72 public profiles for both RoPE formats and N64/N96/N128."""
    import itertools
    import json

    defaults = dict(heads=64, dtype="bfloat16", has_sink=True, mode="vector", narrow=True, split_rope=False)
    profiles = [
        dict(heads=heads, dtype=dtype, has_sink=has_sink, mode=mode, narrow=narrow, split_rope=split_rope)
        for heads, dtype, has_sink, (mode, narrow), split_rope in itertools.product(
            (64, 96, 128),
            ("bfloat16", "float16"),
            (False, True),
            (("off", False), ("vector", True), ("vector", False)),
            (False, True),
        )
    ]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("sfa", profiles)
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("SFA export profiles must be a nonempty list")
    clear_caches()
    try:
        seen = set()
        for profile in profiles:
            if not isinstance(profile, dict) or set(profile) - defaults.keys():
                raise ValueError("Invalid SFA export profile fields")
            heads, dtype, has_sink, mode, narrow, split_rope = dict(defaults, **profile).values()
            if (
                type(heads) is not int or heads not in (64, 96, 128)
                or dtype not in ("bfloat16", "float16")
                or mode not in ("off", "vector")
                or type(has_sink) is not bool or type(narrow) is not bool
                or type(split_rope) is not bool
            ):
                raise ValueError(f"Invalid SFA export profile: {profile}")
            key = (heads, dtype, has_sink, mode, narrow if mode == "vector" else False, split_rope)
            if key not in seen:
                seen.add(key)
                _get_compiled_sfa(*key)
    finally:
        clear_caches()
