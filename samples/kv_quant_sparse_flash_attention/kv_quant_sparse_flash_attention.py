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
import torch

from cannbotdsl.aot import export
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


# Address precomputation preserves logical sparse-column order in both UB paths.
# Dense power-of-two pages use vector addressing; other layouts use scalar addressing.
_ADDR_VEC_OVERRIDE = None
_Q_DTYPE_OVERRIDE = None
_KV_DTYPE_OVERRIDE = None
_Q_LAYOUT_OVERRIDE = None
_ADDR_VEC_MODES = ("off", "pipe", "local")


# NZ face stride in BF16 elements; UB padding is skipped by copy-out.
_NZ_ROW = 16

# Address-prepass buffers are reclaimed after the block handshake.
# Main-loop buffers reuse UB after the address prepass.
_ADDR_COMPACT_BT = 8192
_ADDR_LOCAL_MAX_ROWS = 128
_ADDR_LOCAL_ROWS = 4
_ADDR_LOCAL_ORI_K = 2048
_ADDR_LOCAL_RESERVED_K = (
    640  # preserved layout reservation; do not compact in this cleanup
)
_ADDR_LOCAL_ORI_INDEX_OFFSET = 2 * _ADDR_COMPACT_BT * 4
_ADDR_LOCAL_RESERVED_INDEX_OFFSET = (
    _ADDR_LOCAL_ORI_INDEX_OFFSET + _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K * 4
)
_ADDR_LOCAL_ORI_LENGTH_OFFSET = (
    _ADDR_LOCAL_RESERVED_INDEX_OFFSET + _ADDR_LOCAL_ROWS * _ADDR_LOCAL_RESERVED_K * 4
)
_ADDR_LOCAL_RESERVED_LENGTH_OFFSET = _ADDR_LOCAL_ORI_LENGTH_OFFSET + 32
_ADDR_LOCAL_INPUT_ELEMS = (_ADDR_LOCAL_RESERVED_LENGTH_OFFSET + 32) // 4
_ADDR_LOCAL_OUTPUT_ELEMS = (
    _ADDR_LOCAL_ROWS * (_ADDR_LOCAL_ORI_K + _ADDR_LOCAL_RESERVED_K) // 2
)
_ADDR_BATCH_ROWS = 16
_ADDR_PIPE_BT = 8192
_ADDR_PIPE_ORI_K = 2048
# Two 86016 B input slots and two 40960 B output slots retain their existing layouts.
# Total remains 253952 B; rows per batch still follow the original capacity limits.
_ADDR_PIPE_INPUT_ELEMS = 21504
_ADDR_BATCH_DEPTH = 2
# Keep the original 40 KiB output slots; larger K reduces rows per batch.
_ADDR_PIPE_OUTPUT_ELEMS = 10240

# Compile-time shape contract.
D = 512  # V/output dimension.
D_QK = 576
N2 = 1  # KV heads; the query-to-KV head ratio is 64.
TILE_N = 128  # KV tokens per S2 task.

# ORI row: 512 FP8 E4M3FN or signed INT8 bytes, 64 Q_T rope values,
# then four inline FP32 scales (one per 128 nope values): 656 bytes total.
# Mixed-layout inputs use uint8 byte views internally; no numeric cast occurs.
KV_ROW_BYTES_ORI = 656
# Empirical midpoint for the selected-KV payload upper bound, not hardware L2
# capacity or a measured transition point.
_KV_NOALLOC_THRESHOLD_BYTES = 256 * 1024 * 1024
# Empirical prefill reuse threshold per batch; cache hints do not affect math.
_KV_L2_PREFILL_MIN_QUERIES = 128

# Preserve the existing GM bytes per Cube: its size encodes the launch grid.
# This allocation is not used for split-query partial results.
_LAUNCH_BYTES_PER_CORE = 263168

# Dequantized KV is written directly from UB to the shared L1 ring.

# Raw KV input uses a padded byte-row layout.
_ROW_BF16 = 336  # The shared raw-KV UB row stride is 672 bytes.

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

_COMBINE_DIM = _ROW_BF16 * 2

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


def _kv_storage_kind():
    """Original typed KV chooses the numerical decode of the byte carrier."""
    return _KV_DTYPE_OVERRIDE or "fp8"


def _q_storage_dtype():
    """ASC Q_T governs Q, dequantized KV, P and the final output."""
    return dtypes.float16 if _Q_DTYPE_OVERRIDE == "float16" else dtypes.bfloat16


def _addr_vec_mode():
    return _ADDR_VEC_OVERRIDE or "off"


def _query_layout_kind():
    return _Q_LAYOUT_OVERRIDE or "TND"


def _addr_vec_eligible(kv, block_table, sparse_indices):
    """Vector addresses require dense physical pages of 64, 128 or 256 rows.

    Mode-specific staging limits are checked by _select_addr_mode.
    """
    block_size = kv.shape[1]
    table_width = block_table.shape[1]
    index_width = sparse_indices.shape[2]
    if not all(isinstance(n, int) for n in (block_size, table_width, index_width)):
        return False
    return (
        block_size in (64, 128, 256) and kv.stride(0) == block_size * KV_ROW_BYTES_ORI
    )


def _addr_tab_w(k):
    """Pad logical sparse columns to a full 128-token tile in either UB mode."""
    return ((k + 127) // 128) * 128


def _addr_pipe_view(slot, begin, count):
    root = reinterpret(slot, layout=make_layout((1, _ADDR_PIPE_INPUT_ELEMS)))
    return root[0:1, begin : begin + count]


def _copy_addr_elements_from_gm(ch, gm, elem_off, count):
    mem_copy(
        reinterpret(ch, layout=make_layout((1, count))),
        gm.view(gm.shape[0] * gm.shape[1])[elem_off : elem_off + count,].view(1, count),
    )


def _copy_addr_from_gm(ch, gm, elem_off, burst_bytes):
    count = burst_bytes // 4
    mem_copy(
        reinterpret(ch, layout=make_layout((1, count))),
        gm.view(gm.shape[0] * gm.shape[1])[elem_off : elem_off + count,].view(1, count),
    )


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
    def load_q(self, q_tile_gm):
        if const_expr(self.general_heads):
            q = q_tile_gm
            if const_expr(True):
                mem_copy(
                    self.q_lower_heads_l1[0 : self.valid_heads, 0:384],
                    q[self.head_start : self.head_start + self.valid_heads, 0:384],
                    copy_options(l2_cache_ctl=4),
                )
                mem_copy(
                    self.q_upper_heads_l1[0 : self.valid_heads, 0:192],
                    q[self.head_start : self.head_start + self.valid_heads, 384:D_QK],
                    copy_options(l2_cache_ctl=4),
                )
            else:
                lower = min(self.tile_vec_m, self.valid_heads)
                upper = max(0, self.valid_heads - self.tile_vec_m)
                mem_copy(
                    self.q_lower_heads_l1[0:lower, 0:D_QK],
                    q[self.head_start : self.head_start + lower, 0:D_QK],
                    copy_options(l2_cache_ctl=4),
                )
                if upper > 0:
                    mem_copy(
                        self.q_upper_heads_l1[0:upper, 0:D_QK],
                        q[
                            self.head_start + self.tile_vec_m : self.head_start
                            + self.tile_vec_m
                            + upper,
                            0:D_QK,
                        ],
                        copy_options(l2_cache_ctl=4),
                    )
        else:
            self.load_q_fixed(q_tile_gm)

    @jit
    def load_q_fixed(self, q_tile_gm):
        q = q_tile_gm.view(self.tile_cube_m, D_QK)
        if const_expr(self.tile_cube_m % 32 != 0):
            # Two D segments, each containing all 48 real heads.
            mem_copy(
                self.q_lower_heads_l1,
                q[0 : self.tile_cube_m, 0:384],
                copy_options(l2_cache_ctl=4),
            )
            mem_copy(
                self.q_upper_heads_l1,
                q[0 : self.tile_cube_m, 384:D_QK],
                copy_options(l2_cache_ctl=4),
            )
        else:
            mem_copy(
                self.q_lower_heads_l1,
                q[0 : self.tile_vec_m, 0:D_QK],
                copy_options(l2_cache_ctl=4),
            )
            mem_copy(
                self.q_upper_heads_l1,
                q[self.tile_vec_m : self.tile_cube_m, 0:D_QK],
                copy_options(l2_cache_ctl=4),
            )

    @jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1):
        self.bmm1_heads(
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            self.valid_heads if const_expr(self.general_heads) else self.front_heads,
        )

    @jit
    def bmm1_heads(self, kv_lower_rows_l1, kv_upper_rows_l1, actual_heads):
        set_mmad_direction("m")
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

    def store_s(self, buf_score):
        if const_expr(self.general_heads):
            view = _head_c_view(self.l0c_qk, self.valid_heads, self.tile_n)
            mem_copy(
                buf_score[0 : (self.valid_heads + 1) // 2, 0 : self.tile_n],
                view.partition(dim=0),
                options=copy_options(unit_flag=3),
            )
        else:
            mem_copy(
                buf_score,
                self.l0c_qk.partition(dim=0),
                options=copy_options(unit_flag=3),
            )

    @jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first
    ):
        self.pv_heads(
            p_l1,
            results,
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            self.valid_heads if const_expr(self.general_heads) else self.front_heads,
        )

    @jit
    def pv_heads(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first, actual_heads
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
        for col in range_constexpr(8):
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
        self, o_tile_gm, lse_gm=None, lse_base=None, enable_lse: dtypes.int32 = 0
    ):
        # Match ASC empty rows: O=0, softmax_max=-inf and softmax_sum=0, with or without sinks.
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
                    value = (
                        rr.vreinterpret_lanes(
                            rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
                        )
                        if const_expr(statistic == 0)
                        else rr.vdups(0.0, dtypes.float32)
                    )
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


@kernel(profile=ProfileSpec(name="kv_quant_sparse_flash_attention"))
class QsfaKernel:
    """Device attention pipeline; tensor views and launch live in _run_qsfa."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, head_groups=1, total_heads=64):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        # N96 ORI: process the same 32 rows in one VF/MTE3 operation.
        # Two NZ33 output slots retain one padding row per face; UB ends at 260448 B.
        self._v0_rows = 32 if (tile_vec_m == 16 or tile_vec_m == 24) else 16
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
        # Address-prepass storage exists only in the vector-addressing template.
        _avec = _addr_vec_mode()
        if const_expr(_avec != "off"):
            self._avec_bs_ori = pa_phys_gm.shape[1]
            self._avec_k1 = ori_idx_gm.shape[1]
            self._avec_k1_tab = _addr_tab_w(self._avec_k1)
            if const_expr(_avec == "local"):
                # Preserve the 108608 B input and 21504 B output layouts, including reserved holes.
                self._addr_local_input = Buffer(
                    MemLoc.UB, dtypes.int32, make_layout((1, _ADDR_LOCAL_INPUT_ELEMS))
                )
                self._addr_local_output = Buffer(
                    MemLoc.UB, dtypes.int32, make_layout((1, _ADDR_LOCAL_OUTPUT_ELEMS))
                )
            if const_expr(_addr_vec_mode() == "pipe"):
                # Preserve 32 B alignment and the existing 48-element safety reservation.
                self._addr_pipe_bt1 = max(64, ((self._pa_bt.shape[1] + 7) // 8) * 8)
                self._addr_pipe_ori_index = self._addr_pipe_bt1
                self._addr_pipe_rows = min(
                    _ADDR_BATCH_ROWS,
                    min(
                        (_ADDR_PIPE_INPUT_ELEMS - self._addr_pipe_ori_index - 48)
                        // self._avec_k1,
                        _ADDR_PIPE_OUTPUT_ELEMS // self._avec_k1_tab,
                    ),
                )
                self._addr_pipe_ori_length = (
                    self._addr_pipe_ori_index
                    + ((self._addr_pipe_rows * self._avec_k1 + 7) // 8) * 8
                )
                self._addr_input_ring = RingBuffer(
                    MemLoc.UB,
                    dtypes.int32,
                    make_layout((1, _ADDR_PIPE_INPUT_ELEMS)),
                    depth=_ADDR_BATCH_DEPTH,
                )
                self._addr_out_ring = RingBuffer(
                    MemLoc.UB,
                    dtypes.int32,
                    make_layout((1, _ADDR_PIPE_OUTPUT_ELEMS)),
                    depth=2,
                )
            tab_cols = self._avec_k1_tab
            self._addr_tab = addr_ws_gm.view(dtypes.int32).view(
                addr_ws_gm.shape[0] // 4 // tab_cols, tab_cols
            )
            if const_expr(_avec == "local"):
                # local 保留原 padding；同一 head-group pair 使用相同偏移。
                first_row = self.block_idx // self.head_groups
                self._addr_tab = self._addr_tab[
                    first_row : first_row + self._ori_idx.shape[0], 0:tab_cols
                ]
            self._addr_bar_flag = 9
            # Main cross-core resources use counters 0..14; reserve 15/31 for the address relay.
            # Both AIVs share a base ID; AIV1 uses the fixed offset on the AIC side.
            self._addr_bar_sid = 15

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
            if const_expr(_addr_vec_mode() == "local"):
                if const_expr(self.head_groups == 2):
                    # Keep local mode's two-AIV column split; only one head group writes.
                    if self._head_group == 0:
                        self._addr_precompute_local(row_count)
                    # Idle blocks also join; the address table is shared across the pair.
                    global_sync_all(flag_ids=(10, 11, 12))
                else:
                    self._addr_precompute_local(row_count)
                onchip_rewind(reset_sync_id=False)
            else:
                # Publish the address table before the main loop consumes it.
                if const_expr(_addr_vec_mode() == "pipe"):
                    self._addr_start_batch = bn2_start
                    self._addr_end_batch = bn2_end
                    # 长 query 复用时，AIC 只读的 query 计数与 AIV 地址计算并行。
                    # Decode 保持原 MTE1 队列时序；-1 表示主循环仍需计数。
                    active_queries = dtypes.int64(-1)
                    if (
                        is_aic()
                        and self._ori_idx.shape[0]
                        >= _KV_L2_PREFILL_MIN_QUERIES * self._b_rt
                    ):
                        active_queries = dtypes.int64(0)
                        for row in range(row_count):
                            row_begin, row_end = self.query_tile_range(row, row_count)
                            active_queries += 1 if row_end > row_begin else 0
                    else:
                        self._addr_precompute_batched(row_count)
                    self._pipe_active_queries = active_queries
                if const_expr(self.head_groups == 2):
                    # One publication barrier for the entire prepass, outside query/tile loops.
                    # Flags 10..12 are unused during this phase; main-loop buffers start later.
                    global_sync_all(flag_ids=(10, 11, 12))
                else:
                    # AIC waits for both AIV writes before releasing the block.
                    # Use MTE1 so the wait does not block Q prefetch on MTE2.
                    cube_sync_intra_wait(PIPE.MTE1, self._addr_bar_sid)
                    cube_sync_intra_wait(
                        PIPE.MTE1, self._addr_bar_sid + _AIV1_ID_OFFSET
                    )
                    # Wait and release must use the same pipe to preserve ordering.
                    cube_sync_block_arrive(PIPE.MTE1, self._addr_bar_flag, mode=2)

                # The prepass MTE3 arrive follows the last workspace store;
                # its completion is observed by the N64 relay or N128 full-grid barrier.
                # All address Buffer reads/writes are therefore complete before any
                # main-loop UB use. Rewind reclaims storage, not synchronization.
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
                        o_tile, self._lse, lse_base, (self._dynamic_flags // 2) % 2
                    )

    @jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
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
        if const_expr(self.general_heads):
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
        # N96: two previous-tile halves plus the next lower half can be live.
        # Other head counts retain the original two-slot allocation and schedule.
        self.ch_batch_bytes = RingBuffer(
            MemLoc.UB,
            dtypes.uint8,
            make_layout((2 * ch_rows, _COMBINE_DIM)),
            depth=3 if tile_vec_m == 16 or tile_vec_m == 24 else 2,
        )
        # DMA and VF share one byte RingBuffer; interpret scale bits in registers.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = RingBuffer(
            MemLoc.UB,
            _q_storage_dtype(),
            make_layout((D_QK // 16, self._v0_rows + 1, 16)),
            depth=2,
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
    def _antiquant_vf_quant_group128(self, kv_fp8, out):
        scales = reinterpret(
            kv_fp8,
            layout=make_layout((self._v0_rows, _COMBINE_DIM // 4)),
            dtype=dtypes.float32,
            data_format="nd",
        )
        rope = reinterpret(
            kv_fp8,
            layout=make_layout((self._v0_rows, _ROW_BF16)),
            dtype=_q_storage_dtype(),
            data_format="nd",
        )
        row_unroll = 2 if self.tile_vec_m == 24 and _addr_vec_mode() == "pipe" else 1
        with vf(mode="simd"):
            m32, _ = rr.update_mask(64, elem_bits=32)
            m16, _ = rr.update_mask(128, elem_bits=16)
            mrope, _ = rr.update_mask(64, elem_bits=16)
            m8, _ = rr.update_mask(256, elem_bits=8)
            for i_pair in range(self._v0_rows // row_unroll):
                for i_lane in tuple(range(row_unroll)):
                    i = i_pair * row_unroll + i_lane
                    for j in tuple(range(4)):
                        scale = rr.vload_broadcast(
                            scales, i * (_COMBINE_DIM // 4) + 160 + j
                        )
                        unpacked = rr.vload_unpack(
                            kv_fp8, i * _COMBINE_DIM + j * 128, unpack_mode="b8_to_b16"
                        )
                        if const_expr(_kv_storage_kind() == "int8"):
                            # UNPACK2 places each signed byte in the low byte of
                            # a halfword. Select those bytes before the exact
                            # INT8 -> FP16 -> FP32 conversion used by ASC.
                            signed = rr.vreinterpret_lanes(unpacked, dtypes.int8)
                            half_values = rr.vcast(
                                signed,
                                dtypes.float16,
                                mask=m8,
                                reg_layout=rr.RegLayout.ZERO,
                            )
                            even = rr.vcast(
                                half_values,
                                dtypes.float32,
                                mask=m16,
                                reg_layout=rr.RegLayout.ZERO,
                            )
                            odd = rr.vcast(
                                half_values,
                                dtypes.float32,
                                mask=m16,
                                reg_layout=rr.RegLayout.ONE,
                            )
                        else:
                            fp8 = rr.vreinterpret_lanes(unpacked, dtypes.float8_e4m3fn)
                            even = rr.vcast(
                                fp8,
                                dtypes.float32,
                                mask=m8,
                                reg_layout=rr.RegLayout.ZERO,
                            )
                            odd = rr.vcast(
                                fp8,
                                dtypes.float32,
                                mask=m8,
                                reg_layout=rr.RegLayout.TWO,
                            )
                        even = rr.vmul(even, scale, mask=m32)
                        odd = rr.vmul(odd, scale, mask=m32)
                        even = rr.vcast(
                            even,
                            _q_storage_dtype(),
                            mask=m32,
                            rounding="rn",
                            reg_layout=rr.RegLayout.ZERO,
                        )
                        odd = rr.vcast(
                            odd,
                            _q_storage_dtype(),
                            mask=m32,
                            rounding="rn",
                            reg_layout=rr.RegLayout.ONE,
                        )
                        packed = rr.vadd(even, odd, mask=m16)
                        self._v0_store(out, i, j * 128, packed, m16)
                    self._v0_store(
                        out,
                        i,
                        512,
                        rr.vload_strided(
                            rope,
                            i * _ROW_BF16 + 256,
                            mrope,
                            block_stride=1,
                            repeat_stride=0,
                        ),
                        mrope,
                    )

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
    def gather_batch(
        self,
        raw_half,
        half,
        kv_pool,
        blk_table,
        blk_size,
        s2_start: int,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
    ):
        # Each AIV handles four 16-token subblocks of a 128-token tile.
        # Pair DMA sorts KV and inline scales together; otherwise copy rows individually.
        # Tail rows repeat the last valid index; masked P excludes them from PV.
        # Raw KV uses 672-byte UB rows, with a 656-byte payload.
        # Reuse launch-level hints for both paired and fallback row loads.
        kv_l2_policy = self._ori_l2_hint
        subtile_rows = _TILE_ROWS
        row_bytes = KV_ROW_BYTES_ORI
        page_stride = self._ori_page_stride
        n_rt = n_real
        # Cover physical storage including page gaps; do not flatten logical tokens.
        # mem_copy preserves the RingBuffer producer identity.
        storage_bytes = (kv_pool.shape[0] - 1) * page_stride + blk_size * row_bytes
        kv_bytes = kv_pool.view(storage_bytes)

        _mode = _addr_vec_mode()
        _consumer_vec = _mode != "off"
        tab = None
        if const_expr(_mode != "off"):
            # Read the already-published PA row table directly in scalar gather.
            tab = self._addr_tab
            col_base = 0
        # Every enqueued tile has n_real > 0. Write all subtiles, including
        # padding, so both AIVs publish one complete KV slot. QK masks padding;
        # PV uses zero probabilities there. Never publish an empty alias of KV.
        for chunk in range_constexpr(2):
            # Both AIVs publish each KV channel: 32 rows per AIV per half.
            # This keeps the retained QK/PV handoff counters consistent in the DSL.
            sub_b = half * 4 + self.subblock_idx * 2 + chunk
            sub_row = sub_b * subtile_rows
            buf = tile_slice(raw_half, (_TILE_ROWS, _COMBINE_DIM), (chunk, 0))
            bo_sp = 0 if batch is None else batch
            # Clamp padded rows to the final token in the valid prefix before addressing.
            last_off = n_rt - 1 - sub_row
            addresses = []
            pair_first = []
            pair_gap = []
            all_pairs_ok = dtypes.int32(1)
            if const_expr(_consumer_vec):
                # 两种预处理均补齐完整 128-token tile，尾列已经重复最后一个有效地址。
                index_base = col_base + s2_start + sub_row
                for pair in range_constexpr(subtile_rows // 2):
                    pair_row_offset = pair * 2
                    first_index_col = index_base + pair_row_offset
                    second_index_col = first_index_col + 1
                    first_row_index = _i64(tab, idx_row, first_index_col)
                    second_row_index = _i64(tab, idx_row, second_index_col)
                    addr0 = first_row_index * row_bytes
                    addr1 = second_row_index * row_bytes
                    first = min(addr0, addr1)
                    gap = max(addr0, addr1) - first
                    addresses.append(addr0)
                    addresses.append(addr1)
                    pair_first.append(first)
                    pair_gap.append(gap)
                    all_pairs_ok = (
                        (
                            all_pairs_ok
                            if gap - row_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES
                            else dtypes.int32(0)
                        )
                        if gap >= row_bytes
                        else dtypes.int32(0)
                    )
            else:
                for pair in range_constexpr(subtile_rows // 2):
                    pair_row_offset = pair * 2
                    pos0 = s2_start + sub_row + min(pair_row_offset, last_off)
                    pos1 = s2_start + sub_row + min(pair_row_offset + 1, last_off)
                    tok0 = _i64(idx_tab, idx_row, pos0)
                    tok1 = _i64(idx_tab, idx_row, pos1)
                    blk0, off0 = self.kvcache.pa_blk_off(
                        blk_table, tok0, bo_sp, blk_size
                    )
                    blk1, off1 = self.kvcache.pa_blk_off(
                        blk_table, tok1, bo_sp, blk_size
                    )
                    addr0 = blk0 * page_stride + off0 * row_bytes
                    addr1 = blk1 * page_stride + off1 * row_bytes
                    first = min(addr0, addr1)
                    gap = max(addr0, addr1) - first
                    addresses.append(addr0)
                    addresses.append(addr1)
                    pair_first.append(first)
                    pair_gap.append(gap)
                    all_pairs_ok = (
                        (
                            all_pairs_ok
                            if gap - row_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES
                            else dtypes.int32(0)
                        )
                        if gap >= row_bytes
                        else dtypes.int32(0)
                    )
            # Deterministic level 3 requires sparse-index order, so disable pair sorting.
            all_pairs_ok = (
                dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            )
            # Fill all 16 rows before publishing the slot. Reorder KV with inline scales;
            # QK/PV share that order. Duplicate tail addresses use per-row copies.
            if all_pairs_ok != 0:
                for pair in range_constexpr(subtile_rows // 2):
                    first = pair_first[pair]
                    second = first + pair_gap[pair]
                    dst = buf[pair * 2 : pair * 2 + 2, 0:row_bytes]
                    mem_copy(
                        dst,
                        (
                            kv_bytes[first : first + row_bytes,].view(1, row_bytes),
                            kv_bytes[second : second + row_bytes,].view(1, row_bytes),
                        ),
                        copy_options(l2_cache_ctl=kv_l2_policy),
                    )
            else:
                for pair_row_offset in range_constexpr(subtile_rows):
                    addr = addresses[pair_row_offset]
                    row = kv_bytes[addr : addr + row_bytes,].view(1, row_bytes)
                    mem_copy(
                        buf[pair_row_offset : pair_row_offset + 1, 0:row_bytes],
                        row,
                        copy_options(l2_cache_ctl=kv_l2_policy),
                    )

    @jit
    def antiquant_copy_batch(self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1):
        # Consume all 32 gathered rows; N96 publishes one NZ33 tile per AIV.
        subtile_rows = self._v0_rows
        for chunk in range_constexpr(2 * _TILE_ROWS // self._v0_rows):
            v0_out = self._v0_out.next_write()
            rslot_bytes = tile_slice(
                raw_half, (self._v0_rows, _COMBINE_DIM), (chunk, 0)
            )

            self._antiquant_vf_quant_group128(rslot_bytes, v0_out)
            # NZ faces become one regular strided UB-to-L1 copy.
            src = reinterpret(
                v0_out,
                layout=make_layout(
                    (D_QK // 16, subtile_rows * 16),
                    stride=((self._v0_rows + 1) * _NZ_ROW, 1),
                ),
            )
            lt = self.subblock_idx * (2 * _TILE_ROWS // self._v0_rows) + chunk
            if half == 0:
                l1_nd = reinterpret(
                    kv_lower_rows_l1,
                    layout=make_layout((D_QK // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D_QK // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)
            else:
                l1_nd = reinterpret(
                    kv_upper_rows_l1,
                    layout=make_layout((D_QK // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D_QK // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)

    @jit
    def _addr_load_local_group(self, batch, first, nr):
        # 每组 query 不跨 batch；两侧索引、页表和长度由 MTE2 连续填充。
        slot = self._addr_local_input
        bt = reinterpret(slot, layout=make_layout((1, _ADDR_COMPACT_BT)))
        _copy_addr_from_gm(
            bt, self._pa_bt, batch * self._pa_bt.shape[1], self._pa_bt.shape[1] * 4
        )
        sp = reinterpret(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K)),
            offset=_ADDR_LOCAL_ORI_INDEX_OFFSET,
        )
        _copy_addr_from_gm(
            sp, self._ori_idx, first * self._avec_k1, nr * self._avec_k1 * 4
        )
        lens = reinterpret(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS)),
            offset=_ADDR_LOCAL_ORI_LENGTH_OFFSET,
        )
        self._addr_write_effective_lengths(lens, first, nr, batch)

    @jit
    def _addr_compute_local_side(
        self, sp, lens, bt, out, nr, kwidth, ktab, bs, tab_cols, col0
    ):
        # int32 索引 -> 页号 -> 物理行号，空行的 gather 掩码全关。
        mask = rr.full_mask(elem_bits=32)
        # 三种固定移位结果按页大小掩码合并，VF 内没有运行时分支。
        page_size = rr.vdups(bs, dtypes.int32)
        row_mask = rr.vadds(page_size, -1, mask=mask)
        use64 = rr.veqs(page_size, 64, mask=mask)
        use256 = rr.veqs(page_size, 256, mask=mask)
        lane = rr.varange(0, dtypes.int32)
        # 每 AIV 生成各半 tile 内连续 32 列，MTE3 将紧凑 UB 输出散布回逻辑列。
        own_lane = rr.vadd(
            rr.vmuls(rr.vshr(lane, 5, mask=mask), 64, mask=mask),
            rr.vbitwise_and(lane, rr.vdups(dtypes.int32(31), dtypes.int32), mask=mask),
            mask=mask,
        )
        own_lane = rr.vadds(own_lane, dtypes.int32(self.subblock_idx) * 32, mask=mask)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1
        ):
            active = mask
            last = rr.vdups(dtypes.int32(kwidth - 1), dtypes.int32)
            if const_expr(lens is not None):
                width = rr.vload_broadcast(lens, row)
                width = rr.vmins(width, kwidth, mask=mask)
                active = rr.vgts(width, 0, mask=mask)
                last = rr.vadds(rr.vmaxs(width, 1, mask=mask), -1, mask=mask)
            for chunk in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(ktab // 128), dtypes.int32(1), unroll=1
            ):
                # 补齐完整 tile；每次生成本 AIV 的 32+32 列，尾列重复最后有效索引。
                mk = mask
                active_chunk = active
                col = rr.vmin(rr.vadds(own_lane, chunk * 128, mask=mk), last, mask=mk)
                source_col = rr.vadds(col, row * kwidth, mask=mk)
                idx = rr.vgather(
                    sp, rr.vreinterpret(source_col, dtypes.uint32), mask=active_chunk
                )
                page = rr.vshr(idx, 7, mask=active_chunk)
                page = rr.vselect(
                    rr.vshr(idx, 6, mask=active_chunk), page, cond_mask=use64
                )
                page = rr.vselect(
                    rr.vshr(idx, 8, mask=active_chunk), page, cond_mask=use256
                )
                physical_page = rr.vgather(
                    bt, rr.vreinterpret(page, dtypes.uint32), mask=active_chunk
                )
                # 物理行 = 物理页号 * 页大小 + 页内偏移；全程 int32 精确计算。
                in_page = rr.vbitwise_and(idx, row_mask, mask=active_chunk)
                physical_base = rr.vmuls(physical_page, bs, mask=active_chunk)
                physical_row = rr.vadd(physical_base, in_page, mask=active_chunk)
                rr.vstore(out, row * tab_cols + col0 + chunk * 64, physical_row, mk)

    @jit
    def _addr_compute_local_group(self, slot, out, nr):
        bt1 = reinterpret(slot, layout=make_layout((1, _ADDR_COMPACT_BT)))
        sp1 = reinterpret(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K)),
            offset=_ADDR_LOCAL_ORI_INDEX_OFFSET,
        )
        len1 = reinterpret(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS)),
            offset=_ADDR_LOCAL_ORI_LENGTH_OFFSET,
        )
        cols = (self._avec_k1_tab) // 2
        nr = dtypes.int32(nr)
        cols = dtypes.int32(cols)
        kw1, kt1 = dtypes.int32(self._avec_k1), dtypes.int32(self._avec_k1_tab)
        ori_bs = dtypes.int32(self._avec_bs_ori)
        with vf(mode="simd"):
            self._addr_compute_local_side(
                sp1, len1, bt1, out, nr, kw1, kt1, ori_bs, cols, dtypes.int32(0)
            )

    @jit
    def _addr_precompute_local(self, m_count):
        # 两个 writer AIV 各写 32 列段；N128 由 group0 写表并发布给整对核。
        cols = self._avec_k1_tab
        batch = self._batch_of(self._m_start)
        bound = self._bound_after(batch, dtypes.int64(self._b_rt))
        current = dtypes.int64(0)
        while current < m_count:
            first = self._m_idx(current)
            while first >= bound:
                batch = batch + 1
                bound = self._bound_after(batch, dtypes.int64(self._b_rt))
            nr = min(_ADDR_LOCAL_ROWS, min(m_count - current, bound - first))
            self._addr_load_local_group(batch, first, nr)
            self._addr_compute_local_group(
                self._addr_local_input, self._addr_local_output, nr
            )
            # 一次 strided MTE3 将每 32 列落在完整逻辑行内，行列编号与 pipe 相同。
            bursts = nr * cols // 64
            flat = self._addr_tab.view(self._addr_tab.shape[0] * cols)
            first_col = first * cols
            dst = flat[first_col : first_col + nr * cols,].view(bursts, 64)
            dst = dst[0:bursts, self.subblock_idx * 32 : self.subblock_idx * 32 + 32]
            mem_copy(
                dst,
                reinterpret(self._addr_local_output, layout=make_layout((bursts, 32))),
            )
            current = current + nr
        # 排空本 AIV 的 MTE3；N128 随后由调用方执行全核发布同步。
        vec_sync_all()

    @jit
    def _addr_load_group(self, batch, first, nr):
        # 同一槽中的页表、索引和长度按本次调用的容量布局，组不跨 batch。
        slot = self._addr_input_ring.next_write()
        bt = _addr_pipe_view(slot, 0, self._addr_pipe_bt1)
        _copy_addr_elements_from_gm(
            bt, self._pa_bt, batch * self._pa_bt.shape[1], self._pa_bt.shape[1]
        )
        sp = _addr_pipe_view(
            slot, self._addr_pipe_ori_index, self._addr_pipe_rows * self._avec_k1
        )
        _copy_addr_elements_from_gm(
            sp, self._ori_idx, first * self._avec_k1, nr * self._avec_k1
        )
        lens = _addr_pipe_view(slot, self._addr_pipe_ori_length, 16)
        self._addr_write_effective_lengths(lens, first, nr, batch)

    @jit
    def _addr_compute_group_side(
        self, sp, lens, bt, out, nr, kwidth, chunks, bs, page_scale, tab_cols, col0
    ):
        # int32 索引 -> 页号 -> 物理行号，空行的 gather 掩码全关。
        mask = rr.full_mask(elem_bits=32)
        # 页大小限定 64/128/256，页号为 (idx * (256 / bs)) >> 8。
        page_size = rr.vdups(bs, dtypes.int32)
        row_mask = rr.vadds(page_size, -1, mask=mask)
        lane = rr.varange(0, dtypes.int32)
        for row in cannbotdsl.range(
            dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1
        ):
            active = mask
            last = rr.vdups(dtypes.int32(kwidth - 1), dtypes.int32)
            if const_expr(lens is not None):
                width = rr.vload_broadcast(lens, row)
                width = rr.vmins(width, kwidth, mask=mask)
                active = rr.vgts(width, 0, mask=mask)
                last = rr.vadds(rr.vmaxs(width, 1, mask=mask), -1, mask=mask)
            for chunk in cannbotdsl.range(
                dtypes.int32(0), chunks, dtypes.int32(1), unroll=1
            ):
                mk = mask
                active_chunk = active
                col = rr.vmin(rr.vadds(lane, chunk * 64, mask=mk), last, mask=mk)
                source_col = rr.vadds(col, row * kwidth, mask=mk)
                idx = rr.vgather(
                    sp, rr.vreinterpret(source_col, dtypes.uint32), mask=active_chunk
                )
                page = rr.vshr(
                    rr.vmuls(idx, page_scale, mask=active_chunk), 8, mask=active_chunk
                )
                page_index = rr.vreinterpret(page, dtypes.uint32)
                # 同一路径直接查 UB 页表，避免每组寄存器前缀和双路选择的额外指令。
                physical_page = rr.vgather(bt, page_index, mask=active_chunk)
                # 物理行 = 物理页号 * 页大小 + 页内偏移；全程 int32 精确计算。
                in_page = rr.vbitwise_and(idx, row_mask, mask=active_chunk)
                physical_base = rr.vmuls(physical_page, bs, mask=active_chunk)
                physical_row = rr.vadd(physical_base, in_page, mask=active_chunk)
                rr.vstore(out, row * tab_cols + col0 + chunk * 64, physical_row, mk)

    @jit
    def _addr_compute_group(self, slot, out, nr):
        bt1 = _addr_pipe_view(slot, 0, self._addr_pipe_bt1)
        sp1 = _addr_pipe_view(
            slot, self._addr_pipe_ori_index, self._addr_pipe_rows * self._avec_k1
        )
        len1 = _addr_pipe_view(slot, self._addr_pipe_ori_length, 16)
        cols = self._avec_k1_tab
        nr = dtypes.int32(nr)
        cols = dtypes.int32(cols)
        kw1, kt1 = dtypes.int32(self._avec_k1), dtypes.int32(self._avec_k1_tab)  # noqa: F841 - preserve validated DSL bindings
        ori_bs = dtypes.int32(self._avec_bs_ori)
        ori_chunks = dtypes.int32(self._avec_k1_tab // 64)
        ori_page_scale = 4 if ori_bs == 64 else (2 if ori_bs == 128 else 1)
        with vf(mode="simd"):
            self._addr_compute_group_side(
                sp1,
                len1,
                bt1,
                out,
                nr,
                kw1,
                ori_chunks,
                ori_bs,
                ori_page_scale,
                cols,
                dtypes.int32(0),
            )

    @jit
    def _addr_precompute_batched(self, m_count):
        cols = self._avec_k1_tab
        core = dtypes.int64(self._head_group * 2 + self.subblock_idx)
        workers = 2 * self.head_groups
        per, tail = m_count // workers, m_count % workers
        start = per * core + min(core, tail)
        stop = start + per + (dtypes.int64(1) if core < tail else dtypes.int64(0))
        current = start
        # Kernel partition bounds constrain the query span; avoid a full B search.
        batch, upper = self._addr_start_batch, self._addr_end_batch
        target = self._m_idx(start)
        while batch < upper:
            mid = (batch + upper) // 2
            take = dtypes.int32(0) != 0
            if (self._dynamic_flags % 2) != 0:
                take = (mid + 1) * dtypes.int64(self._q_s1) <= target
            else:
                take = _i64(self._cu_q, 0, mid) <= target
            batch = mid + 1 if take else batch
            upper = upper if take else mid
        bound = self._bound_after(batch, dtypes.int64(self._b_rt))
        # 输入预取推进 batch 前，保存消费游标的初始位置。
        read_batch, read_bound = batch, bound
        # 先填满输入环，再边计算最早的一组边补入后续组；组不跨 batch。
        for prefetch in range(_ADDR_BATCH_DEPTH - 1):
            if current < stop:
                first = self._m_idx(current)
                while first >= bound:
                    batch = batch + 1
                    bound = self._bound_after(batch, dtypes.int64(self._b_rt))
                nr = min(self._addr_pipe_rows, min(stop - current, bound - first))
                self._addr_load_group(batch, first, nr)
                current = current + nr
        consumed = start
        while consumed < stop:
            if current < stop:
                first = self._m_idx(current)
                while first >= bound:
                    batch = batch + 1
                    bound = self._bound_after(batch, dtypes.int64(self._b_rt))
                nr = min(self._addr_pipe_rows, min(stop - current, bound - first))
                self._addr_load_group(batch, first, nr)
                current = current + nr
            first = self._m_idx(consumed)
            while first >= read_bound:
                read_batch = read_batch + 1
                read_bound = self._bound_after(read_batch, dtypes.int64(self._b_rt))
            nr = min(self._addr_pipe_rows, min(stop - consumed, read_bound - first))
            slot = self._addr_input_ring.next_read()
            out = self._addr_out_ring.next_write()
            self._addr_compute_group(slot, out, nr)
            ready = self._addr_out_ring.next_read()
            mem_copy(
                self._addr_tab[first : first + nr, 0:cols],
                reinterpret(ready, layout=make_layout((nr, cols))),
            )
            consumed = consumed + nr
        if const_expr(self.head_groups == 2):
            vec_sync_all()
        else:
            vec_sync_intra_arrive(PIPE.MTE3, self._addr_bar_sid)
            vec_sync_block_wait(PIPE.S, self._addr_bar_flag, mode=2)

    @jit
    def gather_quantized(self, m_seq: int, n, half, actual_n):
        # 每次选择一个32-token原始KV槽，保持原有生产游标。
        raw_half = self.ch_batch_bytes.next_write()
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
            actual_n,
            idx_tab=self._ori_idx,
            idx_row=m_idx,
            batch=batch,
        )

    @jit
    def stage_antiquant(self, half, kv_lower_rows_l1, kv_upper_rows_l1):
        # 每半块消费一次原始KV槽，保持原有流水顺序。
        raw_half = self.ch_batch_bytes.next_read()
        self.antiquant_copy_batch(raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1)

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
        if const_expr(self.general_heads):
            source = self.p_out.view(self.tile_n // 16, (self.tile_vec_m + 1) * 16)
            for p_half in range_constexpr(2):
                dst = reinterpret(
                    p_l1_write[p_half],
                    layout=make_layout((4, ((self.tile_cube_m + 15) // 16) * 256)),
                    data_format="nd",
                )
                for head in range(self.valid_vec_heads):
                    src = reinterpret(
                        self.p_out,
                        layout=make_layout(
                            (4, 16), stride=((self.tile_vec_m + 1) * 16, 1)
                        ),
                        offset=(p_half * 4 * (self.tile_vec_m + 1) * 16 + head * 16)
                        * 2,
                        data_format="nd",
                    )
                    offset = (self.subblock_idx * self.vec_heads + head) * 16
                    target = reinterpret(
                        p_l1_write[p_half],
                        layout=make_layout(
                            (4, 16), stride=(((self.tile_cube_m + 15) // 16) * 256, 1)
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
                mem_copy(dst, src)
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
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1)
        self.matmul.store_s(self.qk_ub.next_write())

    @jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, is_first: int):
        self.matmul.compute_pv_fanout(
            self.next_p(False),
            self.next_result(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
        )

    @jit
    def query_tile_range(self, m_seq, row_count):
        # Simple partitioning always executes complete query rows.
        return dtypes.int64(0), self._n_end_rt(self._m_idx(m_seq))

    @jit
    def next_query(self, m_seq, row_count):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    def query_view(self, m_seq):
        if const_expr(self.general_heads):
            start = self._m_idx(m_seq) * self.total_heads
            return self._q[start : start + self.total_heads, 0:D_QK]
        return self._q.view(
            self._q.shape[0] // self.tile_cube_m, self.tile_cube_m, D_QK
        )[self._q_tile(m_seq), None, None]

    @jit
    def pipeline_cube(self, row_count):
        m_seq = self.next_query(dtypes.int64(0), row_count)
        if m_seq < row_count:
            begin, end = self.query_tile_range(m_seq, row_count)
            self.matmul.load_q(self.query_view(m_seq))
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
            active_rows = dtypes.int64(0)
            if const_expr(_addr_vec_mode() == "pipe"):
                active_rows = self._pipe_active_queries
                if active_rows < 0:
                    active_rows = dtypes.int64(0)
                    for row in range(row_count):
                        row_begin, row_end = self.query_tile_range(row, row_count)
                        active_rows += 1 if row_end > row_begin else 0
            else:
                for row in range(row_count):
                    row_begin, row_end = self.query_tile_range(row, row_count)
                    active_rows += 1 if row_end > row_begin else 0
            for _ in range(active_rows):
                next_m = self.next_query(m_seq + 1, row_count)
                for n in range(begin, end - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        1 if n == begin else 0,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_m < row_count:
                    self.matmul.load_q(self.query_view(next_m))
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    1 if end - begin == 1 else 0,
                )
                m_seq = next_m
                if m_seq < row_count:
                    begin, end = self.query_tile_range(m_seq, row_count)

    @jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1
    ):
        # N96 gathers t while consuming t-1; math taps remain 1/3/4.
        # The lower read frees one of three raw slots before the upper prefetch.
        prefetch = delay.tap(0)
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        antiquant = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if tick >= 1 and antiquant.n >= 0:
            if const_expr(self.tile_vec_m != 16 and self.tile_vec_m != 24):
                self.gather_quantized(antiquant.m, antiquant.n, 0, antiquant.valid)
            self.stage_antiquant(0, kv_lower_rows_l1, kv_upper_rows_l1)
        if const_expr(self.tile_vec_m == 16 or self.tile_vec_m == 24):
            if not draining and prefetch.n >= 0:
                self.gather_quantized(prefetch.m, prefetch.n, 0, prefetch.valid)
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
        if const_expr(self.tile_vec_m == 16 or self.tile_vec_m == 24):
            if not draining and prefetch.n >= 0:
                self.gather_quantized(prefetch.m, prefetch.n, 1, prefetch.valid)
        if tick >= 1 and antiquant.n >= 0:
            if const_expr(self.tile_vec_m != 16 and self.tile_vec_m != 24):
                self.gather_quantized(antiquant.m, antiquant.n, 1, antiquant.valid)
            self.stage_antiquant(1, kv_lower_rows_l1, kv_upper_rows_l1)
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
            begin, end = self.query_tile_range(m_seq, row_count)
            m_idx = self._m_idx(m_seq)
            ori_length = self._ori_valid_w(m_idx)
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            for n in range(begin, end):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1 if n == end - 1 else 0,
                    first=1 if n == begin else 0,
                    sum_slot=job % 2,
                    valid=valid,
                    ori_tiles=ori_tiles,
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_lower_rows_l1, kv_upper_rows_l1
                )
                tick = tick + 1
            job = job + (1 if end > begin else 0)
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
def _run_qsfa(
    q_gm: Tensor,
    ori_kv_gm: Tensor,
    ori_idx_gm: Tensor,
    ori_bt_gm: Tensor,
    ori_len_gm: Tensor,
    out_gm: Tensor,
    sinks_gm: Tensor,
    cu_seqlens_q: Tensor,
    actual_kv_gm: Tensor,
    workspace_gm: Tensor,
    lse_gm: Tensor = None,
    softmax_scale: dtypes.float32 = 1.0,
    batch_consistency: dtypes.int32 = 0,
    sparse_mode: dtypes.int32 = 0,
    q_s1: dtypes.int32 = 0,
    q_actual_provided: dtypes.int32 = 1,
    dynamic_flags: dtypes.int32 = 0,
    addr_ws_gm: Tensor = None,
):
    """Adapt dynamic tensor views and launch the device kernel from a JIT entry."""
    # Adapt DSL views during tracing without torch data conversions.
    # Flatten Q/O to [T1*total_heads,Dqk/Dv], indices to [T1,K], lengths to [T1],
    # raw cumulative query ends to [1,B], sinks to [1,total_heads], statistics flat.
    # Keep KV byte-addressed so physical page padding cannot become logical tokens.
    m_rows = q_gm.shape[0] * q_gm.shape[1]
    q_flat = q_gm.view(m_rows, D_QK)
    out_flat = out_gm.view(m_rows, D)
    ori_pool = ori_kv_gm
    ori_idx_flat = ori_idx_gm.view(
        ori_idx_gm.shape[0] * ori_idx_gm.shape[1], ori_idx_gm.shape[2]
    )
    ori_len_flat = None
    if const_expr(ori_len_gm is not None):
        ori_len_flat = ori_len_gm.view(ori_len_gm.shape[0] * ori_len_gm.shape[1])
    cu_q = cu_seqlens_q.view(1, cu_seqlens_q.shape[0])
    sinks_k = None
    if const_expr(sinks_gm is not None):
        sinks_k = sinks_gm.view(1, q_gm.shape[1])
    lse_flat = None
    if const_expr(lse_gm is not None):
        lse_flat = lse_gm.view(2 * lse_gm.shape[1] * lse_gm.shape[2])
    op = QsfaKernel(
        tile_cube_m=_kernel_head_tile(q_gm.shape[1]),
        tile_vec_m=(_kernel_head_tile(q_gm.shape[1]) + 1) // 2,
        tile_n=TILE_N,
        head_groups=_kernel_head_groups(q_gm.shape[1]),
        total_heads=q_gm.shape[1],
    )
    # Preserve the per-Cube workspace unit used to recover the dynamic launch grid.
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    op[blocks](
        out_flat,
        q_flat,
        sinks_k,
        ori_pool,
        ori_bt_gm,
        workspace_gm,
        ori_idx_flat,
        cu_q,
        lse_flat,
        ori_len_flat,
        actual_kv_gm,
        softmax_scale,
        batch_consistency,
        sparse_mode,
        q_s1,
        q_actual_provided,
        dynamic_flags,
        addr_ws_gm,
    )


def clear_caches():
    """Close cached executables."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNELS.values():
            compiled.close()
        _COMPILED_KERNELS.clear()


def _select_addr_mode(kv, block_table, sparse_indices):
    """Select staging; K/page widths remain dynamic within the compiled variant."""
    if not _addr_vec_eligible(kv, block_table, sparse_indices):
        return "off"
    local_fits = (
        block_table.shape[1] <= _ADDR_COMPACT_BT
        and sparse_indices.shape[2] <= _ADDR_LOCAL_ORI_K
    )
    pipe_fits = (
        block_table.shape[1] <= _ADDR_PIPE_BT
        and sparse_indices.shape[2] <= _ADDR_PIPE_ORI_K
    )
    if local_fits and sparse_indices.shape[0] <= _ADDR_LOCAL_MAX_ROWS:
        return "local"
    if pipe_fits:
        return "pipe"
    return "local" if local_fits else "off"


def _get_compiled_variant(
    has_ori_length,
    has_lse,
    addr_mode,
    num_heads_q=64,
    q_dtype="bfloat16",
    kv_dtype="fp8",
    q_layout="TND",
):
    """Share dynamic compilation, caching and address-mode lifetime."""
    if addr_mode not in _ADDR_VEC_MODES:
        raise ValueError(f"Unsupported address mode: {addr_mode}")
    if q_dtype not in ("float16", "bfloat16"):
        raise ValueError(f"Unsupported Q dtype: {q_dtype}")
    if kv_dtype not in ("fp8", "int8"):
        raise ValueError(f"Unsupported KV dtype: {kv_dtype}")
    if q_layout not in ("TND", "BSND"):
        raise ValueError(f"Unsupported Q layout: {q_layout}")
    q_layout = "TND"
    has_lse = True
    key = (has_ori_length, has_lse, addr_mode, num_heads_q, q_dtype, kv_dtype, q_layout)
    with _COMPILED_KERNEL_LOCK:
        compiled = _COMPILED_KERNELS.get(key)
        if compiled is not None:
            return compiled
        global \
            _ADDR_VEC_OVERRIDE, \
            _Q_DTYPE_OVERRIDE, \
            _KV_DTYPE_OVERRIDE, \
            _Q_LAYOUT_OVERRIDE
        previous_mode = _ADDR_VEC_OVERRIDE
        previous_q_dtype = _Q_DTYPE_OVERRIDE
        previous_kv_dtype = _KV_DTYPE_OVERRIDE
        previous_layout = _Q_LAYOUT_OVERRIDE
        _ADDR_VEC_OVERRIDE = addr_mode
        _Q_DTYPE_OVERRIDE = q_dtype
        _KV_DTYPE_OVERRIDE = kv_dtype
        _Q_LAYOUT_OVERRIDE = q_layout
        try:
            # CANNBotDSL resolves packaged resources through its compile hook.
            # The same signature is observed during collection and runtime.
            compiled = _compile_qsfa(*key)
            # Publish only after compilation succeeds; failures can be retried.
            _COMPILED_KERNELS[key] = compiled
            return compiled
        finally:
            _ADDR_VEC_OVERRIDE = previous_mode
            _Q_DTYPE_OVERRIDE = previous_q_dtype
            _KV_DTYPE_OVERRIDE = previous_kv_dtype
            _Q_LAYOUT_OVERRIDE = previous_layout


def _compile_qsfa(
    has_ori_length,
    has_lse,
    addr_mode,
    num_heads_q=64,
    q_dtype="bfloat16",
    kv_dtype="fp8",
    q_layout="TND",
):
    """Declare the dynamic signature; the caller holds the compilation lock."""
    rows = Dim("T1", min=1)
    batch = Dim("B", min=1)
    ori_block_size = Dim("ORI_BS", min=1, max=_MAX_PA_BLOCK_SIZE)
    ori_table_width = Dim("ORI_BT", min=1)
    ori_slots = Dim("K1", min=1)
    ori_stride = Dim("ORI_STRIDE", min=1)
    # Divisibility lets the kernel recover its runtime launch grid.
    workspace_bytes = Dim(
        "WORKSPACE_BYTES",
        min=_LAUNCH_BYTES_PER_CORE,
        multiple_of=_LAUNCH_BYTES_PER_CORE,
    )
    i32 = dtypes.int32
    # Argument order matches _run_qsfa, including absent optional tensors.
    specs = (
        TensorSpec((rows, num_heads_q, D_QK), _q_storage_dtype()),
        TensorSpec(
            (Dim("ORI_PAGES", min=1), ori_block_size, N2, KV_ROW_BYTES_ORI),
            dtypes.uint8,
            stride=(ori_stride, KV_ROW_BYTES_ORI, KV_ROW_BYTES_ORI, 1),
        ),
        TensorSpec((rows, N2, ori_slots), i32),
        TensorSpec((batch, ori_table_width), i32),
        TensorSpec((rows, N2), i32) if has_ori_length else None,
        TensorSpec((rows, num_heads_q, D), _q_storage_dtype()),
        TensorSpec((num_heads_q,), dtypes.float32),
        TensorSpec((batch,), i32),
        TensorSpec((batch,), i32),
        TensorSpec((workspace_bytes,), dtypes.uint8),
        TensorSpec((2, Dim("LSE_ROWS", min=1), num_heads_q), dtypes.float32),
        dtypes.float32,
        i32,
        i32,
        i32,
        i32,
        i32,
        TensorSpec((Dim("ADDR_WS_BYTES", min=1),), dtypes.uint8)
        if addr_mode != "off"
        else None,
    )
    return cannbotdsl.compile(_run_qsfa, *specs)


# ASC's Optional[int] enum bridge; actual Tensor storage still selects FP8.
_QSFA_ACL_DTYPE_OFFSET = 256
_QSFA_ACL_HIFLOAT8 = 34
_QSFA_INT64_MIN = -(1 << 63)
_QSFA_INT64_MAX = (1 << 63) - 1
_QSFA_ATEN_NUM_OPTIONS = 47
# Only non-UNDEFINED entries in the current ASC ATen-to-ACL table.
_QSFA_ATEN_TO_ACL_DTYPE = {
    0: 4,  # Byte -> ACL_UINT8
    1: 2,  # Char -> ACL_INT8
    2: 6,  # Short -> ACL_INT16
    3: 3,  # Int -> ACL_INT32
    4: 9,  # Long -> ACL_INT64
    5: 1,  # Half -> ACL_FLOAT16
    6: 0,  # Float -> ACL_FLOAT
    7: 11,  # Double -> ACL_DOUBLE
    8: 33,  # ComplexHalf -> ACL_COMPLEX32
    9: 16,  # ComplexFloat -> ACL_COMPLEX64
    10: 17,  # ComplexDouble -> ACL_COMPLEX128
    11: 12,  # Bool -> ACL_BOOL (the marker must still not be a Python bool)
    15: 27,  # BFloat16 -> ACL_BF16
    23: 35,  # Float8_e5m2 -> ACL_FLOAT8_E5M2
    24: 36,  # Float8_e4m3fn -> ACL_FLOAT8_E4M3FN
    27: 7,  # UInt16 -> ACL_UINT16
    28: 8,  # UInt32 -> ACL_UINT32
    29: 10,  # UInt64 -> ACL_UINT64
    44: 37,  # Float8_e8m0fnu -> ACL_FLOAT8_E8M0
    45: 40,  # Float4_e2m1fn_x2 -> ACL_FLOAT4_E2M1
}


def _validate_qsfa_optional_int64(name, marker):
    """Validate an Optional[int64] marker without resolving its dtype value."""
    if marker is None:
        return
    if isinstance(marker, bool) or not isinstance(marker, int):
        raise TypeError(f"{name} must be an int or None; bool is not accepted")
    if marker < _QSFA_INT64_MIN or marker > _QSFA_INT64_MAX:
        raise OverflowError(f"{name} must fit signed int64")


def _qsfa_acl_dtype_from_marker(marker):
    """Mirror GetAclDataType for a previously validated non-None marker.

    For t<256 C++ first converts to the fixed int8_t ATen enum, then validates
    its index. Preserve that conversion even for unusual negative integers.
    The >=256 path deliberately has no ACL enum validity whitelist, as in ASC.
    """
    if marker >= _QSFA_ACL_DTYPE_OFFSET:
        return marker - _QSFA_ACL_DTYPE_OFFSET
    aten_dtype = ((marker + 128) % 256) - 128
    if aten_dtype < 0 or aten_dtype > _QSFA_ATEN_NUM_OPTIONS:
        raise ValueError(f"key_dtype ATen enum {aten_dtype} is out of range")
    if aten_dtype not in _QSFA_ATEN_TO_ACL_DTYPE:
        raise ValueError(f"key_dtype ATen enum {aten_dtype} is not supported by ASC")
    return _QSFA_ATEN_TO_ACL_DTYPE[aten_dtype]


def _validate_qsfa_dtype_overrides(key_dtype=None, value_dtype=None):
    """Validate marker arguments; leave FP8 selection to actual Tensors.

    Non-HIF key markers do not override either Tensor's dtype in ASC. Only
    their schema type/range is relevant to value_dtype on the ordinary path;
    do not parse it or require agreement with key_dtype or the input Tensor.
    HIFLOAT8 requests are explicit unsupported functionality in this DSL port.
    """
    _validate_qsfa_optional_int64("key_dtype", key_dtype)
    _validate_qsfa_optional_int64("value_dtype", value_dtype)
    if key_dtype is None:
        return
    if _qsfa_acl_dtype_from_marker(key_dtype) == _QSFA_ACL_HIFLOAT8:
        raise NotImplementedError("HIFLOAT8 key_dtype is not supported by DSL QSFA")


_LAST_ADDR_MODE = None
_LAST_METADATA = None


def kv_quant_sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = 1,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = 3,
    pre_tokens: int = (1 << 63) - 1,
    next_tokens: int = (1 << 63) - 1,
    attention_mode: int = 0,
    quant_scale_repo_mode: int = 1,
    tile_size: int = 128,
    rope_head_dim: int = 64,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
):
    """ASC-shaped MLA interface with BSND/TND BF16/FP16 Q and FP8/INT8 paged KV.

    TND actualQ is cumulative ends[B]; BSND actualQ is independent lengths[B],
    or None for full storage S1. No host value preprocessing, padding or crop.
    """
    return _kv_quant_sparse_flash_attention_impl(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        key_dequant_scale=key_dequant_scale,
        value_dequant_scale=value_dequant_scale,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
        quant_scale_repo_mode=quant_scale_repo_mode,
        tile_size=tile_size,
        rope_head_dim=rope_head_dim,
        key_dtype=key_dtype,
        value_dtype=value_dtype,
        sinks=sinks,
        return_softmax_lse=return_softmax_lse,
        ori_topk_length=None,
    )


def _kv_quant_sparse_flash_attention_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = 1,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = 3,
    pre_tokens: int = (1 << 63) - 1,
    next_tokens: int = (1 << 63) - 1,
    attention_mode: int = 0,
    quant_scale_repo_mode: int = 1,
    tile_size: int = 128,
    rope_head_dim: int = 64,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
    ori_topk_length: Optional[torch.Tensor] = None,
):
    """Private legacy topk-length lane; public entry always supplies None."""
    if not isinstance(query, torch.Tensor):
        raise TypeError("query must be a torch.Tensor")
    if query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("query must have BF16 or FP16 dtype")
    if not isinstance(layout_query, str) or not isinstance(layout_kv, str):
        raise TypeError("layout_query and layout_kv must be str")
    if layout_query not in ("TND", "BSND") or layout_kv != "PA_BSND":
        raise ValueError(
            "layout_query must be TND or BSND and layout_kv must be PA_BSND"
        )
    expected_rank = 4 if layout_query == "BSND" else 3
    if (
        query.ndim != expected_rank
        or not 1 <= query.shape[-2] <= 128
        or query.shape[-1] != D_QK
    ):
        raise ValueError(
            "query must be [B,S1,N1,576] BSND or [T,N1,576] TND, N1 in 1..128"
        )
    if query.numel() == 0:
        raise ValueError("query must be nonempty")
    num_heads_q, device = int(query.shape[-2]), query.device
    q_s1 = int(query.shape[1]) if layout_query == "BSND" else 0
    rows = int(query.shape[0]) * q_s1 if layout_query == "BSND" else int(query.shape[0])
    for name, parameter in (
        ("key_quant_mode", key_quant_mode),
        ("value_quant_mode", value_quant_mode),
        ("sparse_block_size", sparse_block_size),
        ("sparse_mode", sparse_mode),
        ("pre_tokens", pre_tokens),
        ("next_tokens", next_tokens),
        ("attention_mode", attention_mode),
        ("quant_scale_repo_mode", quant_scale_repo_mode),
        ("tile_size", tile_size),
        ("rope_head_dim", rope_head_dim),
    ):
        if not isinstance(parameter, int) or isinstance(parameter, bool):
            raise TypeError(f"{name} must be int")
    if not isinstance(return_softmax_lse, bool):
        raise TypeError("return_softmax_lse must be bool")
    if pre_tokens != (1 << 63) - 1 or next_tokens != (1 << 63) - 1:
        raise ValueError("pre_tokens and next_tokens must equal INT64_MAX")
    if sparse_mode not in (0, 3) or (
        sparse_block_size,
        attention_mode,
        quant_scale_repo_mode,
        tile_size,
        rope_head_dim,
    ) != (1, 2, 1, 128, 64):
        raise ValueError(
            "requires sparse_mode=0/3, block=1, MLA=2, inline scales, tile128, rope64"
        )
    if key_quant_mode != 2 or value_quant_mode != 2:
        raise ValueError("QSFA inline group128 quant mode must be 2")
    if not isinstance(scale_value, (int, float)) or isinstance(scale_value, bool):
        raise TypeError("scale_value must be float")
    if not math.isfinite(float(scale_value)) or float(scale_value) <= 0:
        raise ValueError("scale_value must be finite and positive")
    if key_dequant_scale is not None or value_dequant_scale is not None:
        raise ValueError("scales must be inline FP32 group128")
    _validate_qsfa_dtype_overrides(key_dtype, value_dtype)
    # ASC ordinary FP8/INT8 uses the actual Tensor dtype, not a dtype marker.
    if not isinstance(key, torch.Tensor) or key.dtype not in (
        torch.float8_e4m3fn,
        torch.int8,
    ):
        raise ValueError("key must be a typed FP8 E4M3FN or INT8 Tensor")
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != key.dtype
        or tuple(value.shape) != tuple(key.shape)
    ):
        raise ValueError("MLA value must have the same dtype and shape as key")
    key_bytes = key.view(torch.uint8)
    _validate_pa_side(key_bytes, block_table, name="key", row_bytes=KV_ROW_BYTES_ORI)
    batch = int(block_table.shape[0])
    if layout_query == "BSND" and int(query.shape[0]) != batch:
        raise ValueError("BSND query batch must match block_table batch")
    if (
        not isinstance(sparse_indices, torch.Tensor)
        or sparse_indices.dtype != torch.int32
    ):
        raise ValueError("sparse_indices must be an int32 Tensor")
    if sparse_indices.ndim != expected_rank or tuple(
        sparse_indices.shape[:-1]
    ) != tuple(query.shape[:-2]) + (N2,):
        raise ValueError("sparse_indices must be [B,S1,1,K] BSND or [T,1,K] TND")
    _validate_lengths(ori_topk_length, name="ori_topk_length", rows=rows)
    if ori_topk_length is not None and ori_topk_length.device != device:
        raise ValueError("ori_topk_length must be on the query device")
    for name, tensor in (
        ("key", key),
        ("value", value),
        ("block_table", block_table),
        ("sparse_indices", sparse_indices),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} must be on the query device")
    q_actual_provided = actual_seq_lengths_query is not None
    if layout_query == "TND" and not q_actual_provided:
        raise ValueError(
            "TND actual_seq_lengths_query int32[B] cumulative ends are required"
        )
    if actual_seq_lengths_kv is None:
        raise ValueError(
            "PA actual_seq_lengths_kv int32[B] independent lengths are required"
        )
    for name, lengths in (
        ("actual_seq_lengths_query", actual_seq_lengths_query),
        ("actual_seq_lengths_kv", actual_seq_lengths_kv),
    ):
        if lengths is not None and (
            not isinstance(lengths, torch.Tensor)
            or lengths.dtype != torch.int32
            or tuple(lengths.shape) != (batch,)
            or lengths.device != device
        ):
            raise ValueError(f"{name} must be int32[B] on the query device")
    if sinks is None:
        sinks = torch.zeros((num_heads_q,), dtype=torch.float32, device=device)
    elif (
        not isinstance(sinks, torch.Tensor)
        or sinks.dtype != torch.float32
        or tuple(sinks.shape) != (num_heads_q,)
        or sinks.device != device
    ):
        raise ValueError("sinks must be FP32[N1] on the query device")
    # Match ASC AutoContiguous for supported inputs. Keep KV and its page
    # stride unchanged; contiguous inputs are returned without a copy.
    query = query.contiguous()
    sparse_indices = sparse_indices.contiguous()
    block_table = block_table.contiguous()
    if actual_seq_lengths_query is not None:
        actual_seq_lengths_query = actual_seq_lengths_query.contiguous()
    actual_seq_lengths_kv = actual_seq_lengths_kv.contiguous()
    sinks = sinks.contiguous()
    if ori_topk_length is not None:
        ori_topk_length = ori_topk_length.contiguous()
    indices_flat = sparse_indices.view(rows, N2, sparse_indices.shape[-1])
    _validate_indices(indices_flat, name="sparse_indices", rows=rows)
    # TND uses the original cumulative ends directly. BSND None uses only the
    # required actualKV tensor's shape as a placeholder; its values are not read.
    cu_q = actual_seq_lengths_query if q_actual_provided else actual_seq_lengths_kv
    query_flat = query.view(rows, num_heads_q, D_QK)
    mode = _select_addr_mode(key_bytes, block_table, indices_flat)
    forced = os.environ.get("CANNBOTDSL_QSFA_ADDR_VEC_MODE", "auto")
    if forced != "auto":
        if forced not in _ADDR_VEC_MODES:
            raise ValueError("invalid forced address mode")
        if forced != "off" and not _addr_vec_eligible(
            key_bytes, block_table, indices_flat
        ):
            raise ValueError(
                "page layout is not eligible for vector address calculation"
            )
        limit = _ADDR_LOCAL_ORI_K if forced == "local" else _ADDR_PIPE_ORI_K
        if forced != "off" and indices_flat.shape[2] > limit:
            raise ValueError(f"forced {forced} vector mode capacity is K<={limit}")
        mode = forced
    # Match ASC IS_SPLIT_G: N64 stays on one Cube; N96/N128 use adjacent pairs.
    out = torch.empty(tuple(query.shape[:-1]) + (D,), dtype=query.dtype, device=device)
    out_flat = out.view(rows, num_heads_q, D)
    stats = (
        torch.empty((2, rows, num_heads_q), dtype=torch.float32, device=device)
        if return_softmax_lse
        else None
    )
    columns = _addr_tab_w(indices_flat.shape[2])
    addr_bytes = (
        (rows + (_get_cube_core_num(device) if mode == "local" else 0)) * columns * 4
        if mode != "off"
        else 0
    )
    workspace_full = construct_workspace(query, addr_bytes)
    workspace = workspace_full[:-addr_bytes] if addr_bytes else workspace_full
    addr_ws = workspace_full[-addr_bytes:] if addr_bytes else None
    global _LAST_ADDR_MODE, _LAST_METADATA
    _LAST_ADDR_MODE, _LAST_METADATA = mode, None
    compiled = _get_compiled_variant(
        ori_topk_length is not None,
        stats is not None,
        mode,
        num_heads_q,
        q_dtype="float16" if query.dtype == torch.float16 else "bfloat16",
        kv_dtype="int8" if key.dtype == torch.int8 else "fp8",
        q_layout=layout_query,
    )
    tensors = (
        query_flat,
        key_bytes,
        indices_flat,
        block_table,
        ori_topk_length,
        out_flat,
        sinks,
        cu_q,
        actual_seq_lengths_kv,
        workspace,
        stats
        if stats is not None
        else workspace_full[: 2 * num_heads_q * 4]
        .view(torch.float32)
        .view(2, 1, num_heads_q),
        float(scale_value),
        int(_batch_consistency_enabled()),
        int(sparse_mode),
        q_s1,
        int(q_actual_provided),
        addr_ws,
    )
    compiled(
        *(item for item in tensors[:11] if item is not None),
        *tensors[11:16],
        (1 if layout_query == "BSND" else 0) | (2 if return_softmax_lse else 0),
        *([addr_ws] if addr_ws is not None else []),
    )
    if stats is None:
        empty = torch.empty((0,), dtype=torch.float32, device=device)
        return out, empty, empty
    lse_shape = (
        (batch, N2, q_s1, num_heads_q)
        if layout_query == "BSND"
        else (N2, rows, num_heads_q)
    )
    return out, stats[0].view(lse_shape), stats[1].view(lse_shape)


@export("qsfa")
def export_qsfa():
    """Collect 48 public profiles; query layout and LSE remain runtime inputs."""
    import json

    defaults = {
        "num_heads_q": 64,
        "q_dtype": "bfloat16",
        "kv_dtype": "fp8",
        "addr_mode": "local",
    }
    profiles = [
        dict(num_heads_q=n, q_dtype=q, kv_dtype=kv, addr_mode=mode)
        for n in (8, 64, 96, 128)
        for q in ("bfloat16", "float16")
        for kv in ("fp8", "int8")
        for mode in _ADDR_VEC_MODES
    ]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qsfa", profiles)
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("QSFA export profiles must be a nonempty list")
    clear_caches()
    try:
        seen = set()
        for profile in profiles:
            if not isinstance(profile, dict):
                raise ValueError("Each QSFA export profile must be a dictionary")
            unknown = set(profile) - set(defaults)
            if unknown:
                raise ValueError(
                    f"Unknown QSFA export profile fields: {sorted(unknown)}"
                )
            config = dict(defaults, **profile)
            n = config["num_heads_q"]
            if type(n) is not int or not 1 <= n <= 128:
                raise ValueError("QSFA num_heads_q must be in 1..128")
            identity = tuple(config[key] for key in defaults)
            if identity in seen:
                continue
            seen.add(identity)
            # Public QSFA has no topk-length tensor. Both LSE states and query
            # layouts use this one dynamic signature for each static profile.
            _get_compiled_variant(
                False,
                False,
                config["addr_mode"],
                n,
                q_dtype=config["q_dtype"],
                kv_dtype=config["kv_dtype"],
                q_layout="TND",
            )
    finally:
        clear_caches()
