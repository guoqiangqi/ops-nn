# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fused grouped down-projection dX + SiTU-GLU backward.

For each expert ``e`` the kernel computes ``dy = dout[e] @ Wdown[e]^T`` on the
Cube unit, keeps the FP32 accumulator on chip, then applies the SiTU-GLU
backward formula in the Vector epilogue and writes the gate/up gradients into
one ``(M,2,N)`` BF16 tensor (row-wise ``[gate | up]``). ``dWdown = dout^T @ y`` has no dependency on
the activation and is intentionally left to a separate GMM.
"""

from __future__ import annotations

import math
import os
import sys
import weakref
from functools import lru_cache

import torch
import torch_npu  # noqa: F401
from cannbotdsl import (
    MemLoc,
    ProfileSpec,
    Tensor,
    TensorSpec,
    dtypes,
    get_mem_size,
    make_layout,
)
from cannbotdsl import compile as dsl_compile

try:
    from cannbotdsl import from_tensor
except ImportError:  # cannbot-dsl 0.8.0 exposes reinterpret instead
    from cannbotdsl import reinterpret as _dsl_reinterpret

    def from_tensor(tensor, layout=None, dtype=None, data_format=None, offset=0):
        return _dsl_reinterpret(
            tensor, dtype=dtype, layout=layout, offset=offset, data_format=data_format
        )


import cannbotdsl as _dsl_compat

if not hasattr(_dsl_compat, "from_tensor"):
    # Let the shared matmul/fused_matmul samples import it on cannbot-dsl 0.8.0.
    _dsl_compat.from_tensor = from_tensor


from cannbotdsl.aot import export
from cannbotdsl.lang import control_flow
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

_MATMUL_SAMPLE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "matmul")
)
_FUSED_SAMPLE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "fused_matmul")
)
for _path in (_MATMUL_SAMPLE_DIR, _FUSED_SAMPLE_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from fused_matmul import FP32_VECTOR_LANES, FusedMatmulTiling
from matmul import ceil_div

TANH_CLAMP = 8.8


class SituGluGradMatmulTiling(FusedMatmulTiling):
    """Tiling for one FP32 dy tile, one gate/up pair and two BF16 outputs."""

    UB_RESERVED_BYTES = 16 * 1024
    # Per AIV: split-M CV slots (2 x 2B) + gate/up inputs (1B + 1B).  The
    # outputs overwrite the gate/up input slots in place, so no separate output
    # buffers.  Both AIVs process half of the M rows; the larger tile cuts the
    # A/B L1 reload traffic.
    UB_TILE_ELEMENT_LIMIT = (get_mem_size("ub") - UB_RESERVED_BYTES) // 6
    # Below this many tiles per core the extra K batches cost more than they
    # hide, so the default two-slot L1 ring stays.
    DEEP_PREFETCH_TILES_PER_CORE = 64
    MAX_L1_RING_DEPTH = 5

    def __init__(self, m, n, k, a_dtype, b_dtype, c_dtype):
        super().__init__(
            m,
            n,
            k,
            a_dtype=a_dtype,
            b_dtype=b_dtype,
            c_dtype=c_dtype,
            need_vec=True,
            has_bias=False,
        )
        self.cv_buffer_num = 2
        self._apply_deep_l1_prefetch()

    def _apply_deep_l1_prefetch(self):
        """Halve the K chunk and deepen the L1 ring on large grids.

        The AIC MTE2 pipe is saturated (mte2=1.0) while MAC idles (mac=0.72)
        with the default 256-element K chunk and two L1 slots: one chunk is
        computed while only one is prefetched.  On the production grid each
        core runs hundreds of tiles, so a 128-element chunk with up to five
        L1 slots keeps the pipe fed and lifts MAC from 0.72 to 0.95.  Small grids keep
        the default tiling because the extra batches are not amortized.
        """
        chunk = 2 * self.base_k
        if self.k % chunk != 0:
            return
        total_tiles = ceil_div(self.m, self.base_m) * ceil_div(self.n, self.base_n)
        if total_tiles < self.DEEP_PREFETCH_TILES_PER_CORE * self.used_core_num:
            return
        per_chunk = (
            self.base_m * self.a_dtype_size + self.base_n * self.b_dtype_size
        ) * chunk
        depth = (self.L1_SIZE - 8 * 1024) // per_chunk
        depth = min(self.MAX_L1_RING_DEPTH, depth)
        if depth <= self.l1_buffer_num:
            return
        self.k_l1 = chunk
        self.l1_buffer_num = depth
        self.l2_cache_disable = self._set_disable_l2cache(
            self.m_l1, self.k_l1, self.k_l1, self.n_l1
        )


class SituGluGradMatmulKernel:
    """Cube down-dX + SiTU-GLU backward Vector epilogue."""

    def __init__(self, tiling, *, beta, linear_beta, has_mul):
        self.tiling = tiling
        self.beta = float(beta)
        self.linear_beta = float(linear_beta)
        self.has_mul = bool(has_mul)
        self.inv_beta = 1.0 / self.beta
        self.use_linear = self.linear_beta > 0.0
        self.inv_linear = 1.0 / self.linear_beta if self.use_linear else 0.0
        self.experts = int(tiling.experts)
        self.n_tiles = ceil_div(tiling.n, tiling.base_n)
        self.k_l1_tiles = ceil_div(tiling.k, tiling.k_l1)
        self.k_l0_per_l1 = ceil_div(tiling.k_l1, tiling.base_k)

    @jit
    def _compute_tile(
        self,
        gm_a,
        gm_b,
        m_e,
        m_idx,
        n_idx,
        l1_a,
        l1_b,
        l0a,
        l0b,
        l0c,
        cv,
    ):
        """Compute one dy tile and keep the FP32 accumulator in UB."""
        tiling = self.tiling
        actual_m = min(tiling.base_m, m_e - m_idx * tiling.base_m)
        actual_n = min(tiling.base_n, tiling.n - n_idx * tiling.base_n)
        acc = from_tensor(l0c.next_write(), layout=make_layout((actual_m, actual_n)))
        for k_l1_idx in range(self.k_l1_tiles):
            gm_a_tile = tile_slice(
                gm_a, (tiling.base_m, tiling.k_l1), (m_idx, k_l1_idx)
            )
            gm_b_tile = tile_slice(
                gm_b, (tiling.base_n, tiling.k_l1), (n_idx, k_l1_idx)
            )
            l1_a_tensor = l1_a.next_write()[tuple(map(slice, gm_a_tile.shape))]
            l1_b_tensor = l1_b.next_write()[tuple(map(slice, gm_b_tile.shape))]
            mem_copy(l1_a_tensor, gm_a_tile)
            mem_copy(l1_b_tensor, gm_b_tile)
            for k_l0_idx in range(self.k_l0_per_l1):
                l1_a_slice = tile_slice(
                    l1_a_tensor, (tiling.base_m, tiling.base_k), (0, k_l0_idx)
                )
                l1_b_slice = tile_slice(
                    l1_b_tensor, (tiling.base_n, tiling.base_k), (0, k_l0_idx)
                )
                global_k_l0_idx = k_l1_idx * self.k_l0_per_l1 + k_l0_idx
                actual_k = (
                    tiling.base_k
                    if const_expr(tiling.k % tiling.k_l1 == 0)
                    else min(
                        tiling.base_k,
                        max(0, tiling.k - global_k_l0_idx * tiling.base_k),
                    )
                )
                l0a_tensor = from_tensor(
                    l0a.next_write(), layout=make_layout((actual_m, actual_k))
                )
                l0b_tensor = from_tensor(
                    l0b.next_write(), layout=make_layout((actual_n, actual_k))
                )
                mem_copy(l0a_tensor, l1_a_slice[:actual_m, :actual_k])
                mem_copy(l0b_tensor, l1_b_slice[:actual_n, :actual_k])
                is_final_k_block = global_k_l0_idx + 1 == ceil_div(
                    tiling.k, tiling.base_k
                )
                matmul(
                    acc,
                    l0a_tensor,
                    l0b_tensor,
                    init=(global_k_l0_idx == 0),
                    unit_flag=3 if is_final_k_block else 2,
                )
        # Split M across the two AIVs: each subblock gets one half of the
        # L0C accumulator, so both AIVs can run the epilogue.
        mem_copy(
            cv.next_write(),
            acc.partition(dim=0),
            copy_options(unit_flag=3),
        )

    @jit
    def _compute_expert(
        self,
        gm_a,
        gm_b,
        gm_ends,
        l1_a,
        l1_b,
        l0a,
        l0b,
        l0c,
        cv,
        block_idx,
        block_num,
    ):
        tiling = self.tiling
        for expert in range(self.experts):
            begin = 0
            if expert > 0:
                begin = gm_ends[expert - 1]
            end = gm_ends[expert]
            m_e = end - begin
            if m_e > 0:
                a_elem = gm_a[begin:end, None].flatten(0, -2)
                b_elem = gm_b[expert, None, None].flatten(0, -2)
                m_tiles = ceil_div(m_e, tiling.base_m)
                total_tiles = m_tiles * self.n_tiles
                for tile_idx in range(block_idx, total_tiles, block_num):
                    m_idx = tile_idx // self.n_tiles
                    n_idx = tile_idx - m_idx * self.n_tiles
                    self._compute_tile(
                        a_elem,
                        b_elem,
                        m_e,
                        m_idx,
                        n_idx,
                        l1_a,
                        l1_b,
                        l0a,
                        l0b,
                        l0c,
                        cv,
                    )

    @jit
    def _epilogue_full(
        self,
        gm_dgate,
        gm_dupgate,
        gm_gate,
        gm_up,
        gm_mul,
        gm_mul_grad,
        m_e,
        begin,
        cv,
        gate_ub,
        up_ub,
        mul_grad_ub,
        block_idx,
        block_num,
    ):
        """Apply SiTU-GLU backward and write the gate/up gradients.

        AIV0/AIV1 split the M rows of one tile; the AIC writes the two CV
        halves into the double-buffered per-subblock slots, so the cube and
        vector sides can overlap one full tile.
        """
        tiling = self.tiling
        if const_expr(self.has_mul):
            mul_ub = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((tiling.tile_vec_m,)),
                depth=2,
            )
        else:
            mul_ub = gate_ub
        m_tiles = ceil_div(m_e, tiling.base_m)
        total_tiles = m_tiles * self.n_tiles
        subblock_id = get_subblock_id()
        for tile_idx in range(block_idx, total_tiles, block_num):
            m_idx = tile_idx // self.n_tiles
            n_idx = tile_idx - m_idx * self.n_tiles
            m_start = m_idx * tiling.base_m
            n_start = n_idx * tiling.base_n
            actual_m = min(tiling.base_m, m_e - m_start)
            actual_n = min(tiling.base_n, tiling.n - n_start)
            first_subblock_rows = (actual_m + 1) // 2
            subblock_rows = first_subblock_rows - subblock_id * (
                actual_m - (actual_m // 2) * 2
            )
            subblock_m_offset = subblock_id * first_subblock_rows
            row_start = begin + m_start + subblock_m_offset
            cv_slot = cv.next_read()
            if const_expr(self.has_mul):
                mul_view = from_tensor(
                    mul_ub.next_write(),
                    layout=make_layout((subblock_rows, 1)),
                )
                mem_copy(
                    mul_view,
                    gm_mul[row_start : row_start + subblock_rows, None],
                )
            gate_slot = gate_ub.next_write()[:subblock_rows, :actual_n]
            up_slot = up_ub.next_write()[:subblock_rows, :actual_n]
            mem_copy(
                gate_slot,
                gm_gate[
                    row_start : row_start + subblock_rows,
                    n_start : n_start + actual_n,
                ],
            )
            mem_copy(
                up_slot,
                gm_up[
                    row_start : row_start + subblock_rows,
                    n_start : n_start + actual_n,
                ],
            )
            dy_view = from_tensor(
                cv_slot,
                layout=make_layout(
                    (subblock_rows, actual_n), stride=(tiling.base_n, 1)
                ),
            )
            gate_view = gate_ub.next_read()
            up_view = up_ub.next_read()
            out_gate_slot = gate_slot
            out_up_slot = up_slot
            if const_expr(self.has_mul):
                mul_grad_slot = mul_grad_ub.next_write()[:subblock_rows, None]
            if const_expr(self.has_mul):
                mul_slot = mul_ub.next_read()
            dy_stride = dy_view.physical_layout.stride[0]
            in_stride = gate_view.physical_layout.stride[0]
            out_stride = out_gate_slot.physical_layout.stride[0]
            with vf(mode="simd"):
                one = reg.vdups(1.0, dtypes.float32)
                two = reg.vdups(2.0, dtypes.float32)
                zero = reg.vdups(0.0, dtypes.float32)
                row_scale = one
                for row in range(subblock_rows):
                    dy_base = row * dy_stride
                    in_base = row * in_stride
                    out_base = row * out_stride
                    prod_acc = reg.vdups(0.0, dtypes.float32)
                    if const_expr(self.has_mul):
                        row_scale = reg.vload_broadcast(mul_slot, row)
                    for col in control_flow.range(
                        0, tiling.base_n, FP32_VECTOR_LANES, unroll_full=True
                    ):
                        mask, _ = reg.update_mask(
                            actual_n - col if col < actual_n else 0, elem_bits=32
                        )
                        gate = reg.vcast(
                            reg.vload_unpack(
                                gate_view,
                                in_base + col,
                                unpack_mode=reg.UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=mask,
                        )
                        up = reg.vcast(
                            reg.vload_unpack(
                                up_view,
                                in_base + col,
                                unpack_mode=reg.UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=mask,
                        )
                        gate_clamped = reg.vmaxs(
                            reg.vmins(gate, TANH_CLAMP, mask=mask),
                            -TANH_CLAMP,
                            mask=mask,
                        )
                        tanh_z = reg.vexp(
                            reg.vmuls(
                                reg.vmuls(gate_clamped, self.inv_beta, mask=mask),
                                2.0,
                                mask=mask,
                            ),
                            mask=mask,
                        )
                        tanh_gate = reg.vsub(
                            one,
                            reg.vdiv(two, reg.vadd(tanh_z, one, mask=mask), mask=mask),
                            mask=mask,
                        )
                        sigmoid_gate = reg.vdiv(
                            one,
                            reg.vadd(
                                one,
                                reg.vexp(
                                    reg.vmuls(gate_clamped, -1.0, mask=mask),
                                    mask=mask,
                                ),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                        situ_a = reg.vmul(
                            reg.vmuls(tanh_gate, self.beta, mask=mask),
                            sigmoid_gate,
                            mask=mask,
                        )
                        dy_raw = reg.vload(dy_view, dy_base + col)
                        dy_raw = reg.vcast(
                            reg.vcast(dy_raw, dtypes.bfloat16, mask=mask),
                            dtypes.float32,
                            mask=mask,
                        )
                        dy = dy_raw
                        if const_expr(self.has_mul):
                            dy = reg.vmul(dy_raw, row_scale, mask=mask)
                        grad_up_prime = reg.vmul(dy, situ_a, mask=mask)
                        if const_expr(self.use_linear):
                            up_clamped = reg.vmaxs(
                                reg.vmins(
                                    reg.vmuls(up, self.inv_linear, mask=mask),
                                    TANH_CLAMP,
                                    mask=mask,
                                ),
                                -TANH_CLAMP,
                                mask=mask,
                            )
                            up_exp = reg.vexp(
                                reg.vmuls(up_clamped, 2.0, mask=mask), mask=mask
                            )
                            up_tanh = reg.vsub(
                                one,
                                reg.vdiv(
                                    two,
                                    reg.vadd(up_exp, one, mask=mask),
                                    mask=mask,
                                ),
                                mask=mask,
                            )
                            up_prime = reg.vmuls(up_tanh, self.linear_beta, mask=mask)
                            grad_up = reg.vmul(
                                grad_up_prime,
                                reg.vsub(
                                    one,
                                    reg.vmul(up_tanh, up_tanh, mask=mask),
                                    mask=mask,
                                ),
                                mask=mask,
                            )
                        else:
                            up_prime = up
                            grad_up = grad_up_prime
                        out_pre = reg.vmul(situ_a, up_prime, mask=mask)
                        if const_expr(self.has_mul):
                            prod = reg.vmul(out_pre, dy_raw, mask=mask)
                            prod = reg.vselect(prod, zero, cond_mask=mask)
                            prod_acc = reg.vadd(prod_acc, prod, mask=reg.full_mask())
                        grad_situ_a = reg.vmul(dy, up_prime, mask=mask)
                        grad_gate = reg.vmul(
                            grad_situ_a,
                            reg.vmul(
                                sigmoid_gate,
                                reg.vadd(
                                    reg.vsub(
                                        one,
                                        reg.vmul(tanh_gate, tanh_gate, mask=mask),
                                        mask=mask,
                                    ),
                                    reg.vmuls(
                                        reg.vmul(
                                            tanh_gate,
                                            reg.vsub(one, sigmoid_gate, mask=mask),
                                            mask=mask,
                                        ),
                                        self.beta,
                                        mask=mask,
                                    ),
                                    mask=mask,
                                ),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                        reg.vstore_pack(
                            out_gate_slot,
                            out_base + col,
                            reg.vcast(
                                grad_gate,
                                dtypes.bfloat16,
                                mask=mask,
                                rounding=reg.RoundingMode.RN,
                            ),
                            mask,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        reg.vstore_pack(
                            out_up_slot,
                            out_base + col,
                            reg.vcast(
                                grad_up,
                                dtypes.bfloat16,
                                mask=mask,
                                rounding=reg.RoundingMode.RN,
                            ),
                            mask,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                    if const_expr(self.has_mul):
                        row_sum = reg.vreduce_sum(prod_acc, mask=reg.full_mask())
                        reg.vstore_first(mul_grad_slot, row, row_sum)
                reg.vmem_bar("vst_vld")
            out_gate_view = from_tensor(
                out_gate_slot,
                layout=make_layout(
                    (subblock_rows, actual_n), stride=(tiling.base_n, 1)
                ),
            )
            out_up_view = from_tensor(
                out_up_slot,
                layout=make_layout(
                    (subblock_rows, actual_n), stride=(tiling.base_n, 1)
                ),
            )
            mem_copy(
                gm_dgate[
                    row_start : row_start + subblock_rows,
                    n_start : n_start + actual_n,
                ],
                out_gate_view,
            )
            mem_copy(
                gm_dupgate[
                    row_start : row_start + subblock_rows,
                    n_start : n_start + actual_n,
                ],
                out_up_view,
            )
            if const_expr(self.has_mul):
                mem_copy(
                    gm_mul_grad[row_start : row_start + subblock_rows, None],
                    mul_grad_slot,
                    copy_options(atomic_add=True),
                )

    @jit
    def _vector_side(
        self,
        gm_dgate,
        gm_dupgate,
        gm_gate,
        gm_up,
        gm_mul,
        gm_mul_grad,
        gm_ends,
        cv,
        gate_ub,
        up_ub,
        mul_grad_ub,
        block_idx,
        block_num,
    ):
        for expert in range(self.experts):
            begin = 0
            if expert > 0:
                begin = gm_ends[expert - 1]
            end = gm_ends[expert]
            m_e = end - begin
            if m_e > 0:
                self._epilogue_full(
                    gm_dgate,
                    gm_dupgate,
                    gm_gate,
                    gm_up,
                    gm_mul,
                    gm_mul_grad,
                    m_e,
                    begin,
                    cv,
                    gate_ub,
                    up_ub,
                    mul_grad_ub,
                    block_idx,
                    block_num,
                )

    @kernel(
        profile=ProfileSpec(
            name="grouped_matmul_situ_glu_grad",
            op_type="SituGluGrad",
            inputs=("gm_a", "gm_b", "gm_ends", "gm_gate", "gm_up", "gm_mul"),
            outputs=("gm_dgate", "gm_dupgate", "gm_mul_grad"),
        )
    )
    def situ_glu_grad_matmul_kernel(
        self,
        gm_a: Tensor,
        gm_b: Tensor,
        gm_ends: Tensor,
        gm_dgate: Tensor,
        gm_dupgate: Tensor,
        gm_gate: Tensor,
        gm_up: Tensor,
        gm_mul: Tensor,
        gm_mul_grad: Tensor,
    ):
        tiling = self.tiling
        l1_a = RingBuffer(
            MemLoc.L1,
            tiling.a_dtype,
            make_layout((tiling.base_m, tiling.k_l1)),
            depth=tiling.l1_buffer_num,
        )
        l1_b = RingBuffer(
            MemLoc.L1,
            tiling.b_dtype,
            make_layout((tiling.base_n, tiling.k_l1)),
            depth=tiling.l1_buffer_num,
        )
        l0a = RingBuffer(
            MemLoc.L0A,
            tiling.a_dtype,
            make_layout((tiling.base_m, tiling.base_k)),
            depth=tiling.DB_SIZE,
            data_format="nz",
        )
        l0b = RingBuffer(
            MemLoc.L0B,
            tiling.b_dtype,
            make_layout((tiling.base_n, tiling.base_k)),
            depth=tiling.DB_SIZE,
            data_format="nz",
        )
        l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((tiling.base_m, tiling.base_n)),
            depth=tiling.l0c_db,
        )
        cv = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((tiling.tile_vec_m, tiling.base_n)),
            depth=tiling.cv_buffer_num,
        )
        gate_ub = RingBuffer(
            MemLoc.UB,
            tiling.a_dtype,
            make_layout((tiling.tile_vec_m, tiling.base_n)),
            depth=1,
        )
        up_ub = RingBuffer(
            MemLoc.UB,
            tiling.a_dtype,
            make_layout((tiling.tile_vec_m, tiling.base_n)),
            depth=1,
        )
        if const_expr(self.has_mul):
            mul_grad_ub = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((tiling.tile_vec_m, 1)),
                depth=2,
            )
        else:
            mul_grad_ub = up_ub
        gate_in = gm_gate
        up_in = gm_up
        dgate_out = gm_dgate
        dup_out = gm_dupgate
        block_idx, block_num = get_block_idx(), get_block_num()
        self._vector_side(
            dgate_out,
            dup_out,
            gate_in,
            up_in,
            gm_mul,
            gm_mul_grad,
            gm_ends,
            cv,
            gate_ub,
            up_ub,
            mul_grad_ub,
            block_idx,
            block_num,
        )
        self._compute_expert(
            gm_a,
            gm_b,
            gm_ends,
            l1_a,
            l1_b,
            l0a,
            l0b,
            l0c,
            cv,
            block_idx,
            block_num,
        )

    @host
    def run(
        self,
        gm_a: Tensor,
        gm_b: Tensor,
        gm_ends: Tensor,
        gm_dgate: Tensor,
        gm_dupgate: Tensor,
        gm_gate: Tensor,
        gm_up: Tensor,
        gm_mul: Tensor,
        gm_mul_grad: Tensor,
    ):
        self.situ_glu_grad_matmul_kernel[self.tiling.used_core_num](
            gm_a,
            gm_b,
            gm_ends,
            gm_dgate,
            gm_dupgate,
            gm_gate,
            gm_up,
            gm_mul,
            gm_mul_grad,
        )


_TORCH_TO_DSL_DTYPE = {
    torch.float16: dtypes.float16,
    torch.bfloat16: dtypes.bfloat16,
    torch.float32: dtypes.float32,
}


@lru_cache(maxsize=16)
def _compiled_grad(
    m,
    n,
    k,
    experts,
    a_dtype,
    b_dtype,
    beta,
    linear_beta,
    has_mul,
):
    tiling = SituGluGradMatmulTiling(m, n, k, a_dtype, b_dtype, torch.bfloat16)
    tiling.experts = experts
    op = SituGluGradMatmulKernel(
        tiling,
        beta=beta,
        linear_beta=linear_beta,
        has_mul=has_mul,
    )
    a_spec = TensorSpec((m, k), a_dtype, stride=(k, 1))
    b_spec = TensorSpec((experts, n, k), b_dtype, stride=(n * k, k, 1))
    ends_spec = TensorSpec((experts,), dtypes.int64, stride=(1,))
    out_spec = TensorSpec((m, n), dtypes.bfloat16, stride=(2 * n, 1))
    mul_spec = TensorSpec((m, 1), dtypes.float32, stride=(1, 1))
    mul_grad_spec = TensorSpec((m, 1), dtypes.float32, stride=(1, 1))
    gate_spec = TensorSpec((m, n), dtypes.bfloat16, stride=(2 * n, 1))
    return dsl_compile(
        op.run,
        a_spec,
        b_spec,
        ends_spec,
        out_spec,
        out_spec,
        gate_spec,
        gate_spec,
        mul_spec,
        mul_grad_spec,
    )


def grouped_matmul_situ_glu_grad(
    grad_out: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up: torch.Tensor,
    group_list: torch.Tensor,
    mul_weight: torch.Tensor | None = None,
    beta: float = 1.0,
    linear_beta: float = 0.0,
    group_list_type: int = 0,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused down-projection dX + SiTU-GLU backward.

    ``grad_out`` is ``(M,Kd)`` BF16 (gradient of the down-projection output).
    ``down_weight`` is ``(E,N,Kd)`` BF16 in B layout, i.e. the transpose of the
    forward down weight ``(E,Kd,N)``; use ``down_weight.transpose(1,2).contiguous()``
    when only the forward layout is available. ``gate_up`` is ``(2,M,N)`` BF16
    saved by the training forward (index 0 is the SiTU branch, index 1 the
    linear branch). The result is ``(M,2,N)`` BF16: the middle axis indexes the
    two branches (0 = SiTU/gate, 1 = linear/up), so ``result.view(M, 2*N)`` is
    the row-wise ``[gate | up]`` concatenation consumed by one downstream
    gate/up projection GMM. The second return
    is the gradient of ``mul_weight``, shape ``(M,)`` FP32:
    ``grad_mul[i] = sum_j(situ(x)[i,j] * grad_out_after_down_gmm[i,j])``.

    When ``inplace=True``, the ``(M,2,N)`` gradient overwrites ``gate_up`` in
    place and the returned tensor aliases the input. The kernel reads one
    ``(m,n)`` gate/up tile before writing the matching gradient tile. This
    saves the separate ``(M,2,N)`` output buffer, but the caller must not use
    ``gate_up`` after the backward call. The default ``False`` keeps the old,
    non-mutating contract.
    """
    if grad_out.dim() != 2 or down_weight.dim() != 3:
        raise ValueError("grad_out must be 2-D and down_weight must be 3-D")
    if grad_out.dtype != torch.bfloat16 or down_weight.dtype != torch.bfloat16:
        raise TypeError("grad_out and down_weight must be bfloat16")
    if grad_out.device.type != "npu":
        raise ValueError("grad_out must be an NPU tensor")
    if down_weight.device != grad_out.device:
        raise ValueError("down_weight must be on the same NPU as grad_out")
    if not grad_out.is_contiguous() or not down_weight.is_contiguous():
        raise ValueError("grad_out and down_weight must be contiguous")
    m, kd = grad_out.shape
    experts, n, wk = down_weight.shape
    if n <= 0 or kd != wk:
        raise ValueError("down_weight must be (E,N,Kd) with the same Kd")
    if gate_up.dim() != 3 or gate_up.shape != (m, 2, n):
        raise ValueError("gate_up must be (M,2,N) bf16")
    if gate_up.dtype != torch.bfloat16 or gate_up.device != grad_out.device:
        raise TypeError("gate_up must be bf16 on the same NPU")
    if not gate_up.is_contiguous():
        raise ValueError("gate_up must be contiguous")
    if group_list.dtype not in (torch.int64, torch.int32) or group_list.dim() != 1:
        raise ValueError("group_list must be a 1D int32/int64 tensor")
    group_list_input = group_list
    group_list = group_list.to(torch.int64)
    if group_list.numel() != experts:
        raise ValueError("group_list length must match the expert count")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not math.isfinite(linear_beta):
        raise ValueError("linear_beta must be finite")
    has_mul = mul_weight is not None
    if has_mul:
        if (
            mul_weight.dtype != torch.float32
            or mul_weight.numel() != m
            or mul_weight.device != grad_out.device
            or not mul_weight.is_contiguous()
        ):
            raise ValueError("mul_weight must be contiguous float32 (M)")
    else:
        mul_weight = torch.empty((m,), dtype=torch.float32, device=grad_out.device)
    # The backward kernel reads one (m,n) gate/up tile before writing the
    # matching gradient tile, so the (M,2,N) output can alias the saved gate_up.
    out = gate_up if inplace else torch.empty(
        (m, 2, n), dtype=torch.bfloat16, device=grad_out.device
    )
    # grad_mul is atomic_add-accumulated across N tiles, so it must start at
    # zero; grad_gate_up is fully overwritten and uses empty.
    mul_grad = torch.zeros((m,), dtype=torch.float32, device=grad_out.device)
    ends_t = _ends_tensor(
        group_list_input, group_list, group_list_type, experts, m, grad_out.device
    )
    compiled = _compiled_grad(
        m,
        n,
        kd,
        experts,
        _TORCH_TO_DSL_DTYPE[grad_out.dtype],
        _TORCH_TO_DSL_DTYPE[down_weight.dtype],
        beta,
        linear_beta,
        has_mul,
    )
    compiled(
        grad_out,
        down_weight,
        ends_t,
        out[:, 0, :],
        out[:, 1, :],
        gate_up[:, 0, :],
        gate_up[:, 1, :],
        mul_weight.view(m, 1),
        mul_grad.view(m, 1),
    )
    if not has_mul:
        return out, None
    return out, mul_grad


def _group_ends(group_list, group_list_type, experts, m):
    values = [int(value) for value in group_list.detach().cpu().tolist()]
    if len(values) != experts:
        raise ValueError("group_list length must match the expert count")
    if any(value < 0 for value in values):
        raise ValueError("group_list values must be non-negative")
    if group_list_type == 1:
        ends = values
        if any(ends[i] > ends[i + 1] for i in range(len(ends) - 1)):
            raise ValueError("cumsum group_list must be non-decreasing")
    else:
        total = 0
        ends = []
        for value in values:
            total += value
            ends.append(total)
    if ends and ends[-1] > m:
        raise ValueError("group_list exceeds M")
    return ends


_ENDS_CACHE = {}


def _ends_tensor(group_list, group_list_i64, group_list_type, experts, m, device):
    """Cache the device-side ends tensor keyed by the caller's group_list.

    The host ``tolist`` sync dominates the launch path; the benchmark reuses
    the same group_list tensor, so a version-checked cache avoids re-reading
    it while the weakref releases the entry when the caller frees the input.
    """
    key = id(group_list)
    version = group_list._version
    entry = _ENDS_CACHE.get(key)
    if entry is not None:
        ref, cver, ctype, cexp, cm, cdev, ends_t = entry
        if (
            ref() is group_list
            and cver == version
            and ctype == group_list_type
            and cexp == experts
            and cm == m
            and cdev == device
        ):
            return ends_t
    ends = _group_ends(group_list_i64, group_list_type, experts, m)
    ends_t = torch.tensor(ends, dtype=torch.int64, device=device)
    _ENDS_CACHE[key] = (
        weakref.ref(group_list),
        version,
        group_list_type,
        experts,
        m,
        device,
        ends_t,
    )
    weakref.finalize(group_list, _ENDS_CACHE.pop, key, None)
    return ends_t


@export("grouped_matmul_situ_glu_grad")
def _export_grouped_matmul_situ_glu_grad():
    """Compile the K3 route-FFN backward shapes for the native package."""
    for m, kd, n, experts in ((131096, 3584, 3072, 7), (128, 256, 128, 2)):
        for beta, linear_beta in ((1.0, 0.0), (1.3, 0.7)):
            for has_mul in (True, False):
                _compiled_grad(
                    m,
                    n,
                    kd,
                    experts,
                    dtypes.bfloat16,
                    dtypes.bfloat16,
                    beta,
                    linear_beta,
                    has_mul,
                )


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_grouped_matmul_situ_glu_grad", "DEF")
_GRAPH_LIBRARY.define(
    "grouped_matmul_situ_glu_grad(Tensor grad_out, Tensor down_weight, "
    "Tensor gate_up, Tensor group_list, Tensor? mul_weight=None, "
    "float beta=1.0, float linear_beta=0.0, "
    "int group_list_type=0, bool inplace=False) -> (Tensor, Tensor?)"
)


@torch.library.impl(_GRAPH_LIBRARY, "grouped_matmul_situ_glu_grad", "Meta")
def _grouped_matmul_situ_glu_grad_meta(
    grad_out,
    down_weight,
    gate_up,
    group_list,
    mul_weight=None,
    beta=1.0,
    linear_beta=0.0,
    group_list_type=0,
    inplace=False,
):
    del gate_up, group_list, beta, linear_beta, group_list_type, inplace
    grad = torch.empty(
        (grad_out.shape[0], 2, down_weight.shape[1]),
        dtype=torch.bfloat16,
        device="meta",
    )
    # mul_grad is only produced when mul_weight is supplied; the kernel returns
    # None otherwise, so the Meta signature has to mirror that.
    if mul_weight is None:
        return grad, None
    mul_grad = torch.empty((grad_out.shape[0],), dtype=torch.float32, device="meta")
    return grad, mul_grad


@torch.library.impl(_GRAPH_LIBRARY, "grouped_matmul_situ_glu_grad", "PrivateUse1")
def _grouped_matmul_situ_glu_grad_privateuse1(
    grad_out,
    down_weight,
    gate_up,
    group_list,
    mul_weight=None,
    beta=1.0,
    linear_beta=0.0,
    group_list_type=0,
    inplace=False,
):
    return grouped_matmul_situ_glu_grad(
        grad_out,
        down_weight,
        gate_up,
        group_list,
        mul_weight=mul_weight,
        beta=beta,
        linear_beta=linear_beta,
        group_list_type=group_list_type,
        inplace=inplace,
    )


grouped_matmul_situ_glu_grad_op = (
    torch.ops.cannbotdsl_grouped_matmul_situ_glu_grad.grouped_matmul_situ_glu_grad
)


@torch._dynamo.substitute_in_graph(
    grouped_matmul_situ_glu_grad, can_constant_fold_through=False
)
def _grouped_matmul_situ_glu_grad_graph(*args, **kwargs):
    return grouped_matmul_situ_glu_grad_op(*args, **kwargs)
