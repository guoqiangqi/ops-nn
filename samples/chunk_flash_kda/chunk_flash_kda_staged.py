# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""ChunkFlashKDA matrix and recurrence pipeline, consuming scaled Q and C32/C64 gate prefixes."""

from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops import reg as reg_ops
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import vpack, vreinterpret, vreinterpret_lanes, vstore_strided
from cannbotdsl.ops.reg import (
    vgather,
    vmadd,
    vbitwise_and,
    vshl,
    PackMode,
    UnpackMode,
    mask_xor,
    veq,
    varange,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdups,
    vexp,
    vexp_sub,
    vload,
    vload_broadcast,
    vload_unpack,
    vmem_bar,
    vmul,
    vmuls,
    vstore,
    vstore_pack,
)
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.sync import (
    cube_fill_l1_zero,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    cube_sync_pipe,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import idx2crd, reinterpret, tile_slice
from cannbotdsl import Array
from .chunk_flash_kda_metadata import (
    ABI_VERSION,
    HEADER_ABI_VERSION,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STAGE12_ROUND_NUM,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    HEADER_WORDS,
    MAGIC,
    MAX_AIC_CORES,
    STATUS_OK,
    TEMPLATE_STAGED,
)



CHUNK_SIZE = 64


SUPPORTED_HEAD_DIM = 128


HALF_CHUNK_SIZE = CHUNK_SIZE // 2


D_HALF = SUPPORTED_HEAD_DIM // 2


_L2_CACHE_LAST_USE = 1


_L2_CACHE_DISABLE = 4


@jit
def begin_exchange_gate(gm, block, subblock, outgoing, incoming, event_out: int, event_in: int):
    vec_sync_notify(PIPE.V, PIPE.MTE3, event_out)
    vec_sync_wait(PIPE.V, PIPE.MTE3, event_out)
    mem_copy(gm[block, subblock, 0:outgoing.shape[0] * 2, None].reshape((outgoing.shape[0] * 2, 64)), outgoing.reshape((outgoing.shape[0] * 2, 64)))
    vec_sync_block_arrive(PIPE.MTE3, 10, mode=1)
    vec_sync_block_wait(PIPE.MTE2, 10, mode=1)
    mem_copy(incoming.reshape((incoming.shape[0] * 2, 64)), gm[block, 1 - subblock, 0:incoming.shape[0] * 2, None].reshape((incoming.shape[0] * 2, 64)))
    vec_sync_notify(PIPE.MTE2, PIPE.V, event_in)


@jit
def finish_exchange_gate(event_in: int):
    vec_sync_wait(PIPE.MTE2, PIPE.V, event_in)
    vec_sync_block_arrive(PIPE.MTE2, 11, mode=1)
    vec_sync_block_wait(PIPE.MTE3, 11, mode=1)


@jit
def snapshot_gate_boundaries(outgoing, incoming, refs, total, offset, subblock, gate_chunk_size, valid_rows):
    """Save full-block boundaries without modifying the input prefix coordinates."""
    with vf(mode="simd"):
        m, _ = reg_ops.update_mask(64, elem_bits=32)
        zero = reg_ops.vdups(0.0, dtypes.float32, mask=m)
        for d in range_constexpr(2):
            own_total = reg_ops.vload(outgoing, d * 64)
            peer_total = reg_ops.vload(incoming, d * 64)
            own_center = reg_ops.vload(outgoing, 128 + d * 64)
            peer_center = reg_ops.vload(incoming, 128 + d * 64)
            front = own_center
            back = reg_ops.vadd(own_total, peer_center, mask=m)
            full_total = reg_ops.vadd(own_total, peer_total, mask=m)
            peer_offset = zero
            if subblock == 1:
                front = peer_center
                back = reg_ops.vadd(peer_total, own_center, mask=m)
                full_total = reg_ops.vadd(peer_total, own_total, mask=m)
                peer_offset = peer_total
            if gate_chunk_size == 64:
                back = peer_center
                full_total = peer_total
                peer_offset = zero
                if subblock == 1:
                    front = peer_center
                    back = own_center
                    full_total = own_total
                if valid_rows <= 32:
                    full_total = own_total
                    if subblock == 1:
                        full_total = peer_total
                    back = full_total
            reg_ops.vstore(refs, 128 + d * 64, front, m)
            reg_ops.vstore(refs, 384 + d * 64, back, m)
            reg_ops.vstore(total, d * 64, full_total, m)
            reg_ops.vstore(offset, d * 64, peer_offset, m)
        reg_ops.vmem_bar("vst_vld")


def _valid_rows_view(full_tile, valid_rows, cols: int):
    """Clip a rebased packed-TND tile to this logical sequence."""
    return full_tile[:valid_rows, :cols]


def _o_head_chunk_tile(gm_O, seq_idx, chunk_idx, dv_base, dv_idx, valid_rows):
    """Return one logical BNSD output chunk while preserving physical strides."""
    nv = gm_O.shape[1]
    batch_idx = seq_idx // nv
    head_idx = seq_idx - batch_idx * nv
    full_chunk = tile_slice(gm_O[batch_idx, head_idx, None, None], (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk_idx, 0))
    column_tile = tile_slice(full_chunk, (CHUNK_SIZE, dv_base), (0, dv_idx))
    return _valid_rows_view(column_tile, valid_rows, dv_base)


@jit
def nd2nz_tile(dst, src, elem_bits: int = 16):
    rows, cols = src.shape
    src_stride = src.physical_layout.stride[0]
    dst_stride = dst.physical_layout.stride[0]
    n0 = 256 // elem_bits
    block_stride = dst_stride * elem_bits // 256
    with vf(mode="simd"):
        for row in range(rows):
            remaining = reg_ops.mask_counter(cols)
            for col in range(0, cols, 2048 // elem_bits):
                mask, remaining = reg_ops.update_mask(remaining, elem_bits=elem_bits)
                values = reg_ops.vload(src, row * src_stride + col)
                offset = row * n0 + col // n0 * dst_stride
                reg_ops.vstore_strided(dst, offset, values, mask, block_stride=block_stride, repeat_stride=0)


@jit
def cast_fp32_state_to_bf16_nz(dst, src):
    rows, _ = src.shape
    src_stride = src.physical_layout.stride[0]
    dst_stride = dst.physical_layout.stride[0]
    with vf(mode="simd"):
        lane_mask, _ = update_mask(D_HALF, elem_bits=32)
        store_mask, _ = update_mask(D_HALF, elem_bits=16)
        for row in dsl_range(0, rows, 1, unroll=4):
            value = vload(src, row * src_stride)
            packed = cast_and_pack_bf16(value, lane_mask)
            vstore_strided(dst, row * 16, packed, store_mask, block_stride=dst_stride // 16)


VL = 64


NEUMANN_BLOCK_SIZE = 16


NEUMANN_DIAG_BLOCK_NUM = 4


NEUMANN_FRACTAL_ELEMS = 256


class StageTwoMatmul:
    def __init__(self, *, dv_base: int, shared=None):
        self.dv_base = dv_base
        if shared is None:
            self.l0a_chunk = RingBuffer(
                MemLoc.L0A,
                dtypes.bfloat16,
                make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                depth=2,
            )
            self.l0a_kr_t = RingBuffer(
                MemLoc.L0A,
                dtypes.float32,
                make_layout((dv_base, 32)),
                depth=1,
            ).next_write()
            self.l0a_mqk = RingBuffer(
                MemLoc.L0A,
                dtypes.float32,
                make_layout((CHUNK_SIZE, 32)),
                depth=1,
            ).next_write()
            self.l0b_u = RingBuffer(
                MemLoc.L0B,
                dtypes.float32,
                make_layout((dv_base, 32)),
                depth=1,
            ).next_write()
            self.l0b_state = RingBuffer(
                MemLoc.L0B,
                dtypes.bfloat16,
                make_layout((dv_base, SUPPORTED_HEAD_DIM)),
                depth=1,
            ).next_write()
            self.l0b_kr = RingBuffer(
                MemLoc.L0B,
                dtypes.float32,
                make_layout((SUPPORTED_HEAD_DIM, 32)),
                depth=1,
            ).next_write()
            self.l0c_u = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, dv_base)), depth=1).next_write()
            self.l0c_o = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, dv_base)), depth=1).next_write()
            self.l0c_state = RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((dv_base, SUPPORTED_HEAD_DIM)),
                depth=1,
            ).next_write()
        else:
            self.l0a_chunk = shared.l0a_chunk
            self.l0a_kr_t = reinterpret(shared.l0a_kr_t, layout=make_layout((dv_base, 32)), data_format="nz")
            self.l0a_mqk = shared.l0a_mqk
            self.l0b_u = reinterpret(shared.l0b_u, layout=make_layout((dv_base, 32)), data_format="nz")
            self.l0b_state = reinterpret(shared.l0b_state, layout=make_layout((dv_base, SUPPORTED_HEAD_DIM)), data_format="nz")
            self.l0b_kr = shared.l0b_kr
            self.l0c_u = shared.l0c_u
            self.l0c_o = shared.l0c_o
            self.l0c_state = shared.l0c_state

    @staticmethod
    def load_k_cumdecay(k_cumdecay_l1, gm_tile):
        mem_copy(k_cumdecay_l1.next_write(), gm_tile)

    @staticmethod
    def load_q_decayed(q_decayed_l1, gm_tile):
        mem_copy(q_decayed_l1.next_write(), gm_tile)

    @staticmethod
    def load_k_restored(k_restored_l1, gm_tile):
        mem_copy(k_restored_l1.next_write(), gm_tile, options=copy_options(l2_cache_ctl=_L2_CACHE_LAST_USE))

    @staticmethod
    def load_mqk(mqk_l1, gm_tile):
        mem_copy(mqk_l1.next_write(), gm_tile, options=copy_options(l2_cache_ctl=_L2_CACHE_LAST_USE))

    def load_state(self, state_l1):
        mem_copy(
            self.l0b_state,
            reinterpret(state_l1.next_read(), layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz"),
        )

    def compute_w_state(self, w_l1):
        mem_copy(self.l0a_chunk.next_write(), w_l1.next_read())
        matmul(
            self.l0c_u[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_chunk.next_read(),
            self.l0b_state, init=True,
        )








    def compute_q_state(self, q_decayed_l1):
        mem_copy(self.l0a_chunk.next_write(), q_decayed_l1.next_read())
        matmul(
            self.l0c_o[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_chunk.next_read(),
            self.l0b_state, init=True,
        )

    @jit
    def load_k_restored_operand(self, k_restored_l1, valid_rows):
        self.k_restored_input = k_restored_l1.next_read()

    @jit
    def load_mqk_operand(self, mqk_l1, valid_rows):
        self.mqk_input = mqk_l1.next_read()

    @jit
    def update_state(self, u_slot, valid_rows):
        self._update_state_tail(u_slot, valid_rows)

    @jit
    def accumulate_mqk_u(self, u_slot, valid_rows):
        self._accumulate_mqk_u_tail(u_slot, valid_rows)

    def store_u_delta(self, ub):
        mem_copy(
            ub,
            (tile_slice(
                self.l0c_u[0:CHUNK_SIZE, 0:self.dv_base], (CHUNK_SIZE, self.dv_base),
                (0, 0),
            )).partition(
                dim=0,
            ),
        )

    def store_output(self, gm_tile):
        """用源视图的有效行列限定 FIXPIPE 尾块写回。"""
        mem_copy(
            gm_tile, self.l0c_o[0:CHUNK_SIZE, 0:self.dv_base][:gm_tile.shape[0], :gm_tile.shape[1]],
            options=copy_options(l2_cache_ctl=_L2_CACHE_DISABLE),
        )

    def store_state_delta(self, ub):
        mem_copy(
            ub,
            (reinterpret(self.l0c_state, layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz")).partition(dim=1),
        )



    def _update_state_tail(self, u_slot, valid_rows):
        for part in range_constexpr(2):
            begin = part * 32
            mem_copy(self.l0a_kr_t, u_slot[begin:begin + 32, 0:self.dv_base].permute(1, 0))
            mem_copy(self.l0b_kr, self.k_restored_input[begin:begin + 32, 0:SUPPORTED_HEAD_DIM].permute(1, 0))
            matmul(reinterpret(self.l0c_state, layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz"),
                self.l0a_kr_t, self.l0b_kr, init=part == 0)

    def _accumulate_mqk_u_tail(self, u_slot, valid_rows):
        for part in range_constexpr(2):
            begin = part * 32
            mem_copy(self.l0b_u, u_slot[begin:begin + 32, 0:self.dv_base].permute(1, 0))
            mem_copy(self.l0a_mqk, self.mqk_input[0:CHUNK_SIZE, begin:begin + 32])
            matmul(self.l0c_o[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_mqk, self.l0b_u, init=False)


class StageTwoVector:
    def __init__(self, *, u_row_block: int, dv_base: int, shared=None):
        self.dv_base = dv_base
        self.u_row_block = u_row_block
        self.half_dk = D_HALF
        if shared is None:
            self.ub_state_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)))
            self.tmp_u_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((u_row_block, dv_base)))
            self.state_nz = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((self.dv_base, self.half_dk)),
                depth=1,
                physical_layout=make_layout((((self.half_dk) + 16 - 1) // 16, ((self.dv_base) + 15) // 16, 16, 16), stride=((((self.dv_base) + 15) // 16) * 256 + 16, 256, 16, 1)),
                data_format="nz",
            ).next_write()
            self.u_nz = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((u_row_block, dv_base)),
                depth=1,
                physical_layout=make_layout(((dv_base + 7) // 8, (u_row_block + 15) // 16, 16, 8), stride=(((u_row_block + 15) // 16) * 128 + 8, 128, 8, 1)),
                data_format="nz",
            ).next_write()
            self.state_in = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)), depth=1).next_write()
            self.state_out = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)), depth=1).next_write()
            self.u_in = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((u_row_block, dv_base)), depth=2)
        else:
            self.ub_state_fp32 = shared.ub_state_fp32
            self.tmp_u_fp32 = shared.tmp_u_fp32.flatten()[0:u_row_block * dv_base,].reshape((u_row_block, dv_base))
            self.state_nz = shared.state_nz
            self.u_nz = shared.u_nz
            self.state_in = shared.state_in
            self.state_out = shared.state_out
            self.u_in = shared.u_in

    @staticmethod
    def load_gamma_col(gamma_ub, gamma_col):
        slot = gamma_ub.next_write()
        mem_copy(slot, gamma_col)

    def load_initial_state_and_write_l1(self, current_state, state_l1, subblock_idx):
        in_slot = self.state_in.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        in_read = in_slot
        in_read = in_read[tuple(map(slice, current_state.shape))]
        mem_copy(in_read, current_state)
        ub_state = self.ub_state_fp32.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        mem_copy(ub_state, in_read)
        self._produce_state_l1(state_l1, subblock_idx)


    @jit
    def scale_and_add_delta(self, tmp_delta, gamma_ub):
        """Fuse state decay and delta accumulation into one full-state VF pass."""
        gamma_read = gamma_ub.next_read()
        ub_gamma = gamma_read
        ub_state = self.ub_state_fp32.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        delta = tmp_delta
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            gamma_vec = vload(ub_gamma, 0)
            for base in dsl_range(0, self.dv_base * self.half_dk, VL, unroll=4):
                state_v = vload(ub_state, base)
                delta_v = vload(delta, base)
                state_scaled = vmul(state_v, gamma_vec, mask=mask)
                state_next = vadd(state_scaled, delta_v, mask=mask)
                vstore(ub_state, base, state_next, mask)

    @jit
    def update_and_publish_state(self, tmp_delta, gamma_ub, state_l1, subblock_idx):
        gamma = gamma_ub.next_read()
        state = self.ub_state_fp32.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        nz = reinterpret(self.state_nz, layout=make_layout((self.dv_base, self.half_dk)), data_format="nz", physical_layout=make_layout(((self.half_dk + 15) // 16, (self.dv_base + 15) // 16, 16, 16), stride=(((self.dv_base + 15) // 16) * 256 + 16, 256, 16, 1)))
        nz_stride = nz.physical_layout.stride[0]
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            store_mask, _ = update_mask(D_HALF, elem_bits=16)
            gamma_value = vload(gamma, 0)
            for row in dsl_range(0, self.dv_base, 1, unroll=4):
                offset = row * D_HALF
                state_value = vload(state, offset)
                delta_value = vload(tmp_delta, offset)
                scaled_state = vmul(state_value, gamma_value, mask=lane_mask)
                next_state = vadd(scaled_state, delta_value, mask=lane_mask)
                vstore(state, offset, next_state, lane_mask)
                packed = cast_and_pack_bf16(next_state, lane_mask)
                vstore_strided(nz, row * 16, packed, store_mask, block_stride=nz_stride // 16)
        slot = reinterpret(state_l1.next_write(), layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz")
        rows = tile_slice(slot, (self.dv_base, self.half_dk), (0, subblock_idx))
        mem_copy(rows, nz)

    def issue_u_rows(self, gm_u_tile, subblock_idx):
        gm_u_rows = tile_slice(gm_u_tile, (self.u_row_block, self.dv_base), (subblock_idx, 0))
        slot = self.u_in.next_write().flatten()[0:self.u_row_block * self.dv_base,].reshape((self.u_row_block, self.dv_base))
        mem_copy(slot, gm_u_rows)

    @jit
    def finish_u_delta_to_l1(self, u_l1, tmp_u_delta, subblock_idx):
        destination = tile_slice(u_l1.next_write(), (self.u_row_block, self.dv_base), (subblock_idx, 0))
        source = self.u_in.next_read().flatten()[0:self.u_row_block * self.dv_base,].reshape((self.u_row_block, self.dv_base))
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for offset in range(0, self.u_row_block * self.dv_base, VL):
                value = vadd(vload(source, offset), vload(tmp_u_delta, offset), mask=mask)
                vstore(self.tmp_u_fp32, offset, value, mask)
            vmem_bar("vst_vld")
        nz = reinterpret(self.u_nz, layout=make_layout((self.u_row_block, self.dv_base)), data_format="nz",
            physical_layout=make_layout(((self.dv_base + 7) // 8, (self.u_row_block + 15) // 16, 16, 8),
                stride=(((self.u_row_block + 15) // 16) * 128 + 8, 128, 8, 1)))
        nd2nz_tile(nz, self.tmp_u_fp32, 32)
        mem_copy(destination, nz)



    def store_state_to_gm(self, gm_state_rows):
        """末态 ub_state_fp32 → GM（FP32）。累加在 V pipe、写 GM 在 MTE3，跨 pipe，经 RingBuffer 交接。"""
        ub_state = self.ub_state_fp32.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        out_slot = self.state_out.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        mem_copy(out_slot, ub_state)
        out_read = self.state_out.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        mem_copy(gm_state_rows, out_read)

    def _produce_state_l1(self, state_l1, subblock_idx):
        ub_state = self.ub_state_fp32.flatten()[0:self.dv_base * self.half_dk,].reshape((self.dv_base, self.half_dk))
        # This shared slot is repacked at the active DV height. A slice
        # would retain the maximum-height N1 pitch instead.
        nz_slot = reinterpret(self.state_nz, layout=make_layout((self.dv_base, self.half_dk)), data_format="nz", physical_layout=make_layout(((self.half_dk + 15) // 16, (self.dv_base + 15) // 16, 16, 16), stride=(((self.dv_base + 15) // 16) * 256 + (16), 256, 16, 1)))
        cast_fp32_state_to_bf16_nz(nz_slot, ub_state)
        nz_read = reinterpret(self.state_nz, layout=make_layout((self.dv_base, self.half_dk)), data_format="nz", physical_layout=make_layout(((self.half_dk + 15) // 16, (self.dv_base + 15) // 16, 16, 16), stride=(((self.dv_base + 15) // 16) * 256 + (16), 256, 16, 1)))
        slot = reinterpret(state_l1.next_write(), layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz")
        state_l1_rows = tile_slice(slot, (self.dv_base, self.half_dk), (0, subblock_idx))
        mem_copy(state_l1_rows, nz_read)


class _StageTwoResources:
    """One allocation per round, shared by mutually exclusive DV variants."""

    def __init__(self):
        self.q_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.w_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.k_restored_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.float32,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.state_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.u_l1 = RingBuffer(MemLoc.L1, dtypes.float32, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
        self.matmul = StageTwoMatmul(dv_base=SUPPORTED_HEAD_DIM)
        self.gamma_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((D_HALF, 1)), depth=2)
        self.tmp_delta = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, D_HALF)), depth=1).next_write()
        self.tmp_u_delta = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.vector = StageTwoVector(u_row_block=CHUNK_SIZE // 2, dv_base=SUPPORTED_HEAD_DIM)






@jit
def _run_stage2_body(
    gm_k_restored,
    gm_gamma,
    gm_q_decayed,
    gm_w,
    gm_U,
    gm_O,
    gm_state_in,
    gm_state_out,
    gm_Mqk,
    *,
    workspace_task_base: int,
    dv_base: int,
    head_base: int,
    head_count: int,
    chunks_total: int,
    seq_len: int,
    group_start: int,
    group_count: int,
    eff_group: int,
    logical_core_num: int,
    item_start: int,
    item_end: int,
    resources,
    state_batch,
):
    block_idx = get_block_idx()
    subblock_idx = get_subblock_id()
    num_dv_base = SUPPORTED_HEAD_DIM // dv_base
    half_dk = D_HALF
    u_row_block = CHUNK_SIZE // 2
    q_l1 = resources.q_l1
    w_l1 = resources.w_l1
    k_restored_l1 = resources.k_restored_l1
    mqk_l1 = resources.mqk_l1
    state_l1 = resources.state_l1
    u_l1 = resources.u_l1
    s2_matmul = StageTwoMatmul(dv_base=dv_base, shared=resources.matmul)
    gamma_ub = resources.gamma_ub
    tmp_delta = resources.tmp_delta.flatten()[0:dv_base * half_dk,].reshape((dv_base, half_dk))
    tmp_u_delta = resources.tmp_u_delta.flatten()[0:u_row_block * dv_base,].reshape((u_row_block, dv_base))
    s2_vector = StageTwoVector(u_row_block=u_row_block, dv_base=dv_base, shared=resources.vector)
    if block_idx < logical_core_num:
        for item in range(item_start, item_end):
            head_id, dv_idx = idx2crd(item, [head_count, num_dv_base])
            seq_idx = head_base + head_id
            state_head_idx = seq_idx
            actual_state_batch = dtypes.int64(state_batch)
            if state_batch < 0:
                state_heads = gm_state_out.shape[1]
                actual_state_batch = seq_idx // state_heads
                state_head_idx = seq_idx - actual_state_batch * state_heads
            write_state_ref = gm_state_out[actual_state_batch, state_head_idx, None, None]
            first_linear = workspace_task_base + seq_idx * eff_group
            first_w_chunk = tile_slice(gm_w, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_q_chunk = tile_slice(gm_q_decayed, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (first_linear, 0))
            first_gamma_col_full = tile_slice(gm_gamma, (SUPPORTED_HEAD_DIM, 1), (first_linear, 0))
            first_gamma_col = tile_slice(first_gamma_col_full, (half_dk, 1), (subblock_idx, 0))
            first_u_tile_full = tile_slice(gm_U, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (first_linear, 0))
            first_u_tile = tile_slice(first_u_tile_full, (CHUNK_SIZE, dv_base), (0, dv_idx))
            s2_matmul.load_k_cumdecay(w_l1, first_w_chunk)
            s2_matmul.load_q_decayed(q_l1, first_q_chunk)
            s2_matmul.load_k_restored(k_restored_l1, first_k_restored_chunk)
            s2_matmul.load_mqk(mqk_l1, first_mqk_tile)
            if group_start == 0:
                in_state_ref = gm_state_in[actual_state_batch, state_head_idx, None, None]
                first_state_rows = tile_slice(in_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                s2_vector.load_initial_state_and_write_l1(first_state_rows, state_l1, subblock_idx)
            else:
                first_state_rows = tile_slice(write_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                s2_vector.load_initial_state_and_write_l1(first_state_rows, state_l1, subblock_idx)
            s2_vector.load_gamma_col(gamma_ub, first_gamma_col)
            s2_vector.issue_u_rows(first_u_tile, subblock_idx)
            for chunk_id in range(0, group_count):
                k = group_start + chunk_id
                linear = workspace_task_base + seq_idx * eff_group + chunk_id
                valid_rows = CHUNK_SIZE
                if k + 1 == chunks_total:
                    valid_rows = seq_len - k * CHUNK_SIZE
                o_chunk = _o_head_chunk_tile(gm_O, seq_idx, k, dv_base, dv_idx, valid_rows)
                if chunk_id + 1 < group_count:
                    next_linear = linear + 1
                    next_q_chunk = tile_slice(gm_q_decayed, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_w_chunk = tile_slice(gm_w, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_gamma_col_full = tile_slice(gm_gamma, (SUPPORTED_HEAD_DIM, 1), (next_linear, 0))
                    next_gamma_col = tile_slice(next_gamma_col_full, (half_dk, 1), (subblock_idx, 0))
                    s2_matmul.load_q_decayed(q_l1, next_q_chunk)
                    s2_matmul.load_k_cumdecay(w_l1, next_w_chunk)
                    s2_vector.load_gamma_col(gamma_ub, next_gamma_col)
                    next_u_tile_full = tile_slice(gm_U, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_u_tile = tile_slice(next_u_tile_full, (CHUNK_SIZE, dv_base), (0, dv_idx))
                    s2_vector.issue_u_rows(next_u_tile, subblock_idx)
                    next_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (next_linear, 0))
                    s2_matmul.load_k_restored(k_restored_l1, next_k_restored_chunk)
                    s2_matmul.load_mqk(mqk_l1, next_mqk_tile)
                s2_matmul.load_state(state_l1)
                s2_matmul.compute_w_state(w_l1)
                s2_matmul.compute_q_state(q_l1)
                s2_matmul.load_k_restored_operand(k_restored_l1, valid_rows)
                s2_matmul.load_mqk_operand(mqk_l1, valid_rows)
                s2_matmul.store_u_delta(tmp_u_delta)
                s2_vector.finish_u_delta_to_l1(u_l1, tmp_u_delta, subblock_idx)
                u_slot = u_l1.next_read()
                s2_matmul.update_state(u_slot, valid_rows)
                s2_matmul.store_state_delta(tmp_delta)
                s2_matmul.accumulate_mqk_u(u_slot, valid_rows)
                s2_matmul.store_output(o_chunk)
                if chunk_id + 1 < group_count:
                    s2_vector.update_and_publish_state(tmp_delta, gamma_ub, state_l1, subblock_idx)
                else:
                    s2_vector.scale_and_add_delta(tmp_delta, gamma_ub)
                    state_rows = tile_slice(write_state_ref, (dv_base, half_dk), (dv_idx, subblock_idx))
                    s2_vector.store_state_to_gm(state_rows)


STAGE1_BOUNDARY_FLAG_ID = 0


STAGE2_BOUNDARY_FLAG_ID = 1


_STAGE_BOUNDARY_AIC_FLAG_OFFSET = 4


_STAGE_BOUNDARY_AIC_AIV_FLAG_OFFSET = 8


MTE2_TO_V_EVENT_ID = 0


MTE2_TO_V_V_STAGING_EVENT_ID = 1


MTE2_TO_V_SUBBLOCK1_EVENT_ID = 4


QK_V_TO_MTE3_EVENT_ID = 2


QK_MTE2_TO_V_EVENT_ID = 3


GATE_MTE2_TO_V_EVENT_ID = 5


def _rewind_buffers():
    onchip_rewind(reset_sync_id=False)


def _stage_boundary_reset(flag_id: int):
    cube_sync_all()
    vec_sync_all()
    aiv_ready_flag_id = flag_id
    aic_ready_flag_id = flag_id + _STAGE_BOUNDARY_AIC_FLAG_OFFSET
    aic_aiv_ready_flag_id = flag_id + _STAGE_BOUNDARY_AIC_AIV_FLAG_OFFSET
    vec_sync_block_arrive(PIPE.MTE3, aiv_ready_flag_id, mode=2)
    cube_sync_block_wait(PIPE.S, aiv_ready_flag_id, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, aic_ready_flag_id, mode=0)
    cube_sync_block_wait(PIPE.S, aic_ready_flag_id, mode=0)
    cube_sync_block_arrive(PIPE.MTE3, aic_aiv_ready_flag_id, mode=2)
    vec_sync_block_wait(PIPE.S, aic_aiv_ready_flag_id, mode=2)
    _rewind_buffers()


@jit
def _run_stage2_round(
    gm_k_restored,
    gm_gamma,
    gm_q_decayed,
    gm_w,
    gm_u,
    gm_o,
    gm_state_in,
    gm_state_out,
    gm_mqk,
    gm_metadata,
    *,
    dv_base: int,
    value_heads,
    active_batch_num,
    batch_idx_base,
    storage_batch_idx_base,
    token_start_base,
    valid_seq_len_base,
    chunk_start_base,
    chunk_num_base,
    stage1_task_prefix_base,
    stage2_task_prefix_base,
    stage2_core_start,
    stage2_core_end,
    logical_core_num,
    resources,
):
    for active_batch_idx in range(0, active_batch_num):
        prefix_start = gm_metadata[stage2_task_prefix_base + active_batch_idx]
        prefix_end = gm_metadata[stage2_task_prefix_base + active_batch_idx + 1]
        intersection_start = stage2_core_start
        if intersection_start < prefix_start:
            intersection_start = prefix_start
        intersection_end = stage2_core_end
        if intersection_end > prefix_end:
            intersection_end = prefix_end
        item_start = 0
        item_end = 0
        if intersection_start < intersection_end:
            item_start = intersection_start - prefix_start
            item_end = intersection_end - prefix_start
        logical_batch = gm_metadata[batch_idx_base + active_batch_idx]
        storage_batch = gm_metadata[storage_batch_idx_base + active_batch_idx]
        token_start = gm_metadata[token_start_base + active_batch_idx]
        seq_len = dtypes.int64(gm_metadata[valid_seq_len_base + active_batch_idx])
        group_start = gm_metadata[chunk_start_base + active_batch_idx]
        chunk_num_per_group = gm_metadata[chunk_num_base + active_batch_idx]
        chunks_total = (seq_len + (CHUNK_SIZE - 1)) // CHUNK_SIZE
        token_stop = token_start + seq_len
        o = gm_o[storage_batch, None, token_start:token_stop, None]
        workspace_slot_start = gm_metadata[stage1_task_prefix_base + active_batch_idx]
        _run_stage2_body(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk,
            workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads,
            chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group,
            eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end,
            resources=resources, state_batch=logical_batch,
        )


@jit
def _run_stage2_dynamic(
    gm_k_restored,
    gm_gamma,
    gm_q_decayed,
    gm_w,
    gm_u,
    gm_o,
    gm_state_in,
    gm_state_out,
    gm_mqk,
    gm_metadata,
    *,
    dv_splits_num,
    value_heads,
    active_batch_num,
    batch_idx_base,
    storage_batch_idx_base,
    token_start_base,
    valid_seq_len_base,
    chunk_start_base,
    chunk_num_base,
    stage1_task_prefix_base,
    stage2_task_prefix_base,
    stage2_core_start,
    stage2_core_end,
    logical_core_num,
):
    resources = _StageTwoResources()
    if dv_splits_num == 1:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=128, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 2:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=64, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 4:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=32, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    else:
        _run_stage2_round(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=16, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )


@jit
def _run_stage1_body_pipeline1_fast(tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta_brc, gm_g, gm_gate_exchange, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U_pre, gm_w, gm_identity16, workspace_task_base: int, batch: int, head_count: int, chunks_total: int, seq_len: int, head_base: int, group_start: int, group_count: int, eff_group: int, active_core_num: int, task_start: int, task_end: int, gate_chunk_size: int):
    """Chunk Kimi Delta Attention Stage1。

    Stage1 对每个 chunk 计算 K_inv、K_decayed、Q_decayed 和 beta 加权的 KKT 下三角矩阵，
    使用 Neumann 展开求解块内三角系统，生成 Mqk、U_pre、W、K_restored 和 gamma_C。

    计算 [head_base, head_base+head_count) 这些(平铺后)head 一组 chunk 的 StageOne workspace。
    输入保持原始 (B, N, S, D)；用 idx2crd 把平铺 head 反解回 (batch, head) 再 2D 索引（免 reshape）。"""
    subblock_idx = get_subblock_id()
    block_idx = get_block_idx()
    batch_count = gm_K.shape[0]
    value_head_count = gm_V.shape[1]
    key_head_count = gm_K.shape[1]
    heads_per_key_head = value_head_count // key_head_count
    if block_idx < active_core_num:
        stage1_matmul = ChunkMatmul()
        vector = ChunkVector(gate_chunk_size=gate_chunk_size, subblock_idx=subblock_idx)
        task_indices = Array(dtypes.int64, 2)
        task_valid_row_counts = Array(dtypes.int64, 2)
        identity = stage1_matmul.prepare_packed64_identity_l1(gm_identity16)
        stage1_matmul.zero_half_l1(stage1_matmul.zero_l1)
        pipeline_tick = 0
        issued_task_count = 0
        qk_halves_prefetched = False
        for local_task_index in range(task_start, task_end):
            current_local_head_index = local_task_index // group_count
            current_group_chunk_index = local_task_index - current_local_head_index * group_count
            current_chunk_index = group_start + current_group_chunk_index
            current_global_head_index = head_base + current_local_head_index
            current_batch_index, current_value_head_index = idx2crd(current_global_head_index, [batch_count, value_head_count])
            current_query_key_head_index = current_value_head_index // heads_per_key_head
            current_valid_rows = CHUNK_SIZE
            if tail_group:
                if current_group_chunk_index + 1 == group_count:
                    current_valid_rows = tail_rows
            buffer_parity = local_task_index % 2
            vector.issue_gate_prefix(gm_g, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows, buffer_parity)
            vector.bind_gate_exchange(gm_gate_exchange, block_idx)
            if not qk_halves_prefetched:
                vector.issue_qk_local_halves(gm_Q, gm_K, current_batch_index, current_query_key_head_index, current_chunk_index, current_valid_rows, buffer_parity)
            else:
                vector.notify_qk_local_halves_ready()
            vector.begin_gate_prefix_exchange(current_valid_rows, buffer_parity)
            has_delayed_task = pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count
            delayed_inverse_index = 0
            delayed_workspace_task_index = 0
            delayed_buffer_parity = 0
            if has_delayed_task:
                delayed_task_slot = (pipeline_tick - 1) % 2
                delayed_task_index = task_indices[delayed_task_slot]
                local_head_index = delayed_task_index // group_count
                group_chunk_index = delayed_task_index - local_head_index * group_count
                chunk_index = group_start + group_chunk_index
                global_head_index = head_base + local_head_index
                batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
                buffer_parity = delayed_task_index % 2
                delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
                delayed_inverse_index = delayed_task_index - task_start
                delayed_workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
                delayed_buffer_parity = buffer_parity
                vector.apply_beta_and_finish_t_for_neumann(vector.beta_buffers[buffer_parity], stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
                vector.prepare_beta_weighted_c3_operands(vector.beta_buffers[buffer_parity], buffer_parity, delayed_valid_rows)
            vector.issue_beta_weighted_v(gm_V, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows)
            task_write_slot = pipeline_tick % 2
            task_indices[task_write_slot] = dtypes.int64(local_task_index)
            task_valid_row_counts[task_write_slot] = dtypes.int64(current_valid_rows)
            local_head_index = current_local_head_index
            group_chunk_index = current_group_chunk_index
            chunk_index = current_chunk_index
            global_head_index = current_global_head_index
            batch_index = current_batch_index
            value_head_index = current_value_head_index
            workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
            buffer_parity = local_task_index % 2
            vector.finish_qk_load(current_valid_rows, buffer_parity)
            gate_cumsum_dhalf = vector.finish_gate_prefix_exchange(buffer_parity)
            normalized_k_dhalf, normalized_q_dhalf = vector.qk_inputs(buffer_parity)
            vector.issue_beta(gm_beta_brc, batch_index, value_head_index, chunk_index, current_valid_rows, buffer_parity)
            if local_task_index + 1 < task_end:
                next_local_task_index = local_task_index + 1
                next_local_head_index = next_local_task_index // group_count
                next_group_chunk_index = next_local_task_index - next_local_head_index * group_count
                next_chunk_index = group_start + next_group_chunk_index
                next_global_head_index = head_base + next_local_head_index
                next_batch_index, next_value_head_index = idx2crd(next_global_head_index, [batch_count, value_head_count])
                next_query_key_head_index = next_value_head_index // heads_per_key_head
                next_valid_rows = CHUNK_SIZE
                if tail_group:
                    if next_group_chunk_index + 1 == group_count:
                        next_valid_rows = tail_rows
                next_buffer_parity = next_local_task_index % 2
                vector.prefetch_qk_local_halves(gm_Q, gm_K, next_batch_index, next_query_key_head_index, next_chunk_index, next_valid_rows, next_buffer_parity)
                qk_halves_prefetched = True
            else:
                qk_halves_prefetched = False
            score_inputs = stage1_matmul.prepare_fast_score_inputs(vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf)
            stage1_matmul.issue_kkt_complete32_scores(vector, score_inputs)
            if has_delayed_task:
                log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, delayed_workspace_task_index, subblock_idx, delayed_buffer_parity)
                vector.compute_diagonal_inverse16(stage1_matmul, delayed_inverse_index)
                vector.store_restored_state_inputs(gm_k_restored, gm_gamma, delayed_workspace_task_index, log_gamma_c_dhalf, delayed_buffer_parity)
                stage1_matmul.compute_pair_inverse_from_ready(identity)
                stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, delayed_workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)
            stage1_matmul.issue_qkt_complete32_scores(vector, score_inputs)
            chunk_inputs = vector.prepare_chunk_inputs(normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity)
            vector.store_q_decayed_scratch(gm_q_decayed, workspace_task_index, chunk_inputs[0])
            vector.finish_beta(current_valid_rows, buffer_parity)
            issued_task_count = issued_task_count + 1
            pipeline_tick = pipeline_tick + 1
        if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
            delayed_task_slot = (pipeline_tick - 1) % 2
            delayed_task_index = task_indices[delayed_task_slot]
            local_head_index = delayed_task_index // group_count
            group_chunk_index = delayed_task_index - local_head_index * group_count
            chunk_index = group_start + group_chunk_index
            global_head_index = head_base + local_head_index
            batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
            workspace_task_index = workspace_task_base + global_head_index * eff_group + group_chunk_index
            buffer_parity = delayed_task_index % 2
            delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
            vector.apply_beta_and_finish_t_for_neumann(vector.beta_buffers[buffer_parity], stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
            vector.prepare_beta_weighted_c3_operands(vector.beta_buffers[buffer_parity], buffer_parity, delayed_valid_rows)
            stage1_matmul.compute_pair_inverse(vector, identity, delayed_task_index - task_start)
            log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
            vector.store_restored_state_inputs(gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity)
            stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)


@jit
def _run_staged_serial_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_gate_exchange: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, gate_chunk_size: int):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (metadata_status == STATUS_OK) and (metadata_core_num == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED):
        stage12_round_num = gm_metadata[HEADER_STAGE12_ROUND_NUM]
        for global_round_idx in range(0, stage12_round_num):
            record = gm_metadata[HEADER_WORDS + global_round_idx]
            active_batch_num = gm_metadata[record + 1]
            batch_idx_base = record + 2
            storage_batch_idx_base = batch_idx_base + active_batch_num
            token_start_base = storage_batch_idx_base + active_batch_num
            valid_seq_len_base = token_start_base + active_batch_num
            group_num_index = valid_seq_len_base + active_batch_num
            chunk_start_base = group_num_index + 1
            chunk_num_base = chunk_start_base + active_batch_num
            stage1_task_prefix_base = chunk_num_base + active_batch_num
            stage1_core_ranges_base = stage1_task_prefix_base + active_batch_num + 1
            dv_splits_num_base = stage1_core_ranges_base + MAX_AIC_CORES * 2
            stage2_task_prefix_base = dv_splits_num_base + active_batch_num
            stage2_core_ranges_base = stage2_task_prefix_base + active_batch_num + 1
            stage1_core_range_word = stage1_core_ranges_base + block_idx * 2
            stage1_core_start = gm_metadata[stage1_core_range_word]
            stage1_core_end = gm_metadata[stage1_core_range_word + 1]
            for active_batch_idx in range(0, active_batch_num):
                prefix_start = gm_metadata[stage1_task_prefix_base + active_batch_idx]
                prefix_end = gm_metadata[stage1_task_prefix_base + active_batch_idx + 1]
                intersection_start = stage1_core_start
                if intersection_start < prefix_start:
                    intersection_start = prefix_start
                intersection_end = stage1_core_end
                if intersection_end > prefix_end:
                    intersection_end = prefix_end
                task_start = 0
                task_end = 0
                if intersection_start < intersection_end:
                    task_start = intersection_start - prefix_start
                    task_end = intersection_end - prefix_start
                storage_batch = gm_metadata[storage_batch_idx_base + active_batch_idx]
                token_start = gm_metadata[token_start_base + active_batch_idx]
                seq_len = dtypes.int64(gm_metadata[valid_seq_len_base + active_batch_idx])
                group_start = gm_metadata[chunk_start_base + active_batch_idx]
                chunk_num_per_group = gm_metadata[chunk_num_base + active_batch_idx]
                chunks_total = (seq_len + (CHUNK_SIZE - 1)) // CHUNK_SIZE
                tail_rows = seq_len - (chunks_total - 1) * CHUNK_SIZE
                tail_group = group_start + chunk_num_per_group == chunks_total
                token_stop = token_start + seq_len
                k = gm_K[storage_batch, None, token_start:token_stop, None]
                v = gm_V[storage_batch, None, token_start:token_stop, None]
                q = gm_Q[storage_batch, None, token_start:token_stop, None]
                beta = gm_beta[storage_batch, None, token_start:token_stop, None]
                gate = gm_g[storage_batch, None, token_start:token_stop, None]
                value_heads = v.shape[1]
                _run_stage1_body_pipeline1_fast(tail_group, tail_rows, k, v, q, beta, gate, gm_gate_exchange, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads, chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num, task_start, task_end, gate_chunk_size)
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num, batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base, stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base, stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num)
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()


@jit
def run_staged_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_gate_exchange: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, gate_chunk_size: int):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_pipeline1(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_gate_exchange, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, gate_chunk_size)


def cast_and_pack_bf16(value, lane_mask):
    value_bf16 = vcast(value, dtypes.bfloat16, mask=lane_mask)
    packed_value = vpack(vreinterpret_lanes(value_bf16, dtypes.uint32), dtypes.uint16)
    return vreinterpret(packed_value, dtypes.bfloat16)


class ChunkMatmul:

    def __init__(self):
        self.tile_power_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.packed_inv64_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.neumann_power_handoff_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((64, 64)), depth=1).next_write()
        self.tile_inv_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((64, 64)), depth=1).next_write()
        self.scratch_l1 = RingBuffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.packed_identity_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.zero_l1 = Buffer(MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)))
        self.resident_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.l0a_db = RingBuffer(MemLoc.L0A, dtypes.float32, make_layout((32, 16)), depth=2)
        self.beta_l0b = RingBuffer(
            MemLoc.L0B, dtypes.float32, make_layout((256, 16)), depth=1
        ).next_write()
        self.l0c_db = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((32, 256)), depth=2)
        # Two complete32x128 left operands; no16-row score matrices.
        self.score_left_ring = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((32, 128)), depth=2)
        self.score_left = (self.score_left_ring.next_write(), self.score_left_ring.next_write())
        self.raw_l0a_db = RingBuffer(MemLoc.L0A, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.raw_l0b_db = RingBuffer(MemLoc.L0B, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.raw_l0c_main = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.raw_l0c_aux = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        # Three complete RHS panels: front/front, back/back, front/back.
        self.score_rhs = [Buffer(MemLoc.L0B, dtypes.bfloat16, make_layout((32, 128))) for _ in range(3)]
        self.shared_rhs_cache = tuple(
            reinterpret(slot, layout=make_layout((16, 128)), offset=half * 4096, data_format="nz", physical_layout=make_layout((8, 1, 16, 16)))
            for slot in self.score_rhs for half in range(2)
        )
        # The extra8KB in each slot accommodates the bounded per16 API fallback.
        self.l1_score_ring = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((288, 128)), depth=2)
        self.score_c = (
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((32, 32))),
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((32, 64))),
        )

        self.pair_cross_left = Buffer(MemLoc.L0A, dtypes.float16, make_layout((32, 32)))
        self.pair_cross_right = Buffer(MemLoc.L0B, dtypes.float16, make_layout((32, 32)))
        self.pair_cross_fp32_left = Buffer(MemLoc.L0A, dtypes.float32, make_layout((32, 16)))
        self.pair_cross_l1 = Buffer(MemLoc.L1, dtypes.float32, make_layout((32, 32)))
        self.pair_first_l1 = Buffer(MemLoc.L1, dtypes.float32, make_layout((32, 256)))

    @staticmethod
    def packed64_block(l1_matrix, row_block: int, col_block: int):
        return (None, l1_matrix, row_block, col_block)

    @staticmethod
    def l0_matrix_block_offset_elems(row_block: int, col_block: int):
        return (row_block * NEUMANN_DIAG_BLOCK_NUM + col_block) * NEUMANN_FRACTAL_ELEMS

    @staticmethod
    def c64_diag_nz_offset_elems(diag_block: int):
        return diag_block * (NEUMANN_DIAG_BLOCK_NUM + 1) * NEUMANN_FRACTAL_ELEMS

    @staticmethod
    def zero_half_l1(l1):
        cube_fill_l1_zero(l1, repeat=256, blk_num=1, dst_gap=0)

    @staticmethod
    def fixpipe_packed64_full_to_half_l1(dst_ring_buffer, c_tile):
        mem_copy(dst_ring_buffer, c_tile, options=copy_options(unit_flag=3))

    @staticmethod
    def fixpipe_packed64_full_to_bf16_l1(dst_ring_buffer, c_tile):
        mem_copy(dst_ring_buffer, c_tile, options=copy_options(unit_flag=3))

    def c64_odd_even_pair_dst_gap_fractals(self):
        return self.c64_diag_nz_offset_elems(2) // NEUMANN_FRACTAL_ELEMS - 1

    def zero_packed64_l0_operands(self, l0a_slot, l0b_slot):
        mem_copy(l0a_slot, self.zero_l1)
        mem_copy(l0b_slot, self.zero_l1)

    def begin_mmad_raw_l0ab_db_packed64(self, c_tile, *, init_c: bool, unit_flag: int):
        """发起 full64 raw MMAD，显式指定 init/accumulate。"""
        l0a_read = self.raw_l0a_db.next_read()
        l0b_read = self.raw_l0b_db.next_read()
        matmul(c_tile, l0a_read, l0b_read, init=init_c, unit_flag=unit_flag)

    def prepare_packed64_identity_l1(self, gm_identity16):
        """构造 packed 64x64 identity。"""
        identity_write = self.packed_identity_l1
        self.zero_half_l1(identity_write)
        cube_sync_pipe(PIPE.MTE2)
        for diagonal_tile in range_constexpr(NEUMANN_DIAG_BLOCK_NUM):
            mem_copy(
                tile_slice(identity_write, (16, 16), (diagonal_tile, diagonal_tile)),
                tile_slice(gm_identity16, (16, 16), (0, 0)),
            )
        return self.packed_identity_l1

    def issue_odd_lower_even_inv_full64(self, scratch, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        self._load_packed16_pair_to_full64_l0a_with_gap(
            scratch, l0a_write, src0_row_block=1, src0_col_block=0, src1_row_block=3, src1_col_block=2,
            dst_offset_elems=NEUMANN_DIAG_BLOCK_NUM * NEUMANN_FRACTAL_ELEMS,
            dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals(),
        )
        self._load_packed16_pair_to_full64_l0b_trans_with_gap(
            packed_inv, l0b_write, src0_row_block=0, src0_col_block=0, src1_row_block=2, src1_col_block=2,
            dst_offset_elems=self.c64_diag_nz_offset_elems(0),
            dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals(),
        )

    @jit
    def compute_pair_inverse(self, vector, identity, inverse_index):
        vector.compute_diagonal_inverse16(self, inverse_index)
        self.compute_pair_inverse_from_ready(identity)

    def compose_odd_even_lower32_to64_accum_full64(self, scratch, packed_inv):
        """Retain independent32 inverses and form C=J1*T10; never form J1*T10*J0."""
        mem_copy(self.resident_inv_l1, self.raw_l0c_main, options=copy_options(unit_flag=3))
        mem_copy(self.pair_cross_left, packed_inv[32:64, 32:64])
        mem_copy(self.pair_cross_right, scratch[32:64, 0:32].permute(1, 0))
        cross_c = reinterpret(self.raw_l0c_aux, layout=make_layout((32, 32)), data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        matmul(cross_c, self.pair_cross_left, self.pair_cross_right, init=True)
        mem_copy(self.pair_cross_l1, cross_c)

    @jit
    def compute_u_pre_and_w_from_resident_inv_beta(self, gm_U_pre_scratch, gm_W_scratch, linear_idx, v_beta_l1, k_decayed_beta_l1):
        # Keep inverse and beta-weighted operands FP32 until the existing W/U handoff.
        for half in range_constexpr(2):
            result = self.l0c_db.next_write()
            for part in range_constexpr(2):
                inverse = self.l0a_db.next_write()
                mem_copy(inverse, self.resident_inv_l1[half * 32:half * 32 + 32, half * 32 + part * 16:half * 32 + (part + 1) * 16])
                begin = half * 32 + part * 16
                mem_copy(self.beta_l0b[0:128, 0:16], k_decayed_beta_l1[begin:begin + 16, 0:128].permute(1, 0))
                mem_copy(self.beta_l0b[128:256, 0:16], v_beta_l1[begin:begin + 16, 0:128].permute(1, 0))
                matmul(result, inverse, self.beta_l0b, init=part == 0)
            if const_expr(half == 0):
                mem_copy(self.pair_first_l1, result)
            else:
                for part in range_constexpr(2):
                    mem_copy(self.pair_cross_fp32_left, self.pair_cross_l1[0:32, part * 16:(part + 1) * 16])
                    mem_copy(self.beta_l0b, self.pair_first_l1[part * 16:(part + 1) * 16, 0:256].permute(1, 0))
                    matmul(result, self.pair_cross_fp32_left, self.beta_l0b, init=False)
            w = tile_slice(gm_W_scratch, (32, 128), (linear_idx * 2 + half, 0))
            u = tile_slice(gm_U_pre_scratch, (32, 128), (linear_idx * 2 + half, 0))
            mem_copy(w, result[0:32, 0:128])
            mem_copy(u, result[0:32, 128:256])


    def _raw_l0b_block(self, l0b_slot, row_block: int, col_block: int):
        return reinterpret(l0b_slot, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(row_block, col_block) * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0b_slot.physical_layout.stride))


    def _load_l1_block_to_l0b_block(
        self, l1_block, l0b_slot, row_block: int, col_block: int,
    ):
        """把一个 packed L1 16x16 fractal 转置装入 full64 L0B 的指定块位置。"""
        _, l1_parent, _, _ = l1_block
        l0_tile = self._raw_l0b_block(l0b_slot, row_block, col_block)
        l1_tile = tile_slice(l1_parent, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (row_block, col_block))
        mem_copy(l0_tile, (l1_tile).permute(1, 0))


    def _load_packed16_pair_to_full64_l0a_with_gap(
        self,
        l1_matrix,
        l0a_slot,
        *,
        src0_row_block: int,
        src0_col_block: int,
        src1_row_block: int,
        src1_col_block: int,
        dst_offset_elems: int,
        dst_gap_fractals: int,
    ):
        """把一对 packed16 L1 block 装入 full64 L0A，目标块之间保留 gap。"""
        dst0_block = dst_offset_elems // NEUMANN_FRACTAL_ELEMS
        dst1_block = dst0_block + dst_gap_fractals + 1
        for src_row_block, src_col_block, dst_block in (
            (src0_row_block, src0_col_block, dst0_block),
            (src1_row_block, src1_col_block, dst1_block),
        ):
            # 3510 L0A 的 16x16 单块地址仍需补偿一个 full64 M span。
            dst_offset = (dst_block - (NEUMANN_DIAG_BLOCK_NUM - 1)) * NEUMANN_FRACTAL_ELEMS
            l0_tile = reinterpret(l0a_slot, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=dst_offset * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0a_slot.physical_layout.stride))
            l1_tile = tile_slice(l1_matrix, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (src_row_block, src_col_block))
            mem_copy(l0_tile, l1_tile)

    def _load_packed16_pair_to_full64_l0b_trans_with_gap(
        self,
        l1_matrix,
        l0b_slot,
        *,
        src0_row_block: int,
        src0_col_block: int,
        src1_row_block: int,
        src1_col_block: int,
        dst_offset_elems: int,
        dst_gap_fractals: int,
    ):
        """把一对 packed16 L1 block 转置装入 full64 L0B，目标块之间保留 gap。"""
        dst0_block = dst_offset_elems // NEUMANN_FRACTAL_ELEMS
        dst1_block = dst0_block + dst_gap_fractals + 1
        self._load_l1_block_to_l0b_block(
            self.packed64_block(l1_matrix, src0_row_block, src0_col_block), l0b_slot,
            dst0_block // NEUMANN_DIAG_BLOCK_NUM, dst0_block % NEUMANN_DIAG_BLOCK_NUM,
        )
        self._load_l1_block_to_l0b_block(
            self.packed64_block(l1_matrix, src1_row_block, src1_col_block), l0b_slot,
            dst1_block // NEUMANN_DIAG_BLOCK_NUM, dst1_block % NEUMANN_DIAG_BLOCK_NUM,
        )

    @jit
    def issue_kkt_complete32_scores(self, vector, source):
        mem_copy(self.score_rhs[0], source[0:32, 256:384])
        mem_copy(self.score_rhs[1], source[32:64, 384:512])
        mem_copy(self.score_rhs[2], source[0:32, 384:512])
        mem_copy(self.score_left[0], source[0:32, 0:128])
        mem_copy(self.score_left[1], source[32:64, 0:128])
        diagonal = vector.ub_kkt
        owner1_diagonal = self.score_c[1][0:32, 32:64]
        owner1_cross = self.score_c[1][0:32, 0:32]
        matmul(self.score_c[0], self.score_left[0], self.score_rhs[0], init=True)
        mem_copy(diagonal[0:32, 0:32], self.score_c[0], options=copy_options(dst_subblock=0))
        # Both complete32 outputs retain M32 pitch inside the C32x64 root.
        matmul(owner1_diagonal, self.score_left[1], self.score_rhs[1], init=True)
        matmul(owner1_cross, self.score_left[1], self.score_rhs[2], init=True)
        mem_copy(diagonal, self.score_c[1], options=copy_options(dst_subblock=1))

    @jit
    def issue_qkt_complete32_scores(self, vector, source):
        owner1_diagonal = self.score_c[1][0:32, 32:64]
        owner1_cross = self.score_c[1][0:32, 0:32]
        # Retain deferred negative publication at the next tick and finaldrain.
        output = vector.ub_mqk.next_write()
        mem_copy(self.score_left[0], source[0:32, 128:256])
        mem_copy(self.score_left[1], source[32:64, 128:256])
        matmul(self.score_c[0], self.score_left[0], self.score_rhs[0], init=True)
        mem_copy(output[0:32, 0:32], self.score_c[0], options=copy_options(dst_subblock=0))
        matmul(owner1_diagonal, self.score_left[1], self.score_rhs[1], init=True)
        matmul(owner1_cross, self.score_left[1], self.score_rhs[2], init=True)
        mem_copy(output, self.score_c[1], options=copy_options(dst_subblock=1))

    @jit
    def compute_pair_inverse_from_ready(self, identity):
        negative = self.neumann_power_handoff_l1
        diagonal = self.tile_inv_l1
        self.issue_odd_lower_even_inv_full64(negative, diagonal)
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_aux, init_c=True, unit_flag=3)
        self.fixpipe_packed64_full_to_half_l1(self.tile_power_l1, self.raw_l0c_aux)
        left = self.raw_l0a_db.next_write()
        right = self.raw_l0b_db.next_write()
        mem_copy(left, self.zero_l1)
        for block in range_constexpr(NEUMANN_DIAG_BLOCK_NUM):
            source = tile_slice(diagonal, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (block, block))
            target = reinterpret(left, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(block, block) * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=left.physical_layout.stride))
            mem_copy(target, source)
        mem_copy(reinterpret(right, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)), data_format='nz'), identity.permute(1, 0))
        self._load_packed16_pair_to_full64_l0b_trans_with_gap(self.tile_power_l1, right, src0_row_block=1, src0_col_block=0, src1_row_block=3, src1_col_block=2, dst_offset_elems=4 * 256, dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals())
        self.begin_mmad_raw_l0ab_db_packed64(self.raw_l0c_main, init_c=True, unit_flag=3)
        mem_copy(self.packed_inv64_l1, self.raw_l0c_main, options=copy_options(unit_flag=2))
        self.compose_odd_even_lower32_to64_accum_full64(negative, self.packed_inv64_l1)

    @jit
    def prepare_fast_score_inputs(self, vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf):
        destination = self.l1_score_ring.next_write()
        fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0)
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1)
        vector.publish_pair_scores(fast_destination)
        source = reinterpret(self.l1_score_ring.next_read(), layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        return source


class ChunkVector:

    def __init__(self, *, gate_chunk_size, subblock_idx):
        self.gate_chunk_size = gate_chunk_size
        self.subblock_idx = subblock_idx
        self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_diag_inv_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout((4, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz').next_write()
        self.ub_inverse_input_full = Buffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)))
        self.ub_inverse_prefix = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 32)))
        self.ub_inverse_indices = reinterpret(self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32)
        self.ub_v_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
        self.ub_gamma_c = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, D_HALF)), depth=1).next_write()
        self.ub_cs_snapshot = [Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_mqk = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)), depth=2)
        self.ub_mqk_fp32 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.ub_raw_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_kkt = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
        self.ub_kkt_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout(((CHUNK_SIZE + 16 - 1) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz').next_write()
        self.beta_packet = RingBuffer(MemLoc.L1, dtypes.float32, make_layout((64, 256)), depth=1).next_write()
        self.l1_K_decayed_beta_for_W = self.beta_packet[0:64, 0:128]
        self.l1_v_beta = self.beta_packet[0:64, 128:256]
        self.ub_pair_score_fast = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 512)), physical_layout=make_layout((32, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz')
        self.c3_nd = reinterpret(self.ub_pair_score_fast, dtype=dtypes.float32, layout=make_layout((32, 128)), data_format="nd", physical_layout=make_layout((32, 128)))
        self.c3_nz = reinterpret(self.ub_pair_score_fast, dtype=dtypes.float32, layout=make_layout((32, 128)), data_format="nz", offset=16384, physical_layout=make_layout((16, 2, 16, 8)))
        self.ub_q = [x.reshape((32, 128)) for x in self.ub_q]
        self.ub_k = [x.reshape((32, 128)) for x in self.ub_k]
        self.ub_v_raw = self.ub_v_raw.reshape((32, 128))
        self.ub_cs_snapshot = [x.reshape((32, 128)) for x in self.ub_cs_snapshot]
        self.ub_raw_k = [x.reshape((32, 128)) for x in self.ub_raw_k]
        self.gate_outgoing = Buffer(MemLoc.UB, dtypes.float32, make_layout((3, 128)))
        self.gate_incoming = Buffer(MemLoc.UB, dtypes.float32, make_layout((3, 128)))
        self.pair_refs = Buffer(MemLoc.UB, dtypes.float32, make_layout((4, 128)))
        self.pair_totals = [Buffer(MemLoc.UB, dtypes.float32, make_layout((128,))) for _ in range(2)]
        self.pair_offsets = [Buffer(MemLoc.UB, dtypes.float32, make_layout((128,))) for _ in range(2)]
        self.beta_buffers = [Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 1))) for _ in range(2)]

    def scratch_half_tile(self, gm_scratch, block_idx, cols: int):
        return tile_slice(gm_scratch, (HALF_CHUNK_SIZE, cols), (block_idx * 2 + self.subblock_idx, 0))

    def scratch_dhalf_tile(self, gm_scratch, block_idx):
        return tile_slice(gm_scratch, (32, 128), (block_idx * 2 + self.subblock_idx, 0))

    @jit
    def prefetch_qk_local_halves(self, gm_Q, gm_K, batch_idx, qk_head_idx, chunk_idx, valid_rows, buffer_parity: int):
        rows = self.local_valid(valid_rows)
        q = tile_slice(gm_Q[batch_idx, qk_head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        k = tile_slice(gm_K[batch_idx, qk_head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        if rows > 0:
            mem_copy(self.ub_q[buffer_parity], _valid_rows_view(q, rows, 128))
            mem_copy(self.ub_k[buffer_parity], _valid_rows_view(k, rows, 128))

    @jit
    def notify_qk_local_halves_ready(self):
        if self.subblock_idx == 0:
            vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        else:
            vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_SUBBLOCK1_EVENT_ID)

    @jit
    def issue_qk_local_halves(
        self,
        gm_Q,
        gm_K,
        batch_idx,
        qk_head_idx,
        chunk_idx,
        valid_rows,
        buffer_parity: int,
    ):
        self.prefetch_qk_local_halves(gm_Q, gm_K, batch_idx, qk_head_idx, chunk_idx, valid_rows, buffer_parity)
        self.notify_qk_local_halves_ready()

    @jit
    def apply_beta_and_finish_t_for_neumann(
        self, beta_slot, power_handoff_l1, subblock_base: int, buffer_parity: int
    ):
        row_base = subblock_base * HALF_CHUNK_SIZE
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            zero_reg = vdups(0.0, dtypes.float32, mask=row_mask)
            store_mask, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            nz_stride = self.ub_kkt_nz.physical_layout.stride[0]
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                row_off = row * CHUNK_SIZE
                t_true = vload(self.ub_kkt, row_off)
                beta_brc = vload_broadcast(beta_slot, row_base + row)
                t_beta = vmul(t_true, beta_brc, mask=row_mask)
                tril_mask, _ = update_mask(row_base + row, elem_bits=32)
                t_tril = vselect_raw(t_beta, zero_reg, cond_mask=tril_mask)
                neg_t = vmuls(t_tril, -1.0, mask=row_mask)
                vstore(self.ub_inverse_input_full, row_off, neg_t, row_mask)
                neg_t_fp16 = vcast(neg_t, dtypes.float16, mask=row_mask)
                packed = vpack(vreinterpret_lanes(neg_t_fp16, dtypes.uint32), dtypes.uint16)
                packed_half = vreinterpret(packed, dtypes.float16)
                vstore_strided(self.ub_kkt_nz, row * 16, packed_half, store_mask, block_stride=nz_stride // 16)
        self._store_neumann_tmp_to_handoff_l1(power_handoff_l1, subblock_base)

    @jit
    def issue_beta_weighted_v(self, gm_V, batch_idx, head_idx, chunk_idx, valid_rows):
        rows = self.local_valid(valid_rows)
        tile = tile_slice(gm_V[batch_idx, head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        if rows > 0:
            mem_copy(self.ub_v_raw, _valid_rows_view(tile, rows, 128))
        vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)

    @jit
    def prepare_beta_weighted_c3_operands(self, beta_slot, buffer_parity: int, valid_rows):
        self._finish_beta_weighted_c3_operands(self.ub_v_raw, beta_slot, self.ub_raw_k[buffer_parity], self.ub_cs_snapshot[buffer_parity], valid_rows, self.pair_offsets[buffer_parity])

    @jit
    def finish_mqk(self, gm_Mqk_scratch, block_idx, subblock_base: int, buffer_parity: int):
        tile = self.scratch_half_tile(gm_Mqk_scratch, block_idx, CHUNK_SIZE)
        self._store_masked_mqk_to_gm(tile, buffer_parity)
        return self.pair_totals[buffer_parity]

    def store_q_decayed_scratch(self, gm_Q_decayed_scratch, block_idx, q_decayed_slot):
        Q_decayed_slot_part = self.scratch_dhalf_tile(gm_Q_decayed_scratch, block_idx)
        mem_copy(Q_decayed_slot_part,
                 q_decayed_slot[:Q_decayed_slot_part.shape[0], :Q_decayed_slot_part.shape[1]])

    @jit
    def store_restored_state_inputs(self, gm_K_restored_scratch, gm_gamma_C_scratch, block_idx, gamma_c_slot, buffer_parity: int):
        raw_k = self.ub_raw_k[buffer_parity]
        cumsum = self.ub_cs_snapshot[buffer_parity]
        gate_offset = self.pair_offsets[buffer_parity]
        if self.subblock_idx == 0:
            self._restore_known_owner(raw_k, cumsum, gate_offset, gamma_c_slot, 0)
        else:
            self._restore_known_owner(raw_k, cumsum, gate_offset, gamma_c_slot, 1)
        mem_copy(self.scratch_dhalf_tile(gm_K_restored_scratch, block_idx), self.c3_nd)
        gamma_dst = tile_slice(gm_gamma_C_scratch, (64, 1), (block_idx * 2 + self.subblock_idx, 0))
        mem_copy(gamma_dst.view(1, 64), self.ub_gamma_c)

    @jit
    def _fill_bf16_invalid_rows(self, ub_tile, *, valid_rows, cols: int, value: float):
        with vf(mode="simd"):
            mask, _ = update_mask(cols, elem_bits=16)
            fill = vdups(value, dtypes.bfloat16, mask=mask)
            for row in dsl_range(valid_rows, 32, 1, unroll=2):
                vstore(ub_tile, row * cols, fill, mask)
            vmem_bar("vst_vld")

    @jit
    def _finish_beta_weighted_c3_operands(self, v_slot, beta_slot, raw_k_snapshot, gate_cumsum_snapshot, valid_rows, gate_offset):
        if self.subblock_idx == 0:
            self._k_beta_known_owner(beta_slot, raw_k_snapshot, gate_cumsum_snapshot, gate_offset, 0)
        else:
            self._k_beta_known_owner(beta_slot, raw_k_snapshot, gate_cumsum_snapshot, gate_offset, 1)
        nd2nz_tile(self.c3_nz, self.c3_nd, 32)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_K_decayed_beta_for_W, self.c3_nz)
        vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)
        self._fill_bf16_invalid_rows(v_slot, valid_rows=self.local_valid(valid_rows), cols=128, value=0.0)
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for row in dsl_range(0, 32, 1, unroll=2):
                beta = vload_broadcast(beta_slot, self.subblock_idx * 32 + row)
                for d in range_constexpr(2):
                    off = row * 128 + d * 64
                    value = vcast(vload_unpack(v_slot, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    vstore(self.c3_nd, off, vmul(value, beta, mask=mask), mask)
        nd2nz_tile(self.c3_nz, self.c3_nd, 32)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_v_beta, self.c3_nz)

    @jit
    def _store_masked_mqk_to_gm_rows(self, gm_tile, buffer_parity: int):
        mqk_slot = reinterpret(self.ub_mqk.next_read(), layout=make_layout((32, 64)))
        output = self.ub_mqk_fp32
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            zero_reg = vdups(0.0, dtypes.float32, mask=row_mask)
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                off = row * CHUNK_SIZE
                keep, _ = update_mask(self.subblock_idx * HALF_CHUNK_SIZE + row + 1, elem_bits=32)
                mqk = vload(mqk_slot, off)
                mqk_tril = vselect_raw(mqk, zero_reg, cond_mask=keep)
                vstore(output, off, mqk_tril, row_mask)
        mem_copy(gm_tile, self.ub_mqk_fp32)

    def _store_dhalf_nz_ub_to_full_l1(self, l1_dst, ub_nz_src):
        mem_copy(l1_dst.partition(dim=0, part_id=self.subblock_idx), ub_nz_src)

    def _store_neumann_tmp_to_handoff_l1(self, l1_dst, subblock_base: int):
        copy_destination = l1_dst.partition(dim=0, part_id=subblock_base)
        copy_source = self.ub_kkt_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    @jit
    def pack_shared_score_panel(self, normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx):
        if self.subblock_idx == 0:
            self.pack_shared_score_panel_known(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx, 0)
        else:
            self.pack_shared_score_panel_known(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx, 1)

    @jit
    def _store_masked_mqk_to_gm(self, gm_tile, buffer_parity: int):
        self._store_masked_mqk_to_gm_rows(gm_tile, buffer_parity)

    @jit
    def local_valid(self, valid):
        rows = valid - self.subblock_idx * 32
        if rows < 0:
            rows = 0
        if rows > 32:
            rows = 32
        return rows

    @jit
    def pack_shared_score_panel_known(self, normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx, owner):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            for row in dsl_range(0, 16, 1, unroll=2):
                for d in range_constexpr(2):
                    off = (panel_idx * 16 + row) * 128 + d * 64
                    q = vcast(vload_unpack(normalized_q_dhalf, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    k = vcast(vload_unpack(normalized_k_dhalf, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(gate_cumsum_dhalf, off)
                    if const_expr(owner == 1):
                        if self.gate_chunk_size == 32:
                            gate = vadd(vload(self.gate_incoming, d * 64), gate, mask=mask)
                    ref = vload(self.pair_refs, owner * 256 + 128 + d * 64)
                    decay = vexp_sub(gate, ref, mask=mask)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, panel_idx, row, d, low)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(q, decay, mask=mask), mask), 1, panel_idx, row, d, low)
                    if const_expr(owner == 0):
                        front_decay = vexp_sub(vload(self.pair_refs, 128 + d * 64), gate, mask=mask)
                        self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, front_decay, mask=mask), mask), 2, panel_idx, row, d, low)
                    back_decay = vexp_sub(vload(self.pair_refs, 384 + d * 64), gate, mask=mask)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, back_decay, mask=mask), mask), 3, panel_idx, row, d, low)

    def store_pair_score_fast(self, value, operand, panel, row, d, mask):
        stride = self.ub_pair_score_fast.physical_layout.stride[0]
        vstore_strided(self.ub_pair_score_fast, (operand * 8 + d * 4) * stride + panel * 256 + row * 16, value, mask, block_stride=stride // 16)

    @jit
    def publish_pair_scores(self, destination):
        # Every published row belongs to this AIV; the peer's rows stay untouched.
        mem_copy(destination.partition(dim=0, part_id=self.subblock_idx), self.ub_pair_score_fast)

    @jit
    def _q_decay_known_owner_to(self, normalized_q_dhalf, gate_cumsum_dhalf, owner, destination):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for row in dsl_range(0, 32, 1, unroll=2):
                for d in range_constexpr(2):
                    off = row * 128 + d * 64
                    q = vcast(vload_unpack(normalized_q_dhalf, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(gate_cumsum_dhalf, off)
                    if const_expr(owner == 1):
                        if self.gate_chunk_size == 32:
                            gate = vadd(vload(self.gate_incoming, d * 64), gate, mask=mask)
                    decay = vexp(gate, mask=mask)
                    value = vmul(q, decay, mask=mask)
                    vstore_pack(destination, off, vcast(value, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)

    @jit
    def _restore_known_owner(self, raw_k, cumsum, gate_offset, gamma_c_slot, owner):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for row in dsl_range(0, 32, 1, unroll=2):
                for d in range_constexpr(2):
                    off = row * 128 + d * 64
                    k = vcast(vload_unpack(raw_k, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(cumsum, off)
                    if const_expr(owner == 1):
                        gate = vadd(vload(gate_offset, d * 64), gate, mask=mask)
                    decay = vexp_sub(vload(gamma_c_slot, d * 64), gate, mask=mask)
                    vstore(self.c3_nd, off, vmul(k, decay, mask=mask), mask)
            gamma = vexp(vload(gamma_c_slot, owner * 64), mask=mask)
            vstore(self.ub_gamma_c, 0, gamma, mask)

    @jit
    def _k_beta_known_owner(self, beta_slot, raw_k_snapshot, gate_cumsum_snapshot, gate_offset, owner):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for row in dsl_range(0, 32, 1, unroll=2):
                beta = vload_broadcast(beta_slot, owner * 32 + row)
                for d in range_constexpr(2):
                    off = row * 128 + d * 64
                    k = vcast(vload_unpack(raw_k_snapshot, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(gate_cumsum_snapshot, off)
                    if const_expr(owner == 1):
                        gate = vadd(vload(gate_offset, d * 64), gate, mask=mask)
                    decay = vexp(gate, mask=mask)
                    value = vmul(vmul(k, decay, mask=mask), vmuls(beta, -1.0, mask=mask), mask=mask)
                    vstore(self.c3_nd, off, value, mask)

    @jit
    def compute_diagonal_inverse16(self, matmul_stage, chunk_idx):
        if chunk_idx == 0:
            with vf(mode="simd"):
                inverse_fp32, _ = update_mask(CHUNK_SIZE, elem_bits=32)
                low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
                zero = vdups(0.0, dtypes.float32, mask=inverse_fp32)
                inverse_fp16 = vcast(zero, dtypes.float16, mask=inverse_fp32)
                packed_inverse = vreinterpret(
                    vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
                )
                for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                    vstore_strided(
                        self.ub_diag_inv_nz, row * 16, packed_inverse, low,
                        block_stride=self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
                    )
                vmem_bar("vst_vld")
        for start, count in ((0, 11), (11, 5)):
            with vf(mode="simd"):
                self.solve_diagonal_inverse_rows(start, count)
                vmem_bar("vst_vld")
        copy_destination = matmul_stage.tile_inv_l1.partition(dim=0, part_id=self.subblock_idx)
        copy_source = self.ub_diag_inv_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    @jit
    def solve_diagonal_inverse_rows(self, start, count):
        """Solve consecutive rows of each 16x16 diagonal inverse with ascending FP32 FMA."""
        lane_mask, _ = update_mask(32, elem_bits=32)
        mask_b16, _ = update_mask(32, elem_bits=16)
        zero = vdups(0.0, dtypes.float32, mask=lane_mask)
        one = vdups(1.0, dtypes.float32, mask=lane_mask)
        if const_expr(start == 0):
            lane_idx = varange(0, dtypes.uint32)
            block_idx = vbitwise_and(lane_idx, vdups(16, dtypes.uint32), mask=lane_mask)
            lane_in_block = vbitwise_and(lane_idx, vdups(15, dtypes.uint32), mask=lane_mask)
            block_base = vadd(vshl(block_idx, 6, mask=lane_mask), block_idx, mask=lane_mask)
            block_base = vadds(block_base, self.subblock_idx * 32, mask=lane_mask)
            vstore(self.ub_inverse_indices, 0, lane_in_block, lane_mask)
            vstore(self.ub_inverse_indices, 32, block_base, lane_mask)
        else:
            lane_in_block = vload(self.ub_inverse_indices, 0)
            block_base = vload(self.ub_inverse_indices, 32)
        inverse_rows = []
        for row in range_constexpr(start, start + count):
            diagonal = veq(lane_in_block, vdups(row, dtypes.uint32), mask=lane_mask)
            inverse_rows.append(vselect_raw(one, zero, cond_mask=diagonal))
        if const_expr(start > 0):
            row_acc0 = inverse_rows[0]
            row_acc1 = inverse_rows[1]
            row_acc2 = inverse_rows[2]
            row_acc3 = inverse_rows[3]
            row_acc4 = inverse_rows[4]
            for col in dsl_range(0, start, 1, unroll=1):
                prefix_inverse = vload(self.ub_inverse_prefix, col * 32)
                indices = vadds(block_base, (start + 0) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc0 = vmadd(value, prefix_inverse, row_acc0, mask=lane_mask)
                indices = vadds(block_base, (start + 1) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc1 = vmadd(value, prefix_inverse, row_acc1, mask=lane_mask)
                indices = vadds(block_base, (start + 2) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc2 = vmadd(value, prefix_inverse, row_acc2, mask=lane_mask)
                indices = vadds(block_base, (start + 3) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc3 = vmadd(value, prefix_inverse, row_acc3, mask=lane_mask)
                indices = vadds(block_base, (start + 4) * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                row_acc4 = vmadd(value, prefix_inverse, row_acc4, mask=lane_mask)
            inverse_rows = [row_acc0, row_acc1, row_acc2, row_acc3, row_acc4]
        for row in range_constexpr(start, start + count):
            acc = inverse_rows[row - start]
            for col in range_constexpr(start, row):
                indices = vadds(block_base, row * 64 + col, mask=lane_mask)
                value = vgather(self.ub_inverse_input_full, indices, mask=lane_mask)
                acc = vmadd(value, inverse_rows[col - start], acc, mask=lane_mask)
            inverse_rows[row - start] = acc
            if const_expr(start == 0):
                vstore(self.ub_inverse_prefix, row * 32, acc, lane_mask)
            inverse_fp16 = vcast(acc, dtypes.float16, mask=lane_mask)
            packed_inverse = vreinterpret(
                vpack(vreinterpret_lanes(inverse_fp16, dtypes.uint32), dtypes.uint16), dtypes.float16,
            )
            vstore_strided(
                self.ub_diag_inv_nz, self.subblock_idx * 2 * self.ub_diag_inv_nz.physical_layout.stride[0] + row * 16,
                packed_inverse, mask_b16, block_stride=16 + self.ub_diag_inv_nz.physical_layout.stride[0] // 16,
            )

    @jit
    def finish_qk_load(self, valid_rows, buffer_parity: int):
        if self.subblock_idx == 0:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        else:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_SUBBLOCK1_EVENT_ID)
        rows = self.local_valid(valid_rows)
        self._fill_bf16_invalid_rows(self.ub_q[buffer_parity], valid_rows=rows, cols=128, value=0.0)
        self._fill_bf16_invalid_rows(self.ub_k[buffer_parity], valid_rows=rows, cols=128, value=0.0)

    def bind_gate_exchange(self, gm_gate_exchange, block_idx):
        self.pair_exchange = gm_gate_exchange
        self.pair_block = block_idx

    @jit
    def qk_inputs(self, buffer_parity: int):
        return (self.ub_k[buffer_parity], self.ub_q[buffer_parity])

    @jit
    def prepare_chunk_inputs(self, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity: int):
        mem_copy(self.ub_raw_k[buffer_parity], normalized_k_dhalf[0:32, 0:128])
        # The previous K snapshot is dead after delayed restore; reuse it for Q decay.
        output = self.ub_raw_k[1 - buffer_parity]
        if self.subblock_idx == 0:
            self._q_decay_known_owner_to(normalized_q_dhalf, gate_cumsum_dhalf, 0, output)
        else:
            self._q_decay_known_owner_to(normalized_q_dhalf, gate_cumsum_dhalf, 1, output)
        return (output, gate_cumsum_dhalf, normalized_k_dhalf, normalized_q_dhalf)

    @jit
    def issue_gate_prefix(self, gm_g, batch_idx, head_idx, chunk_idx, valid_rows, buffer_parity: int):
        rows = self.local_valid(valid_rows)
        source = tile_slice(gm_g[batch_idx, head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        if rows > 0:
            mem_copy(self.ub_cs_snapshot[buffer_parity], _valid_rows_view(source, rows, 128))
        vec_sync_notify(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)

    @jit
    def begin_gate_prefix_exchange(self, valid_rows, buffer_parity: int):
        vec_sync_wait(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)
        self.gate_valid_rows = valid_rows
        rows = self.local_valid(valid_rows)
        cs = self.ub_cs_snapshot[buffer_parity]
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for half in range_constexpr(2):
                last = vdups(0.0, dtypes.float32, mask=mask)
                if rows > 0:
                    last = vload(cs, (rows - 1) * 128 + half * 64)
                for row in dsl_range(rows, 32, 1, unroll=2):
                    vstore(cs, row * 128 + half * 64, last, mask)
                vstore(self.gate_outgoing, half * 64, last, mask)
            vmem_bar("vst_vld")
            for half in range_constexpr(2):
                vstore(self.gate_outgoing, 128 + half * 64, vload(cs, 16 * 128 + half * 64), mask)
                vstore(self.gate_outgoing, 256 + half * 64, vload(cs, half * 64), mask)
            vmem_bar("vst_vld")
        begin_exchange_gate(self.pair_exchange, self.pair_block, self.subblock_idx,
            self.gate_outgoing[0:2, 0:128], self.gate_incoming[0:2, 0:128],
            QK_V_TO_MTE3_EVENT_ID, QK_MTE2_TO_V_EVENT_ID)

    @jit
    def fill_empty_gate_half(self, buffer_parity: int):
        """Continue a C64 prefix across an empty second C32 solve block."""
        if self.subblock_idx == 1:
            with vf(mode="simd"):
                mask, _ = update_mask(64, elem_bits=32)
                for half in range_constexpr(2):
                    last = vload(self.gate_incoming, half * 64)
                    for row in dsl_range(0, 32, 1, unroll=2):
                        vstore(self.ub_cs_snapshot[buffer_parity], row * 128 + half * 64, last, mask)
                    vstore(self.gate_outgoing, half * 64, last, mask)
                    vstore(self.gate_outgoing, 128 + half * 64, last, mask)
                vmem_bar("vst_vld")

    @jit
    def finish_gate_prefix_exchange(self, buffer_parity: int):
        finish_exchange_gate(QK_MTE2_TO_V_EVENT_ID)
        if self.gate_chunk_size == 64 and self.gate_valid_rows <= 32:
            self.fill_empty_gate_half(buffer_parity)
        snapshot_gate_boundaries(self.gate_outgoing, self.gate_incoming, self.pair_refs,
            self.pair_totals[buffer_parity], self.pair_offsets[buffer_parity], self.subblock_idx, self.gate_chunk_size, self.gate_valid_rows)
        return self.ub_cs_snapshot[buffer_parity]

    @jit
    def issue_beta(self, gm_beta, batch_idx, head_idx, chunk_idx, valid_rows, buffer_parity: int):
        source = tile_slice(gm_beta[batch_idx, head_idx, None, None], (CHUNK_SIZE, 1), (chunk_idx, 0))
        mem_copy(self.beta_buffers[buffer_parity], _valid_rows_view(source, valid_rows, 1))
        vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)

    @jit
    def finish_beta(self, valid_rows, buffer_parity: int):
        vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        if valid_rows < CHUNK_SIZE:
            with vf(mode="simd"):
                full, _ = update_mask(CHUNK_SIZE, elem_bits=32)
                valid, _ = update_mask(valid_rows, elem_bits=32)
                invalid = mask_xor(full, valid, exec_mask=full)
                vstore(self.beta_buffers[buffer_parity], 0, vdups(0.0, dtypes.float32, mask=full), invalid)
                vmem_bar("vst_vld")
        return self.beta_buffers[buffer_parity]
