# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
# Keep compact call argument groups consistent with the original FlashKDA samples.


"""Staged chunk-group scheduling, staged matrix/vector resources and sequence views for FlashKDA inference."""

__all__ = ["StagedFlashKDA", "clear_caches", "staged_flash_kda", "staged_flash_kda_kernel"]


import dataclasses
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import cannbotdsl
from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, aot, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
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
    vdiv,
    vdups,
    vexp,
    vexp_sub,
    vload,
    vload_broadcast,
    vload_unpack,
    vmem_bar,
    vmul,
    vmuls,
    vreduce_sum,
    vsqrt,
    vstore,
    vstore_first,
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
import torch


from .flash_kda_metadata_dev import (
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


compile_cache = getattr(aot, "compile_cache", lru_cache(maxsize=1))
CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
HALF_CHUNK_SIZE = CHUNK_SIZE // 2
D_HALF = SUPPORTED_HEAD_DIM // 2
_L2_CACHE_LAST_USE = 1
_L2_CACHE_DISABLE = 4






# Paired-row preprocessing shared by the staged providers.
@jit
def normalize_rows(q, k, scratch, rows: int = 32):
    """Reduce full-D locally, evaluate inverse norms in two vector operations."""
    with vf(mode="simd"):
        m, _ = reg_ops.update_mask(64, elem_bits=32)
        scalar, _ = reg_ops.update_mask(1, elem_bits=32)
        for row in dsl_range(0, rows, 1, unroll=2):
            q0 = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            q1 = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            k0 = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            k1 = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            qs = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(q0, q0, mask=m), mask=m), reg_ops.vreduce_sum(reg_ops.vmul(q1, q1, mask=m), mask=m), mask=scalar)
            ks = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(k0, k0, mask=m), mask=m), reg_ops.vreduce_sum(reg_ops.vmul(k1, k1, mask=m), mask=m), mask=scalar)
            reg_ops.vstore_first(scratch, row, qs)
            reg_ops.vstore_first(scratch, rows + row, ks)
        reg_ops.vmem_bar("vst_vld")
        norm_mask, _ = reg_ops.update_mask(rows, elem_bits=32)
        one = reg_ops.vdups(1.0, dtypes.float32, mask=norm_mask)
        qi = reg_ops.vdiv(one, reg_ops.vsqrt(reg_ops.vadds(reg_ops.vload(scratch, 0), 1e-6, mask=norm_mask), mask=norm_mask), mask=norm_mask)
        ki = reg_ops.vdiv(one, reg_ops.vsqrt(reg_ops.vadds(reg_ops.vload(scratch, rows), 1e-6, mask=norm_mask), mask=norm_mask), mask=norm_mask)
        reg_ops.vstore(scratch, 0, qi, norm_mask)
        reg_ops.vstore(scratch, rows, ki, norm_mask)
        reg_ops.vmem_bar("vst_vld")
        for row in dsl_range(0, rows, 1, unroll=2):
            qi = reg_ops.vload_broadcast(scratch, row)
            ki = reg_ops.vload_broadcast(scratch, rows + row)
            for d in range_constexpr(2):
                off = row * 128 + d * 64
                qv = reg_ops.vcast(reg_ops.vload_unpack(q, off, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
                kv = reg_ops.vcast(reg_ops.vload_unpack(k, off, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
                reg_ops.vstore_pack(q, off, reg_ops.vcast(reg_ops.vmul(qv, qi, mask=m), dtypes.bfloat16, mask=m), m, pack_mode=reg_ops.PackMode.B32_TO_B16)
                reg_ops.vstore_pack(k, off, reg_ops.vcast(reg_ops.vmul(kv, ki, mask=m), dtypes.bfloat16, mask=m), m, pack_mode=reg_ops.PackMode.B32_TO_B16)
        reg_ops.vmem_bar("vst_vld")


@jit
def activate_gate(raw, bias, alpha, bound, valid, cs, outgoing):
    """Two independent64-wide prefix chains advance through only32 rows."""
    with vf(mode="simd"):
        m, _ = reg_ops.update_mask(64, elem_bits=32)
        one = reg_ops.vdups(1.0, dtypes.float32, mask=m)
        b = reg_ops.vdups(bound, dtypes.float32, mask=m)
        neg_a = reg_ops.vmuls(reg_ops.vexp(reg_ops.vload_broadcast(alpha, 0), mask=m), -1.0, mask=m)
        bias0 = reg_ops.vload(bias, 0)
        bias1 = reg_ops.vload(bias, 64)
        prefix0 = reg_ops.vdups(0.0, dtypes.float32, mask=m)
        prefix1 = reg_ops.vdups(0.0, dtypes.float32, mask=m)
        for row in dsl_range(0, valid, 1, unroll=2):
            g0 = reg_ops.vcast(reg_ops.vload_unpack(raw, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            g1 = reg_ops.vcast(reg_ops.vload_unpack(raw, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=m)
            gate0 = reg_ops.vdiv(b, reg_ops.vadd(one, reg_ops.vexp(reg_ops.vmul(neg_a, reg_ops.vadd(g0, bias0, mask=m), mask=m), mask=m), mask=m), mask=m)
            gate1 = reg_ops.vdiv(b, reg_ops.vadd(one, reg_ops.vexp(reg_ops.vmul(neg_a, reg_ops.vadd(g1, bias1, mask=m), mask=m), mask=m), mask=m), mask=m)
            prefix0 = reg_ops.vadd(prefix0, gate0, mask=m)
            prefix1 = reg_ops.vadd(prefix1, gate1, mask=m)
            reg_ops.vstore(cs, row * 128, prefix0, m)
            reg_ops.vstore(cs, row * 128 + 64, prefix1, m)
        for row in dsl_range(valid, 32, 1, unroll=2):
            reg_ops.vstore(cs, row * 128, prefix0, m)
            reg_ops.vstore(cs, row * 128 + 64, prefix1, m)
        reg_ops.vstore(outgoing, 0, prefix0, m)
        reg_ops.vstore(outgoing, 64, prefix1, m)
        reg_ops.vmem_bar("vst_vld")
        reg_ops.vstore(outgoing, 128, reg_ops.vload(cs, 16 * 128), m)
        reg_ops.vstore(outgoing, 192, reg_ops.vload(cs, 16 * 128 + 64), m)
        reg_ops.vstore(outgoing, 256, reg_ops.vload(cs, 0), m)
        reg_ops.vstore(outgoing, 320, reg_ops.vload(cs, 64), m)
        reg_ops.vmem_bar("vst_vld")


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
def exchange_gate(gm, block, subblock, outgoing, incoming, event_out: int, event_in: int):
    begin_exchange_gate(gm, block, subblock, outgoing, incoming, event_out, event_in)
    finish_exchange_gate(event_in)


@jit
def compute_row_norm_scales(q0, q1, k0, k1, norms):
    with vf(mode="simd"):
        mask, _ = reg_ops.update_mask(64, elem_bits=32)
        scalar, _ = reg_ops.update_mask(1, elem_bits=32)
        for panel in range_constexpr(2):
            q = q0 if panel == 0 else q1
            k = k0 if panel == 0 else k1
            for row in dsl_range(0, 16, 1, unroll=2):
                qa = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qb = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                ka = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                kb = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qs = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(qa, qa, mask=mask), mask=mask), reg_ops.vreduce_sum(reg_ops.vmul(qb, qb, mask=mask), mask=mask), mask=scalar)
                ks = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(ka, ka, mask=mask), mask=mask), reg_ops.vreduce_sum(reg_ops.vmul(kb, kb, mask=mask), mask=mask), mask=scalar)
                reg_ops.vstore_first(norms, panel * 16 + row, qs)
                reg_ops.vstore_first(norms, 32 + panel * 16 + row, ks)
        reg_ops.vmem_bar("vst_vld")
        norms_mask, _ = reg_ops.update_mask(32, elem_bits=32)
        one = reg_ops.vdups(1.0, dtypes.float32, mask=norms_mask)
        for kind in range_constexpr(2):
            value = reg_ops.vload(norms, kind * 32)
            inv = reg_ops.vdiv(one, reg_ops.vsqrt(reg_ops.vadds(value, 1e-6, mask=norms_mask), mask=norms_mask), mask=norms_mask)
            reg_ops.vstore(norms, kind * 32, inv, norms_mask)
        reg_ops.vmem_bar("vst_vld")


@jit
def compute_row_norm_scales_cached(q0, q1, k0, k1, norms, qcache, kcache):
    with vf(mode="simd"):
        mask, _ = reg_ops.update_mask(64, elem_bits=32)
        scalar, _ = reg_ops.update_mask(1, elem_bits=32)
        for panel in range_constexpr(2):
            q = q0 if panel == 0 else q1
            k = k0 if panel == 0 else k1
            for row in dsl_range(0, 16, 1, unroll=2):
                qa = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                qb = reg_ops.vcast(reg_ops.vload_unpack(q, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                ka = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                kb = reg_ops.vcast(reg_ops.vload_unpack(k, row * 128 + 64, unpack_mode=reg_ops.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                off = (panel * 16 + row) * 128
                reg_ops.vstore(qcache, off, qa, mask)
                reg_ops.vstore(qcache, off + 64, qb, mask)
                reg_ops.vstore(kcache, off, ka, mask)
                reg_ops.vstore(kcache, off + 64, kb, mask)
                qs = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(qa, qa, mask=mask), mask=mask), reg_ops.vreduce_sum(reg_ops.vmul(qb, qb, mask=mask), mask=mask), mask=scalar)
                ks = reg_ops.vadd(reg_ops.vreduce_sum(reg_ops.vmul(ka, ka, mask=mask), mask=mask), reg_ops.vreduce_sum(reg_ops.vmul(kb, kb, mask=mask), mask=mask), mask=scalar)
                reg_ops.vstore_first(norms, panel * 16 + row, qs)
                reg_ops.vstore_first(norms, 32 + panel * 16 + row, ks)
        reg_ops.vmem_bar("vst_vld")
        norms_mask, _ = reg_ops.update_mask(32, elem_bits=32)
        one = reg_ops.vdups(1.0, dtypes.float32, mask=norms_mask)
        for kind in range_constexpr(2):
            value = reg_ops.vload(norms, kind * 32)
            inv = reg_ops.vdiv(one, reg_ops.vsqrt(reg_ops.vadds(value, 1e-6, mask=norms_mask), mask=norms_mask), mask=norms_mask)
            reg_ops.vstore(norms, kind * 32, inv, norms_mask)
        reg_ops.vmem_bar("vst_vld")


@jit
def compose_gate(cs, outgoing, incoming, refs, total, subblock, per16: bool = False):
    """Convert local prefixes to64-token coordinates and retain exact total."""
    with vf(mode="simd"):
        m, _ = reg_ops.update_mask(64, elem_bits=32)
        for d in range_constexpr(2):
            own_total = reg_ops.vload(outgoing, d * 64)
            peer_total = reg_ops.vload(incoming, d * 64)
            own_center = reg_ops.vload(outgoing, 128 + d * 64)
            peer_center = reg_ops.vload(incoming, 128 + d * 64)
            front = own_center
            back = reg_ops.vadd(own_total, peer_center, mask=m)
            full_total = reg_ops.vadd(own_total, peer_total, mask=m)
            if subblock == 1:
                front = peer_center
                back = reg_ops.vadd(peer_total, own_center, mask=m)
                full_total = reg_ops.vadd(peer_total, own_total, mask=m)
                for row in dsl_range(0, 32, 1, unroll=2):
                    local = reg_ops.vload(cs, row * 128 + d * 64)
                    reg_ops.vstore(cs, row * 128 + d * 64, reg_ops.vadd(peer_total, local, mask=m), m)
            reg_ops.vstore(refs, 128 + d * 64, front, m)
            reg_ops.vstore(refs, 384 + d * 64, back, m)
            if const_expr(per16):
                own_first = reg_ops.vload(outgoing, 256 + d * 64)
                peer_first = reg_ops.vload(incoming, 256 + d * 64)
                front0 = own_first
                back0 = reg_ops.vadd(own_total, peer_first, mask=m)
                if subblock == 1:
                    front0 = peer_first
                    back0 = reg_ops.vadd(peer_total, own_first, mask=m)
                reg_ops.vstore(refs, d * 64, front0, m)
                reg_ops.vstore(refs, 256 + d * 64, back0, m)
            reg_ops.vstore(total, d * 64, full_total, m)
        reg_ops.vmem_bar("vst_vld")


@jit
def snapshot_gate_boundaries(outgoing, incoming, refs, total, offset, subblock, per16: bool = False):
    """Save boundary constants only; leave both local32 prefixes unchanged."""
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
            reg_ops.vstore(refs, 128 + d * 64, front, m)
            reg_ops.vstore(refs, 384 + d * 64, back, m)
            if per16:
                own_first = reg_ops.vload(outgoing, 256 + d * 64)
                peer_first = reg_ops.vload(incoming, 256 + d * 64)
                front0 = own_first
                back0 = reg_ops.vadd(own_total, peer_first, mask=m)
                if subblock == 1:
                    front0 = peer_first
                    back0 = reg_ops.vadd(peer_total, own_first, mask=m)
                reg_ops.vstore(refs, d * 64, front0, m)
                reg_ops.vstore(refs, 256 + d * 64, back0, m)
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


class _Stage1Constants(NamedTuple):
    identity16: torch.Tensor


_STAGE1_CONSTANTS_CACHE: dict[
    tuple[str, int | None, torch.dtype], _Stage1Constants
] = {}


@dataclasses.dataclass
class StageOneWorkspace:
    Q_decayed: torch.Tensor
    Mqk: torch.Tensor
    K_restored: torch.Tensor
    gamma_C: torch.Tensor
    U_pre: torch.Tensor
    W: torch.Tensor
    identity16: torch.Tensor


def _empty_like_device(
    shape: tuple[int, ...], *, ref: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=ref.device)


def allocate_qk_exchange_workspace(
    *, active_block_num: int, ref: torch.Tensor
) -> torch.Tensor:
    """Allocate two Q/K partial sums in each AIV exchange direction."""
    if active_block_num <= 0:
        raise AssertionError("active_block_num must be positive")
    return _empty_like_device((active_block_num, 2, 6, CHUNK_SIZE), ref=ref, dtype=torch.float32)




def _resolved_device_key(ref: torch.Tensor) -> tuple[str, int | None]:
    device = ref.device
    device_type = getattr(device, "type", "cpu")
    device_index = getattr(device, "index", None)
    if device_type in {"npu", "privateuseone"} and device_index is None:
        npu = getattr(torch, "npu", None)
        current_device = (
            getattr(npu, "current_device", None) if npu is not None else None
        )
        if current_device is not None:
            device_index = int(current_device())
    return (device_type, device_index)


def _stage1_constants_for(
    ref: torch.Tensor, *, identity_dtype: torch.dtype = torch.float16
) -> _Stage1Constants:
    device_type, device_index = _resolved_device_key(ref)
    key = (device_type, device_index, identity_dtype)
    cached = _STAGE1_CONSTANTS_CACHE.get(key)
    if cached is not None:
        return cached
    constants = _Stage1Constants(identity16=torch.eye(16, dtype=identity_dtype, device=ref.device).contiguous())
    _STAGE1_CONSTANTS_CACHE[key] = constants
    return constants


def allocate_stage1_workspace(
    batch: int, heads: int, eff_group: int, dim: int, *, ref: torch.Tensor
) -> StageOneWorkspace:
    bn_chunks = batch * heads * eff_group
    constants = _stage1_constants_for(ref)
    return StageOneWorkspace(
        Q_decayed=_empty_like_device((bn_chunks * CHUNK_SIZE, dim), ref=ref, dtype=torch.bfloat16),
        Mqk=_empty_like_device((bn_chunks * CHUNK_SIZE, CHUNK_SIZE), ref=ref, dtype=torch.bfloat16),
        K_restored=_empty_like_device((bn_chunks * CHUNK_SIZE, dim), ref=ref, dtype=torch.bfloat16),
        gamma_C=_empty_like_device((bn_chunks * dim, 1), ref=ref, dtype=torch.float32),
        U_pre=_empty_like_device((bn_chunks * CHUNK_SIZE, dim), ref=ref, dtype=torch.bfloat16),
        W=_empty_like_device((bn_chunks * CHUNK_SIZE, dim), ref=ref, dtype=torch.bfloat16),
        identity16=constants.identity16,
    )


ELEM_BYTES = 4
VL = 64
NEUMANN_BLOCK_SIZE = 16
NEUMANN_DIAG_BLOCK_NUM = 4
NEUMANN_FRACTAL_ELEMS = 256
NEUMANN_DIAG_SRC_STRIDE = NEUMANN_BLOCK_SIZE * CHUNK_SIZE + NEUMANN_BLOCK_SIZE
NEUMANN_DIAG_DST_STRIDE = (NEUMANN_DIAG_BLOCK_NUM + 1) * NEUMANN_FRACTAL_ELEMS


class StageOneMatmul:
    """StageOne Cube 侧矩阵乘计算。"""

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
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.l0a_db = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((32, 32)), depth=2)
        self.beta_l0b = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((256, 32)), depth=1
        ).next_write()
        self.l0c_db = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((32, 256)), depth=2)
        # Two complete32x128 left operands; no16-row score matrices.
        self.score_left_ring = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((32, 128)), depth=2)
        self.score_left = (self.score_left_ring.next_write(), self.score_left_ring.next_write())
        self.per_d_left_k_l0a = reinterpret(self.score_left[0], layout=make_layout((16, 128)), data_format="nz", physical_layout=make_layout((8, 1, 16, 16)))
        self.per_d_left_q_l0a = reinterpret(self.score_left[1], layout=make_layout((16, 128)), data_format="nz", physical_layout=make_layout((8, 1, 16, 16)))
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
        self.pair_cross_bf16_left = Buffer(MemLoc.L0A, dtypes.bfloat16, make_layout((32, 32)))
        self.pair_cross_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 32)))
        self.pair_first_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((32, 256)))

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







    def load_per_d_left_k(self, l1_ring_buffer):
        mem_copy(self.per_d_left_k_l0a, l1_ring_buffer.next_read())

    def load_per_d_left_q(self, l1_ring_buffer):
        mem_copy(self.per_d_left_q_l0a, l1_ring_buffer.next_read())

    def load_per_d_right_k(self, l1_ring_buffer):
        destination = self.per_d_l0b_db.next_write()
        destination_source = l1_ring_buffer.next_read()
        destination = destination[tuple(map(slice, destination_source.shape))]
        mem_copy(destination, destination_source)
        return destination

    def mm_per_d_kkt(self, row_block: int, col_block: int, right):
        kkt_tile = tile_slice(self.raw_l0c_main, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (row_block, col_block))
        matmul(kkt_tile.reinterpret(layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), data_format="nz"), self.per_d_left_k_l0a, right, init=True)

    def mm_per_d_mqk(self, row_block: int, col_block: int, right):
        mqk_tile = tile_slice(self.raw_l0c_aux, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (row_block, col_block))
        matmul(mqk_tile.reinterpret(layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), data_format="nz"), self.per_d_left_q_l0a, right, init=True)

    @jit
    def finish_per_d_kkt(self, ub_kkt):
        if self.score_scale < -0.125 or self.score_scale > 0.125:
            mem_copy(ub_kkt, self.raw_l0c_main.partition(dim=0))

    @jit
    def finish_per_d_mqk(self, ub_mqk):
        if self.score_scale < -0.125 or self.score_scale > 0.125:
            destination = reinterpret(ub_mqk.next_write(), layout=make_layout((32, 64)))
            mem_copy(destination, self.raw_l0c_aux.partition(dim=0))

    def store_l0c_to_gm(self, gm_tile):
        value = self.l0c_db.next_read()[0:CHUNK_SIZE, 0:gm_tile.shape[1]]
        mem_copy(gm_tile, value[:gm_tile.shape[0], :gm_tile.shape[1]])

    def c64_odd_even_pair_dst_gap_fractals(self):
        return self.c64_diag_nz_offset_elems(2) // NEUMANN_FRACTAL_ELEMS - 1

    def zero_packed64_l0_operands(self, l0a_slot, l0b_slot):
        mem_copy(l0a_slot, self.zero_l1)
        mem_copy(l0b_slot, self.zero_l1)

    def load_packed64_diag_only_operands_to_l0(
        self, left_l1, right_l1, l0a_slot, l0b_slot, *, clear_l0: bool = True
    ):
        if clear_l0:
            self.zero_packed64_l0_operands(l0a_slot, l0b_slot)
        for diagonal_tile in range_constexpr(NEUMANN_DIAG_BLOCK_NUM):
            mem_copy(
                tile_slice(l0a_slot, (16, 16), (diagonal_tile, diagonal_tile)),
                tile_slice(left_l1, (16, 16), (diagonal_tile, diagonal_tile)),
            )
        for diagonal_tile in range_constexpr(NEUMANN_DIAG_BLOCK_NUM):
            mem_copy(
                tile_slice(l0b_slot, (16, 16), (diagonal_tile, diagonal_tile)),
                (tile_slice(right_l1, (16, 16), (diagonal_tile, diagonal_tile))).permute(1, 0),
            )

    def issue_packed64_diag_only_operands_to_l0_db(
        self, left_l1, right_l1, *, clear_l0: bool = True
    ):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        self.load_packed64_diag_only_operands_to_l0(left_l1, right_l1, l0a_write, l0b_write, clear_l0=clear_l0)

    def begin_mmad_raw_l0ab_db_packed64(self, c_tile, *, init_c: bool, unit_flag: int):
        """发起 full64 raw MMAD，显式指定 init/accumulate。"""
        l0a_read = self.raw_l0a_db.next_read()
        l0b_read = self.raw_l0b_db.next_read()
        matmul(c_tile, l0a_read, l0b_read, init=init_c, unit_flag=unit_flag)

    def raw_mmad_packed64_diag_only(
        self,
        left_l1,
        right_l1,
        c_tile,
        *,
        init_c: bool,
        unit_flag: int,
        clear_l0: bool = True,
    ):
        self.issue_packed64_diag_only_operands_to_l0_db(left_l1, right_l1, clear_l0=clear_l0)
        self.begin_mmad_raw_l0ab_db_packed64(c_tile, init_c=init_c, unit_flag=unit_flag)

    def raw_mmad_packed64_diag_only_db_pair(
        self,
        left_l10,
        right_l10,
        left_l11,
        right_l11,
        c_tile,
        *,
        init_c0: bool,
        unit_flag0: int,
        init_c1: bool,
        unit_flag1: int,
        clear_l0: bool = True,
    ):
        self.issue_packed64_diag_only_operands_to_l0_db(left_l10, right_l10, clear_l0=clear_l0)
        self.issue_packed64_diag_only_operands_to_l0_db(left_l11, right_l11, clear_l0=clear_l0)
        self.begin_mmad_raw_l0ab_db_packed64(c_tile, init_c=init_c0, unit_flag=unit_flag0)
        self.begin_mmad_raw_l0ab_db_packed64(c_tile, init_c=init_c1, unit_flag=unit_flag1)

    def half_l1_power_packed64_diag_only_on_c(
        self, left_l1, right_l1, dst_ring_buffer, *, clear_l0: bool
    ):
        c_power = self.raw_l0c_aux
        self.raw_mmad_packed64_diag_only(left_l1, right_l1, c_power, init_c=True, unit_flag=3, clear_l0=clear_l0)
        c_power_read = self.raw_l0c_aux
        self.fixpipe_packed64_full_to_half_l1(dst_ring_buffer, c_power_read)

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

    def issue_negative_t_identity_operands(self, negative_t, identity):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        mem_copy(l0a_write, negative_t)
        mem_copy(l0b_write, identity)

    def issue_identity_identity_operands(self, identity):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        mem_copy(l0a_write, identity)
        mem_copy(l0b_write, identity)

    def prepare_inv_init_from_negative_t_cube(self, negative_t, identity):
        """Cube 侧在 L0C 构造 scratch_l1 = (-T) @ I + I @ I。"""
        self.issue_negative_t_identity_operands(negative_t, identity)
        self.issue_identity_identity_operands(identity)
        c_inv_init = self.raw_l0c_main
        self.begin_mmad_raw_l0ab_db_packed64(c_inv_init, init_c=True, unit_flag=2)
        self.begin_mmad_raw_l0ab_db_packed64(c_inv_init, init_c=False, unit_flag=3)
        c_inv_read = self.raw_l0c_main
        self.fixpipe_packed64_full_to_half_l1(self.scratch_l1, c_inv_read)
        return self.scratch_l1

    def load_packed64_diagonal_inputs_from_l1_handoff(self, power_handoff_l1, identity):
        """消费 AIV `-T` handoff，并在 Cube 侧构造 `I + (-T)`。"""
        negative_t = power_handoff_l1
        scratch = self.prepare_inv_init_from_negative_t_cube(negative_t, identity)
        return (negative_t, identity, scratch)

    def neumann_diag_power2_update(self, negative_t, identity, scratch):
        self.half_l1_power_packed64_diag_only_on_c(negative_t, negative_t, self.tile_inv_l1, clear_l0=True)
        power2 = self.tile_inv_l1
        c_inv = self.raw_l0c_main
        self.raw_mmad_packed64_diag_only_db_pair(
            scratch, identity, scratch, power2, c_inv, init_c0=True, unit_flag0=2, init_c1=False, unit_flag1=3,
            clear_l0=False,
        )
        c_inv_read = self.raw_l0c_main
        self.fixpipe_packed64_full_to_half_l1(self.packed_inv64_l1, c_inv_read)
        return (power2, self.packed_inv64_l1)

    def neumann_diag_power4_update(self, power2, packed_inv):
        self.half_l1_power_packed64_diag_only_on_c(power2, power2, self.tile_power_l1, clear_l0=False)
        power4 = self.tile_power_l1
        c_inv = self.raw_l0c_main
        self.raw_mmad_packed64_diag_only(packed_inv, power4, c_inv, init_c=False, unit_flag=3, clear_l0=False)
        c_inv_read = self.raw_l0c_main
        self.fixpipe_packed64_full_to_half_l1(self.packed_inv64_l1, c_inv_read)
        return (power4, self.packed_inv64_l1)

    def neumann_diag_power8_update(self, power4, packed_inv):
        self.half_l1_power_packed64_diag_only_on_c(power4, power4, self.tile_inv_l1, clear_l0=False)
        power8 = self.tile_inv_l1
        c_inv = self.raw_l0c_main
        self.raw_mmad_packed64_diag_only(packed_inv, power8, c_inv, init_c=False, unit_flag=3, clear_l0=False)
        c_inv_read = self.raw_l0c_main
        self.fixpipe_packed64_full_to_half_l1(self.packed_inv64_l1, c_inv_read)
        return self.packed_inv64_l1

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

    def issue_odd_inv_odd_tmp_full64(self, packed_inv, tmp64):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        self._load_l1_block_to_l0a_block(self.packed64_block(packed_inv, 1, 1), l0a_write, 1, 1)
        self._load_l1_block_to_l0a_block(self.packed64_block(packed_inv, 3, 3), l0a_write, 3, 3)
        self._load_packed16_pair_to_full64_l0b_trans_with_gap(
            tmp64, l0b_write, src0_row_block=1, src0_col_block=0, src1_row_block=3, src1_col_block=2,
            dst_offset_elems=NEUMANN_DIAG_BLOCK_NUM * NEUMANN_FRACTAL_ELEMS,
            dst_gap_fractals=self.c64_odd_even_pair_dst_gap_fractals(),
        )

    def compose_odd_even_lower16_to32_accum_full64(self, scratch, packed_inv):
        """组合两个 32x32 对角子块内部的 lower 逆矩。"""
        self.issue_odd_lower_even_inv_full64(scratch, packed_inv)
        c_tmp = self.raw_l0c_aux
        self.begin_mmad_raw_l0ab_db_packed64(c_tmp, init_c=True, unit_flag=3)
        c_tmp_read = self.raw_l0c_aux
        self.fixpipe_packed64_full_to_half_l1(self.tile_inv_l1, c_tmp_read)
        tmp64 = self.tile_inv_l1
        self.issue_odd_inv_odd_tmp_full64(packed_inv, tmp64)
        c_inv = self.raw_l0c_main
        self.begin_mmad_raw_l0ab_db_packed64(c_inv, init_c=False, unit_flag=3)
        c_inv_read = self.raw_l0c_main
        # Keep the MMAD completion while the same result is published twice:
        # FP16 for C=J1*T10, then BF16 for the local32 [W,U] products.
        mem_copy(self.packed_inv64_l1, c_inv_read, options=copy_options(unit_flag=2))
        return self.packed_inv64_l1

    def issue_odd32_lower_even32_inv_full64(self, scratch, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        mem_copy(l0a_write, scratch)
        self._load_packed32_block_to_full64_l0b(
            packed_inv, l0b_write, src_row=0, src_col=0, dst_row=0, dst_col=0, transpose=True,
        )

    def prepare_odd32_inv_odd32_tmp_full64(self, packed_inv):
        l0a_write = self.raw_l0a_db.next_write()
        l0b_write = self.raw_l0b_db.next_write()
        self.zero_packed64_l0_operands(l0a_write, l0b_write)
        mem_copy(l0a_write, packed_inv)
        return (l0a_write, l0b_write)

    def complete_odd32_inv_odd32_tmp_full64(self, tmp64, l0a_write, l0b_write):
        self._load_packed32_block_to_full64_l0b(
            tmp64, l0b_write, src_row=HALF_CHUNK_SIZE, src_col=0, dst_row=HALF_CHUNK_SIZE, dst_col=0, transpose=True,
        )

    @jit
    def compute_pair_inverse(self, vector, identity, inverse_index):
        # Preserve the frozen372us Cube diagonal16 arithmetic and rounding.
        negative, identity_matrix, scratch = self.load_packed64_diagonal_inputs_from_l1_handoff(self.neumann_power_handoff_l1, identity)
        power2, packed_inverse = self.neumann_diag_power2_update(negative, identity_matrix, scratch)
        power4, packed_inverse = self.neumann_diag_power4_update(power2, packed_inverse)
        packed_inverse = self.neumann_diag_power8_update(power4, packed_inverse)
        packed_inverse = self.compose_odd_even_lower16_to32_accum_full64(scratch, packed_inverse)
        self.compose_odd_even_lower32_to64_accum_full64(scratch, packed_inverse)

    def compose_odd_even_lower32_to64_accum_full64(self, scratch, packed_inv):
        """Retain independent32 inverses and form C=J1*T10; never form J1*T10*J0."""
        self.fixpipe_packed64_full_to_bf16_l1(self.resident_inv_l1, self.raw_l0c_main)
        mem_copy(self.pair_cross_left, packed_inv[32:64, 32:64])
        mem_copy(self.pair_cross_right, scratch[32:64, 0:32].permute(1, 0))
        cross_c = reinterpret(self.raw_l0c_aux, layout=make_layout((32, 32)), data_format="nz", physical_layout=make_layout((2, 2, 16, 16)))
        matmul(cross_c, self.pair_cross_left, self.pair_cross_right, init=True)
        mem_copy(self.pair_cross_l1, cross_c)

    @jit
    def compute_u_pre_and_w_from_resident_inv_beta(self, gm_U_pre_scratch, gm_W_scratch, linear_idx, v_beta_l1, k_decayed_beta_l1):
        # Concatenate [W,U] in columns so one32x256 product corrects both.
        mem_copy(self.pair_cross_bf16_left, self.pair_cross_l1)
        for half in range_constexpr(2):
            inverse = self.l0a_db.next_write()
            mem_copy(inverse, self.resident_inv_l1[half * 32:half * 32 + 32, half * 32:half * 32 + 32])
            mem_copy(self.beta_l0b[0:128, 0:32], k_decayed_beta_l1[half * 32:half * 32 + 32, 0:128].permute(1, 0))
            mem_copy(self.beta_l0b[128:256, 0:32], v_beta_l1[half * 32:half * 32 + 32, 0:128].permute(1, 0))
            result = self.l0c_db.next_write()
            matmul(result, inverse, self.beta_l0b, init=True)
            if const_expr(half == 0):
                mem_copy(self.pair_first_l1, result)
            else:
                mem_copy(self.beta_l0b, self.pair_first_l1.permute(1, 0))
                matmul(result, self.pair_cross_bf16_left, self.beta_l0b, init=False)
            w = tile_slice(gm_W_scratch, (32, 128), (linear_idx * 2 + half, 0))
            u = tile_slice(gm_U_pre_scratch, (32, 128), (linear_idx * 2 + half, 0))
            mem_copy(w, result[0:32, 0:128])
            mem_copy(u, result[0:32, 128:256])

    def _raw_l0a_block(self, l0a_slot, row_block: int, col_block: int):
        return reinterpret(l0a_slot, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(row_block, col_block) * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0a_slot.physical_layout.stride))

    def _raw_l0b_block(self, l0b_slot, row_block: int, col_block: int):
        return reinterpret(l0b_slot, layout=make_layout((NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE)), offset=self.l0_matrix_block_offset_elems(row_block, col_block) * 2, physical_layout=make_layout(((NEUMANN_BLOCK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0b_slot.physical_layout.stride))

    def _load_l1_block_to_l0a_block(
        self, l1_block, l0a_slot, row_block: int, col_block: int,
    ):
        """把一个 packed L1 16x16 fractal 装入 full64 L0A 的指定块位置。"""
        _, l1_parent, _, _ = l1_block
        l0_tile = self._raw_l0a_block(l0a_slot, row_block, col_block)
        l1_tile = tile_slice(l1_parent, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (row_block, col_block))
        mem_copy(l0_tile, l1_tile)

    def _load_l1_block_to_l0b_block(
        self, l1_block, l0b_slot, row_block: int, col_block: int,
    ):
        """把一个 packed L1 16x16 fractal 转置装入 full64 L0B 的指定块位置。"""
        _, l1_parent, _, _ = l1_block
        l0_tile = self._raw_l0b_block(l0b_slot, row_block, col_block)
        l1_tile = tile_slice(l1_parent, (NEUMANN_BLOCK_SIZE, NEUMANN_BLOCK_SIZE), (row_block, col_block))
        mem_copy(l0_tile, (l1_tile).permute(1, 0))

    def _load_packed32_block_to_full64_l0b(
        self,
        l1_matrix,
        l0b_slot,
        *,
        src_row: int,
        src_col: int,
        dst_row: int,
        dst_col: int,
        src_packed_size: int = CHUNK_SIZE,
        transpose: bool = True,
    ):
        for row_offset in (0, NEUMANN_BLOCK_SIZE):
            l1_offset = (src_col // NEUMANN_BLOCK_SIZE) * src_packed_size * NEUMANN_BLOCK_SIZE
            l1_offset += (src_row + row_offset) * NEUMANN_BLOCK_SIZE + (src_col % NEUMANN_BLOCK_SIZE)
            l0_offset = self.l0_matrix_block_offset_elems(
                (dst_row + row_offset) // NEUMANN_BLOCK_SIZE, dst_col // NEUMANN_BLOCK_SIZE,
            )
            l1_tile = reinterpret(l1_matrix, layout=make_layout((NEUMANN_BLOCK_SIZE, HALF_CHUNK_SIZE)), offset=l1_offset * 2, physical_layout=make_layout(((HALF_CHUNK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l1_matrix.physical_layout.stride))
            if const_expr(transpose):
                mem_copy(
                    reinterpret(l0b_slot, layout=make_layout((HALF_CHUNK_SIZE, NEUMANN_BLOCK_SIZE)), offset=l0_offset * 2, data_format="nz"),
                    (l1_tile).permute(1, 0,),
                )
            else:
                l0_tile = reinterpret(l0b_slot, layout=make_layout((NEUMANN_BLOCK_SIZE, HALF_CHUNK_SIZE)), offset=l0_offset * 2, physical_layout=make_layout(((HALF_CHUNK_SIZE + 15) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=l0b_slot.physical_layout.stride))
                mem_copy(l0_tile, l1_tile)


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

    def _load_resident_inv_to_l0a(self):
        destination_2 = self.l0a_db.next_write()
        destination_2 = destination_2[tuple(map(slice, self.resident_inv_l1.shape))]
        mem_copy(destination_2, self.resident_inv_l1)
        return destination_2

    def _load_beta_to_l0b(self, beta_ring_buffer):
        destination_3 = self.beta_l0b
        destination_3_source = beta_ring_buffer.permute(1, 0)
        destination_3 = destination_3[tuple(map(slice, destination_3_source.shape))]
        mem_copy(destination_3, destination_3_source)
        return destination_3

    def _mm_resident_inv_beta(self, l0a_resident, l0b_beta):
        l0c_write = self.l0c_db.next_write()
        matmul(l0c_write, l0a_resident[0:CHUNK_SIZE, 0:CHUNK_SIZE], l0b_beta, init=True)


    @jit
    def compute_shared_per_d_scores(self, vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, inverse_index, buffer_parity):
        self.score_scale = vector.scale_value
        destination = self.l1_score_ring.next_write()
        if vector.scale_value >= -0.125 and vector.scale_value <= 0.125:
            fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format="nz", physical_layout=make_layout((32, 4, 16, 16)))
            vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0)
            vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1)
            vector.publish_pair_scores(fast_destination)
            source = reinterpret(self.l1_score_ring.next_read(), layout=make_layout((64, 512)), data_format="nz", physical_layout=make_layout((32, 4, 16, 16)))
            self.issue_six_complete32_scores(vector, source, inverse_index, buffer_parity)
        else:
            vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0, destination)
            vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1, destination)
            self.l1_shared_score_cache = self.l1_score_ring.next_read()
            self.issue_per16_cached_scores()

    @jit
    def issue_six_complete32_scores(self, vector, source, inverse_index, buffer_parity):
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
    def issue_cached_score_mmads(self):
        for index in range_constexpr(6):
            right_source = self.pair_score_l1[index * 16:index * 16 + 16, 256:384] if index < 2 else self.pair_score_l1[(index - 2) * 16:(index - 2) * 16 + 16, 384:512]
            mem_copy(self.shared_rhs_cache[index], right_source)
        for kind in range_constexpr(2):
            for row_block in range_constexpr(4):
                left_source = self.pair_score_l1[row_block * 16:row_block * 16 + 16, kind * 128:kind * 128 + 128]
                if const_expr(kind == 0):
                    mem_copy(self.per_d_left_k_l0a, left_source)
                else:
                    mem_copy(self.per_d_left_q_l0a, left_source)
                for col_block in range_constexpr(row_block + 1):
                    right = self.shared_rhs_cache[col_block if row_block < 2 else 2 + col_block]
                    if const_expr(kind == 0):
                        self.mm_per_d_kkt(row_block, col_block, right)
                    else:
                        self.mm_per_d_mqk(row_block, col_block, right)


    @jit
    def issue_per16_cached_scores(self):
        for kind in range_constexpr(2):
            for row in range_constexpr(4):
                left = tile_slice(self.l1_shared_score_cache, (16, 128), (2 * row + kind, 0))
                if const_expr(kind == 0):
                    mem_copy(self.per_d_left_k_l0a, left)
                else:
                    mem_copy(self.per_d_left_q_l0a, left)
                for col in range_constexpr(row + 1):
                    source = tile_slice(self.l1_shared_score_cache, (16, 128), (8 + row * (row + 1) // 2 + col, 0))
                    rhs = self.shared_rhs_cache[(row * (row + 1) // 2 + col) % 6]
                    mem_copy(rhs, source)
                    if const_expr(kind == 0):
                        self.mm_per_d_kkt(row, col, rhs)
                    else:
                        self.mm_per_d_mqk(row, col, rhs)



@jit
def _copy_padded_normalized_k(dst, src):
    """Snapshot all initialized rows, including the zero-padded tail.

    Raw stores initialize padding without widening the earlier DMA's valid
    extent. An explicit full-tile view includes padding needed by delayed work.
    """
    full_tile = src[0:CHUNK_SIZE, 0:D_HALF]
    mem_copy(dst, full_tile)


class _LegacyStageOneVector:
    """Vector 侧标量、mask、搬运和状态更新封装。"""

    def __init__(self, *, scale_value, subblock_idx, row32_layout=False):
        self.scale_value = scale_value
        self.subblock_idx = subblock_idx
        self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_qk_exchange = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)))
        self.ub_g_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
        self.ub_dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
        self.ub_alpha = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1).next_write()
        self.ub_beta_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, 1)), depth=1).next_write()
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)))
        self.ub_v_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
        self.ub_gamma_c = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, D_HALF)), depth=1).next_write()
        self.ub_cs_snapshot = [Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_mqk = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)), depth=2)
        if row32_layout:
            self.ub_bf16_nz = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((32, 128)), depth=2,
                physical_layout=make_layout((8, 2, 16, 16), stride=(528, 256, 16, 1)), data_format="nz",
            )
        else:
            self.ub_bf16_nz = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((64, 64)), depth=2,
                physical_layout=make_layout((4, 4, 16, 16), stride=(1040, 256, 16, 1)), data_format="nz",
            )
        self.ub_cast_bf16 = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
        self.ub_mqk_bf16 = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.ub_raw_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
        self.ub_kkt = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.ub_kkt_nz = RingBuffer(
            MemLoc.UB,
            dtypes.float16,
            make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)),
            depth=1,
            physical_layout=make_layout(
                ((CHUNK_SIZE + 16 - 1) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16),
                stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
            data_format="nz",
        ).next_write()
        self.ub_per_d_nd = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, D_HALF)), depth=2)
        self.ub_per_d_nz = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((NEUMANN_BLOCK_SIZE, D_HALF)),
            depth=2,
            physical_layout=make_layout(
                ((D_HALF + 16 - 1) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16),
                stride=((NEUMANN_BLOCK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
            data_format="nz",
        )
        self.l1_per_d_operand = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=2
        )
        self.beta_packet = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((64, 256)), depth=1).next_write()
        self.l1_K_decayed_beta_for_W = self.beta_packet[0:64, 0:128]
        self.l1_v_beta = self.beta_packet[0:64, 128:256]
        if row32_layout:
            self.ub_pair_score_fast = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((32, 512)),
                physical_layout=make_layout((32, 2, 16, 16), stride=(528, 256, 16, 1)), data_format="nz",
            )
        else:
            self.ub_pair_score_fast = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((64, 256)),
                physical_layout=make_layout((16, 4, 16, 16), stride=(1040, 256, 16, 1)), data_format="nz",
            )
        self.ub_shared_score_nz = reinterpret(self.ub_pair_score_fast, layout=make_layout((128, 128)), data_format="nz", physical_layout=make_layout((8, 8, 16, 16), stride=(2064, 256, 16, 1)))

    @staticmethod
    def _copy_bf16_gm_half_tile_to_ub(
        gm_tile, ub_ring_buffer, *, cols: int = SUPPORTED_HEAD_DIM
    ):
        mem_copy(ub_ring_buffer, gm_tile)

    def scratch_half_tile(self, gm_scratch, block_idx, cols: int):
        return tile_slice(gm_scratch, (HALF_CHUNK_SIZE, cols), (block_idx * 2 + self.subblock_idx, 0))

    def scratch_dhalf_tile(self, gm_scratch, block_idx):
        return tile_slice(gm_scratch, (CHUNK_SIZE, D_HALF), (block_idx, self.subblock_idx))

    @jit
    def publish_qk_partials(self, exchange, outgoing_partials):
        """Publish this AIV's Q/K partial sums before unrelated gate work."""
        vec_sync_notify(PIPE.V, PIPE.MTE3, QK_V_TO_MTE3_EVENT_ID)
        vec_sync_wait(PIPE.V, PIPE.MTE3, QK_V_TO_MTE3_EVENT_ID)
        mem_copy(exchange.flatten(), outgoing_partials.flatten())
        vec_sync_block_arrive(PIPE.MTE3, QK_PUBLISH_FLAG_ID, mode=1)

    @jit
    def issue_qk_partials(self, exchange, incoming_partials):
        """Issue the peer's Q/K partial sums before independent gate work."""
        vec_sync_block_wait(PIPE.MTE2, QK_PUBLISH_FLAG_ID, mode=1)
        mem_copy(incoming_partials.flatten(), exchange.flatten())
        vec_sync_notify(PIPE.MTE2, PIPE.V, QK_MTE2_TO_V_EVENT_ID)

    @jit
    def finish_issued_qk_partials(self):
        """Wait for peer partial sums and complete the cross-AIV handshake."""
        vec_sync_wait(PIPE.MTE2, PIPE.V, QK_MTE2_TO_V_EVENT_ID)
        vec_sync_block_arrive(PIPE.MTE2, QK_CONSUME_FLAG_ID, mode=1)
        vec_sync_block_wait(PIPE.MTE3, QK_CONSUME_FLAG_ID, mode=1)

    @jit
    def compute_qk_partial_sums(self, q_half, k_half, partials):
        """Reduce this AIV's Q/K halves to one FP32 sum per token row."""
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                q_unpacked = vload_unpack(q_half, offset, unpack_mode=UnpackMode.B16_TO_B32)
                q_value = vcast(q_unpacked, dtypes.float32, mask=lane_mask)
                k_unpacked = vload_unpack(k_half, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k_value = vcast(k_unpacked, dtypes.float32, mask=lane_mask)
                q_square = vmul(q_value, q_value, mask=lane_mask)
                q_partial = vreduce_sum(q_square, mask=lane_mask)
                k_square = vmul(k_value, k_value, mask=lane_mask)
                k_partial = vreduce_sum(k_square, mask=lane_mask)
                vstore_first(partials, row, q_partial)
                vstore_first(partials, CHUNK_SIZE + row, k_partial)
            vmem_bar("vst_vld")

    @jit
    def compute_qk_inverse_vectors(self, local_partials, peer_partials, inverse_norms):
        """Compute all 64 Q/K inverse norms as two vector operations."""
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            one = vdups(1.0, dtypes.float32, mask=lane_mask)
            q_local = vload(local_partials, 0)
            q_peer = vload(peer_partials, 0)
            q_square_sum = vadd(q_local, q_peer, mask=lane_mask)
            q_shifted = vadds(q_square_sum, 1e-06, mask=lane_mask)
            q_root = vsqrt(q_shifted, mask=lane_mask)
            q_inverse = vdiv(one, q_root, mask=lane_mask)
            vstore(inverse_norms, 0, q_inverse, lane_mask)
            k_local = vload(local_partials, CHUNK_SIZE)
            k_peer = vload(peer_partials, CHUNK_SIZE)
            k_square_sum = vadd(k_local, k_peer, mask=lane_mask)
            k_shifted = vadds(k_square_sum, 1e-06, mask=lane_mask)
            k_root = vsqrt(k_shifted, mask=lane_mask)
            k_inverse = vdiv(one, k_root, mask=lane_mask)
            vstore(inverse_norms, CHUNK_SIZE, k_inverse, lane_mask)
            vmem_bar("vst_vld")

    @jit
    def normalize_local_qk_from_inverse_vectors(self, q_half, k_half, inverse_norms):
        """Normalize both local BF16 halves from packed Q/K inverse vectors."""
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                q_unpacked = vload_unpack(q_half, offset, unpack_mode=UnpackMode.B16_TO_B32)
                q_value = vcast(q_unpacked, dtypes.float32, mask=lane_mask)
                q_inverse = vload_broadcast(inverse_norms, row)
                q_normalized = vmul(q_value, q_inverse, mask=lane_mask)
                q_bf16 = vcast(q_normalized, dtypes.bfloat16, mask=lane_mask)
                vstore_pack(q_half, offset, q_bf16, lane_mask, pack_mode=PackMode.B32_TO_B16)
                k_unpacked = vload_unpack(k_half, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k_value = vcast(k_unpacked, dtypes.float32, mask=lane_mask)
                k_inverse = vload_broadcast(inverse_norms, CHUNK_SIZE + row)
                k_normalized = vmul(k_value, k_inverse, mask=lane_mask)
                k_bf16 = vcast(k_normalized, dtypes.bfloat16, mask=lane_mask)
                vstore_pack(k_half, offset, k_bf16, lane_mask, pack_mode=PackMode.B32_TO_B16)
            vmem_bar("vst_vld")

    @jit
    def prefetch_qk_local_halves(
        self,
        gm_Q,
        gm_K,
        batch_idx,
        qk_head_idx,
        chunk_idx,
        valid_rows,
        buffer_parity: int,
    ):
        """Prefetch this AIV's Q/K halves without publishing an event yet."""
        q_local_half = tile_slice(
            gm_Q[batch_idx, qk_head_idx, None, None], (CHUNK_SIZE, D_HALF), (chunk_idx, self.subblock_idx),
        )
        k_local_half = tile_slice(
            gm_K[batch_idx, qk_head_idx, None, None], (CHUNK_SIZE, D_HALF), (chunk_idx, self.subblock_idx),
        )
        q_local_half = _valid_rows_view(q_local_half, valid_rows, D_HALF)
        k_local_half = _valid_rows_view(k_local_half, valid_rows, D_HALF)
        mem_copy(self.ub_q[buffer_parity], q_local_half)
        mem_copy(self.ub_k[buffer_parity], k_local_half)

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
    def finish_and_publish_qk_partials(
        self, gm_qk_exchange, block_idx, valid_rows, buffer_parity: int
    ):
        """Reduce the local halves and publish both partial-sum vectors."""
        if self.subblock_idx == 0:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        else:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_SUBBLOCK1_EVENT_ID)
        q_half = self.ub_q[buffer_parity]
        k_half = self.ub_k[buffer_parity]
        if valid_rows < CHUNK_SIZE:
            self._fill_bf16_invalid_rows(q_half, valid_rows=valid_rows, cols=D_HALF, value=0.0)
            self._fill_bf16_invalid_rows(k_half, valid_rows=valid_rows, cols=D_HALF, value=0.0)
        local_partials = self.ub_qk_exchange.flatten()[0:2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        self.compute_qk_partial_sums(q_half, k_half, local_partials)
        local_partials = self.ub_qk_exchange.flatten()[0:2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        if self.subblock_idx == 0:
            self.publish_qk_partials(gm_qk_exchange[block_idx, 0, None, None], local_partials)
        else:
            self.publish_qk_partials(gm_qk_exchange[block_idx, 1, None, None], local_partials)

    @jit
    def issue_peer_qk_partials(self, gm_qk_exchange, block_idx):
        """Start receiving both partial-sum vectors from the peer AIV."""
        incoming_partials = self.ub_qk_exchange.flatten()[2 * CHUNK_SIZE:2 * CHUNK_SIZE + 2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        if self.subblock_idx == 0:
            self.issue_qk_partials(gm_qk_exchange[block_idx, 1, None, None], incoming_partials)
        else:
            self.issue_qk_partials(gm_qk_exchange[block_idx, 0, None, None], incoming_partials)

    @jit
    def finish_qk_partial_exchange(self, buffer_parity: int):
        """Finish the one-round exchange and normalize both local halves."""
        self.finish_issued_qk_partials()
        local_partials = self.ub_qk_exchange
        peer_partials = self.ub_qk_exchange.flatten()[2 * CHUNK_SIZE:2 * CHUNK_SIZE + 2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        inverse_norms = self.ub_qk_exchange.flatten()[4 * CHUNK_SIZE:4 * CHUNK_SIZE + 2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        q_half = self.ub_q[buffer_parity]
        k_half = self.ub_k[buffer_parity]
        self.compute_qk_inverse_vectors(local_partials, peer_partials, inverse_norms)
        self.normalize_local_qk_from_inverse_vectors(q_half, k_half, inverse_norms)
        return (k_half, q_half)

    @jit
    def issue_raw_gate(
        self, gm_g, gm_A_log, gm_dt_bias, batch_idx, head_idx, chunk_idx, valid_rows
    ):
        """Issue raw gate inputs before Q/K normalization and exchange."""
        g_chunk = tile_slice(
            gm_g[batch_idx, head_idx, None, None], (CHUNK_SIZE, D_HALF), (chunk_idx, self.subblock_idx),
        )
        g_chunk = _valid_rows_view(g_chunk, valid_rows, D_HALF)
        bias_half = tile_slice(gm_dt_bias[head_idx, None], (D_HALF,), (self.subblock_idx,))
        alpha = tile_slice(gm_A_log, (1,), (head_idx,))
        mem_copy(self.ub_g_raw, g_chunk)
        mem_copy(self.ub_dt_bias, bias_half)
        mem_copy(self.ub_alpha, alpha)
        vec_sync_notify(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)

    @jit
    def activate_issued_gate(self, lower_bound, valid_rows, buffer_parity: int):
        """Wait for issued gate inputs, activate them, then take cumsum."""
        vec_sync_wait(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)
        g_slot = self.ub_g_raw
        rows_to_activate = valid_rows
        gate_cumsum_snapshot = self.ub_cs_snapshot[buffer_parity]
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            bound = vdups(lower_bound, dtypes.float32, mask=lane_mask)
            one = vdups(1.0, dtypes.float32, mask=lane_mask)
            alpha = vload_broadcast(self.ub_alpha, 0)
            alpha_exp = vexp(alpha, mask=lane_mask)
            neg_exp_a = vmuls(alpha_exp, -1.0, mask=lane_mask)
            prefix = vdups(0.0, dtypes.float32, mask=lane_mask)
            dt_bias = vload(self.ub_dt_bias, 0)
            for row in dsl_range(0, rows_to_activate, 1, unroll=4):
                offset = row * D_HALF
                unpacked_g = vload_unpack(g_slot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                raw_g = vcast(unpacked_g, dtypes.float32, mask=lane_mask)
                biased_g = vadd(raw_g, dt_bias, mask=lane_mask)
                gate_logit = vmul(neg_exp_a, biased_g, mask=lane_mask)
                exp_gate_logit = vexp(gate_logit, mask=lane_mask)
                gate_denominator = vadd(one, exp_gate_logit, mask=lane_mask)
                gate = vdiv(bound, gate_denominator, mask=lane_mask)
                prefix = vadd(prefix, gate, mask=lane_mask)
                vstore(gate_cumsum_snapshot, offset, prefix, lane_mask)
            for row in dsl_range(valid_rows, CHUNK_SIZE, 1, unroll=4):
                vstore(gate_cumsum_snapshot, row * D_HALF, prefix, lane_mask)
            vmem_bar("vst_vld")
        return gate_cumsum_snapshot

    @jit
    def issue_raw_beta(self, gm_beta, batch_idx, head_idx, chunk_idx, valid_rows):
        """Issue one raw BF16 beta-logit chunk before per-D work."""
        beta_chunk = tile_slice(gm_beta[batch_idx, head_idx, None, None], (CHUNK_SIZE, 1), (chunk_idx, 0))
        beta_chunk = _valid_rows_view(beta_chunk, valid_rows, 1)
        mem_copy(self.ub_beta_raw, beta_chunk)
        vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)

    @jit
    def activate_issued_beta(self, valid_rows):
        """Wait for issued beta logits and apply sigmoid."""
        vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        beta_slot = self.ub_beta_raw
        with vf(mode="simd"):
            lane_mask, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32, mask=lane_mask)
            unpacked_beta = vload_unpack(beta_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            raw_beta = vcast(unpacked_beta, dtypes.float32, mask=lane_mask)
            neg_beta = vmuls(raw_beta, -1.0, mask=lane_mask)
            exp_neg_beta = vexp(neg_beta, mask=lane_mask)
            sigmoid_denominator = vadd(one, exp_neg_beta, mask=lane_mask)
            beta = vdiv(one, sigmoid_denominator, mask=lane_mask)
            zero = vdups(0.0, dtypes.float32, mask=lane_mask)
            valid_mask, _ = update_mask(valid_rows, elem_bits=32)
            invalid_mask = mask_xor(lane_mask, valid_mask, exec_mask=lane_mask)
            vstore(self.ub_beta, 0, beta, valid_mask)
            vstore(self.ub_beta, 0, zero, invalid_mask)
            vmem_bar("vst_vld")
        return self.ub_beta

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
                neg_t_fp16 = vcast(neg_t, dtypes.float16, mask=row_mask)
                packed = vpack(vreinterpret_lanes(neg_t_fp16, dtypes.uint32), dtypes.uint16)
                packed_half = vreinterpret(packed, dtypes.float16)
                vstore_strided(self.ub_kkt_nz, row * 16, packed_half, store_mask, block_stride=nz_stride // 16)
        self._store_neumann_tmp_to_handoff_l1(power_handoff_l1, subblock_base)

    @jit
    def issue_beta_weighted_v(self, gm_V, batch_idx, head_idx, chunk_idx, valid_rows):
        """Issue V one task before its C3 vector transform consumes it."""
        v_half = tile_slice(gm_V[batch_idx, head_idx, None, None], (CHUNK_SIZE, D_HALF), (chunk_idx, self.subblock_idx))
        v_half = _valid_rows_view(v_half, valid_rows, D_HALF)
        self._copy_bf16_gm_half_tile_to_ub(v_half, self.ub_v_raw, cols=D_HALF)
        vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)

    @jit
    def prepare_beta_weighted_c3_operands(
        self, beta_slot, buffer_parity: int, valid_rows
    ):
        """Construct C3 operands after the prior-task V prefetch is ready."""
        raw_k_snapshot = self.ub_raw_k[buffer_parity]
        gate_cumsum_snapshot = self.ub_cs_snapshot[buffer_parity]
        self._finish_beta_weighted_c3_operands(
            self.ub_v_raw, beta_slot, raw_k_snapshot, gate_cumsum_snapshot, valid_rows,
        )

    @jit
    def prepare_normalized_chunk_inputs(
        self,
        normalized_k_dhalf,
        normalized_q_dhalf,
        gate_cumsum_dhalf,
        buffer_parity: int,
    ):
        raw_k_snapshot = self.ub_raw_k[buffer_parity]
        gate_cumsum_tile = gate_cumsum_dhalf[0:CHUNK_SIZE, 0:D_HALF]
        _copy_padded_normalized_k(raw_k_snapshot, normalized_k_dhalf)
        cast_write = self.ub_cast_bf16
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                gamma = vload(gate_cumsum_tile, offset)
                exp_value = vexp(gamma, mask=row_mask)
                raw_q = vload_unpack(normalized_q_dhalf, offset, unpack_mode=UnpackMode.B16_TO_B32)
                q_value = vcast(raw_q, dtypes.float32, mask=row_mask)
                q_decayed = vmul(q_value, exp_value, mask=row_mask)
                q_decayed = vmuls(q_decayed, self.scale_value, mask=row_mask)
                q_decayed_bf16 = vcast(q_decayed, dtypes.bfloat16, mask=row_mask)
                vstore_pack(cast_write, offset, q_decayed_bf16, row_mask, pack_mode="b32_to_b16")
        return (
            self.ub_cast_bf16,
            gate_cumsum_dhalf,
            normalized_k_dhalf,
            normalized_q_dhalf,
        )

    @jit
    def finish_mqk(
        self, gm_Mqk_scratch, block_idx, subblock_base: int, buffer_parity: int
    ):
        Mqk_part = self.scratch_half_tile(gm_Mqk_scratch, block_idx, CHUNK_SIZE)
        self._store_masked_mqk_to_bf16_gm(Mqk_part, buffer_parity)
        return self.ub_cs_snapshot[buffer_parity][CHUNK_SIZE - 1:CHUNK_SIZE, None]

    def store_q_decayed_scratch(self, gm_Q_decayed_scratch, block_idx, q_decayed_slot):
        Q_decayed_slot_part = self.scratch_dhalf_tile(gm_Q_decayed_scratch, block_idx)
        mem_copy(Q_decayed_slot_part,
                 q_decayed_slot[:Q_decayed_slot_part.shape[0], :Q_decayed_slot_part.shape[1]])

    @jit
    def store_restored_state_inputs(
        self,
        gm_K_restored_scratch,
        gm_gamma_C_scratch,
        block_idx,
        gamma_c_slot,
        buffer_parity: int,
    ):
        raw_k_snapshot = self.ub_raw_k[buffer_parity]
        gate_cumsum_snapshot = self.ub_cs_snapshot[buffer_parity]
        K_restored_dhalf = self.scratch_dhalf_tile(gm_K_restored_scratch, block_idx)
        cast_write = self.ub_cast_bf16
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            cs_last = vload(gamma_c_slot, 0)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                raw_k = vload_unpack(raw_k_snapshot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k_value = vcast(raw_k, dtypes.float32, mask=row_mask)
                gate_cumsum = vload(gate_cumsum_snapshot, offset)
                restore_scale = vexp_sub(cs_last, gate_cumsum, mask=row_mask)
                restored = vmul(k_value, restore_scale, mask=row_mask)
                restored_bf16 = vcast(restored, dtypes.bfloat16, mask=row_mask)
                vstore_pack(cast_write, offset, restored_bf16, row_mask, pack_mode="b32_to_b16")
        cast_read = self.ub_cast_bf16
        mem_copy(K_restored_dhalf, cast_read[:K_restored_dhalf.shape[0], :K_restored_dhalf.shape[1]])
        gamma_c_write = self.ub_gamma_c
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            gamma_c = vload(gamma_c_slot, 0)
            gamma_c_exp = vexp(gamma_c, mask=row_mask)
            vstore(gamma_c_write, 0, gamma_c_exp, row_mask)
        gamma_c_gm = tile_slice(gm_gamma_C_scratch, (D_HALF, 1), (block_idx * 2 + self.subblock_idx, 0))
        gamma_c_read = self.ub_gamma_c
        mem_copy(gamma_c_gm.view(1, D_HALF), gamma_c_read)

    @jit
    def build_per_d_left_k_and_decay(
        self, normalized_k_dhalf, gate_cumsum_dhalf, row_block: int, left_k_l1_operand
    ):
        k_read = tile_slice(normalized_k_dhalf, (NEUMANN_BLOCK_SIZE, D_HALF), (row_block, 0))
        decay_scratch = tile_slice(self.ub_qk_exchange, (NEUMANN_BLOCK_SIZE, D_HALF), (0, 0))
        ref_offset = row_block * NEUMANN_BLOCK_SIZE * D_HALF
        nd_write = self.ub_per_d_nd.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            ref = vload(gate_cumsum_dhalf, ref_offset)
            for row in dsl_range(0, NEUMANN_BLOCK_SIZE, 1, unroll=2):
                offset = row * D_HALF
                g_offset = (row_block * NEUMANN_BLOCK_SIZE + row) * D_HALF
                unpacked_k = vload_unpack(k_read, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k = vcast(unpacked_k, dtypes.float32, mask=mask)
                gate_cumsum = vload(gate_cumsum_dhalf, g_offset)
                decay = vexp_sub(gate_cumsum, ref, mask=mask)
                vstore(decay_scratch, offset, decay, mask)
                k_decayed = vmul(k, decay, mask=mask)
                k_decayed_bf16 = vcast(k_decayed, dtypes.bfloat16, mask=mask)
                vstore_pack(nd_write, offset, k_decayed_bf16, mask, pack_mode="b32_to_b16")
            vmem_bar("vst_vld")
        nd_read = self.ub_per_d_nd.next_read()
        self._write_per_d_full_d_handoff(left_k_l1_operand, nd_read)

    @jit
    def build_per_d_left_q_from_decay(
        self, normalized_q_dhalf, row_block: int, left_q_l1_operand
    ):
        q_read = tile_slice(normalized_q_dhalf, (NEUMANN_BLOCK_SIZE, D_HALF), (row_block, 0))
        decay_scratch = tile_slice(self.ub_qk_exchange, (NEUMANN_BLOCK_SIZE, D_HALF), (0, 0))
        nd_write = self.ub_per_d_nd.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            for row in dsl_range(0, NEUMANN_BLOCK_SIZE, 1, unroll=2):
                offset = row * D_HALF
                unpacked_q = vload_unpack(q_read, offset, unpack_mode=UnpackMode.B16_TO_B32)
                q = vcast(unpacked_q, dtypes.float32, mask=mask)
                decay = vload(decay_scratch, offset)
                q_decayed = vmul(q, decay, mask=mask)
                scaled_q = vmuls(q_decayed, self.scale_value, mask=mask)
                scaled_q_bf16 = vcast(scaled_q, dtypes.bfloat16, mask=mask)
                vstore_pack(nd_write, offset, scaled_q_bf16, mask, pack_mode="b32_to_b16")
        nd_read = self.ub_per_d_nd.next_read()
        self._write_per_d_full_d_handoff(left_q_l1_operand, nd_read)

    @jit
    def build_per_d_right(
        self,
        normalized_k_dhalf,
        gate_cumsum_dhalf,
        row_block: int,
        col_block: int,
        right_k_l1_operand,
    ):
        k_read = tile_slice(normalized_k_dhalf, (NEUMANN_BLOCK_SIZE, D_HALF), (col_block, 0))
        ref_offset = row_block * NEUMANN_BLOCK_SIZE * D_HALF
        nd_write = self.ub_per_d_nd.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            ref = vload(gate_cumsum_dhalf, ref_offset)
            for row in dsl_range(0, NEUMANN_BLOCK_SIZE, 1, unroll=2):
                offset = row * D_HALF
                g_offset = (col_block * NEUMANN_BLOCK_SIZE + row) * D_HALF
                unpacked_k = vload_unpack(k_read, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k = vcast(unpacked_k, dtypes.float32, mask=mask)
                gate_cumsum = vload(gate_cumsum_dhalf, g_offset)
                decay = vexp_sub(ref, gate_cumsum, mask=mask)
                restored_k = vmul(k, decay, mask=mask)
                restored_k_bf16 = vcast(restored_k, dtypes.bfloat16, mask=mask)
                vstore_pack(nd_write, offset, restored_k_bf16, mask, pack_mode="b32_to_b16")
        nd_read = self.ub_per_d_nd.next_read()
        self._write_per_d_full_d_handoff(right_k_l1_operand, nd_read)

    @jit
    def _fill_bf16_invalid_rows(self, ub_tile, *, valid_rows, cols: int, value: float):
        """用真实 BF16 常量初始化 [valid_rows, 64) 的无效行。"""
        with vf(mode="simd"):
            lane_mask, _ = update_mask(cols, elem_bits=16)
            fill_bf16 = vdups(value, dtypes.bfloat16, mask=lane_mask)
            for row in dsl_range(valid_rows, CHUNK_SIZE, 1, unroll=4):
                vstore(ub_tile, row * cols, fill_bf16, lane_mask)
            vmem_bar("vst_vld")

    @jit
    def _finish_beta_weighted_c3_operands(
        self, v_slot, beta_slot, raw_k_snapshot, gate_cumsum_snapshot, valid_rows
    ):
        cast_write = self.ub_cast_bf16
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                beta = vload_broadcast(beta_slot, row)
                neg_beta = vmuls(beta, -1.0, mask=row_mask)
                cs_value = vload(gate_cumsum_snapshot, offset)
                raw_k = vload_unpack(raw_k_snapshot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                k_value = vcast(raw_k, dtypes.float32, mask=row_mask)
                decay = vexp(cs_value, mask=row_mask)
                k_decayed = vmul(k_value, decay, mask=row_mask)
                k_decayed_beta = vmul(k_decayed, neg_beta, mask=row_mask)
                k_decayed_beta_bf16 = vcast(k_decayed_beta, dtypes.bfloat16, mask=row_mask)
                vstore_pack(cast_write, offset, k_decayed_beta_bf16, row_mask, pack_mode="b32_to_b16")
        cast_read = self.ub_cast_bf16
        nd2nz_tile(self.ub_bf16_nz.next_write(), cast_read)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_K_decayed_beta_for_W, self.ub_bf16_nz.next_read())
        vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)
        if valid_rows < CHUNK_SIZE:
            self._fill_bf16_invalid_rows(v_slot, valid_rows=valid_rows, cols=D_HALF, value=0.0)
        cast_write = self.ub_cast_bf16
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                offset = row * D_HALF
                beta = vload_broadcast(beta_slot, row)
                raw_v = vload_unpack(v_slot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                v_value = vcast(raw_v, dtypes.float32, mask=row_mask)
                v_beta = vmul(v_value, beta, mask=row_mask)
                v_beta_bf16 = vcast(v_beta, dtypes.bfloat16, mask=row_mask)
                vstore_pack(cast_write, offset, v_beta_bf16, row_mask, pack_mode="b32_to_b16")
        cast_read = self.ub_cast_bf16
        nd2nz_tile(self.ub_bf16_nz.next_write(), cast_read)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_v_beta, self.ub_bf16_nz.next_read())

    @jit
    def _store_masked_mqk_to_bf16_gm_per16(self, gm_tile, buffer_parity: int):
        mqk_slot = reinterpret(self.ub_mqk.next_read(), layout=make_layout((32, 64)))
        bf16_write = self.ub_mqk_bf16
        with vf(mode="simd"):
            row_mask, _ = update_mask(VL, elem_bits=32)
            zero_reg = vdups(0.0, dtypes.float32, mask=row_mask)
            for row in dsl_range(0, HALF_CHUNK_SIZE, 1, unroll=4):
                off = row * CHUNK_SIZE
                keep, _ = update_mask(self.subblock_idx * HALF_CHUNK_SIZE + row + 1, elem_bits=32)
                mqk = vload(mqk_slot, off)
                mqk_tril = vselect_raw(mqk, zero_reg, cond_mask=keep)
                mqk_bf16 = vcast(mqk_tril, dtypes.bfloat16, mask=row_mask)
                vstore_pack(bf16_write, off, mqk_bf16, row_mask, pack_mode="b32_to_b16")
        mem_copy(gm_tile, self.ub_mqk_bf16)

    @jit
    def _write_per_d_full_d_handoff(self, full_ring_buffer, nd_slot):
        nz_slot = self.ub_per_d_nz.next_write()
        nd2nz_tile(nz_slot, nd_slot)
        copy_destination = full_ring_buffer.next_write().partition(dim=1, part_id=self.subblock_idx)
        copy_source = nz_slot
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    def _store_dhalf_nz_ub_to_full_l1(self, l1_dst, ub_nz_src):
        copy_destination = l1_dst.partition(dim=1, part_id=self.subblock_idx)
        copy_source = ub_nz_src
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])

    def _store_neumann_tmp_to_handoff_l1(self, l1_dst, subblock_base: int):
        copy_destination = l1_dst.partition(dim=0, part_id=subblock_base)
        copy_source = self.ub_kkt_nz
        mem_copy(copy_destination, copy_source[:copy_destination.shape[0], :copy_destination.shape[1]])










    @jit
    def pack_shared_score_panel(self, normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx):
        """Pack every causal score block using centered references shared by 32 rows."""
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            reference_front = vload(gate_cumsum_dhalf, 16 * D_HALF)
            reference_back = vload(gate_cumsum_dhalf, 48 * D_HALF)
            if const_expr(panel_idx == 0):
                reference = reference_front
            else:
                reference = reference_back
            for qk_half_idx in range_constexpr(2):
                col_block = panel_idx * 2 + qk_half_idx
                for row in dsl_range(0, NEUMANN_BLOCK_SIZE, 1, unroll=2):
                    panel_row = qk_half_idx * NEUMANN_BLOCK_SIZE + row
                    logical_row = panel_idx * HALF_CHUNK_SIZE + panel_row
                    element_offset = logical_row * D_HALF
                    q_value = vcast(
                        vload_unpack(normalized_q_dhalf, element_offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=lane_mask,
                    )
                    k_value = vcast(
                        vload_unpack(normalized_k_dhalf, element_offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=lane_mask,
                    )
                    gate = vload(gate_cumsum_dhalf, element_offset)
                    decay = vexp_sub(gate, reference, mask=lane_mask)
                    self.store_shared_score_operand16(
                        cast_and_pack_bf16(vmul(k_value, decay, mask=lane_mask), lane_mask), 2 * col_block, row, low_mask
                    )
                    self.store_shared_score_operand16(
                        cast_and_pack_bf16(
                            vmuls(vmul(q_value, decay, mask=lane_mask), self.scale_value, mask=lane_mask), lane_mask
                        ),
                        2 * col_block + 1,
                        row,
                        low_mask,
                    )
                    for row_group in range_constexpr(2):
                        if const_expr(col_block < 2 * (row_group + 1)):
                            if const_expr(row_group == 0):
                                right_reference = reference_front
                            else:
                                right_reference = reference_back
                            right_decay = vexp_sub(right_reference, gate, mask=lane_mask)
                            right_tile = 8 + row_group * 2 + col_block
                            self.store_shared_score_operand16(
                                cast_and_pack_bf16(vmul(k_value, right_decay, mask=lane_mask), lane_mask),
                                right_tile,
                                row,
                                low_mask,
                            )

    def store_shared_score_operand16(self, value, tile, row, lane_mask):
        vstore_strided(
            self.ub_shared_score_nz,
            (tile * NEUMANN_BLOCK_SIZE + row) * 16,
            value,
            lane_mask,
            block_stride=self.ub_shared_score_nz.physical_layout.stride[0] // 16,
        )


class StageOneVector(_LegacyStageOneVector):
    """D-half preprocessing; complete32 scores/inverse retain row ownership."""

    def __init__(self, *, scale_value, subblock_idx):
        super().__init__(scale_value=scale_value, subblock_idx=subblock_idx)

    @jit
    def _store_masked_mqk_to_bf16_gm(self, gm_tile, buffer_parity: int):
        self._store_masked_mqk_to_bf16_gm_per16(gm_tile, buffer_parity)

    @jit
    def finish_and_publish_qk_partials(self, gm_qk_exchange, block_idx, valid_rows, buffer_parity: int):
        if self.subblock_idx == 0:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        else:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_SUBBLOCK1_EVENT_ID)
        q_half, k_half = self.ub_q[buffer_parity], self.ub_k[buffer_parity]
        if valid_rows < CHUNK_SIZE:
            self._fill_bf16_invalid_rows(q_half, valid_rows=valid_rows, cols=D_HALF, value=0.0)
            self._fill_bf16_invalid_rows(k_half, valid_rows=valid_rows, cols=D_HALF, value=0.0)
        partials = self.ub_qk_exchange.flatten()[0:2 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        self.compute_qk_partial_sums(q_half, k_half, partials)
        if self.subblock_idx == 0:
            self.publish_qk_partials(gm_qk_exchange[block_idx, 0, 0:2, None], partials)
        else:
            self.publish_qk_partials(gm_qk_exchange[block_idx, 1, 0:2, None], partials)

    @jit
    def issue_peer_qk_partials(self, gm_qk_exchange, block_idx):
        peer = self.ub_qk_exchange.flatten()[2 * CHUNK_SIZE:4 * CHUNK_SIZE,].reshape((2, CHUNK_SIZE))
        if self.subblock_idx == 0:
            self.issue_qk_partials(gm_qk_exchange[block_idx, 1, 0:2, None], peer)
        else:
            self.issue_qk_partials(gm_qk_exchange[block_idx, 0, 0:2, None], peer)

    @jit
    def pack_shared_score_panel(self, normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx):
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            front = vload(gate_cumsum_dhalf, 16 * 64)
            back = vload(gate_cumsum_dhalf, 48 * 64)
            reference = front if panel_idx == 0 else back
            for row in dsl_range(0, 32, 1, unroll=2):
                logical_row = panel_idx * 32 + row
                off = logical_row * 64
                q = vcast(vload_unpack(normalized_q_dhalf, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                k = vcast(vload_unpack(normalized_k_dhalf, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                gate = vload(gate_cumsum_dhalf, off)
                decay = vexp_sub(gate, reference, mask=mask)
                self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, logical_row, low)
                self.store_pair_score_fast(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, logical_row, low)
                if const_expr(panel_idx == 0):
                    front_decay = vexp_sub(front, gate, mask=mask)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, front_decay, mask=mask), mask), 2, logical_row, low)
                back_decay = vexp_sub(back, gate, mask=mask)
                self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, back_decay, mask=mask), mask), 3, logical_row, low)

    def store_pair_score_fast(self, value, operand, row, mask):
        stride = self.ub_pair_score_fast.physical_layout.stride[0]
        vstore_strided(self.ub_pair_score_fast, operand * 4 * stride + row * 16, value, mask, block_stride=stride // 16)

    @jit
    def publish_pair_scores(self, destination):
        # One acquired L1 root, four complete64x64 D-half field writes per AIV.
        for field in range_constexpr(4):
            dst = tile_slice(destination, (64, 128), (0, field)).partition(dim=1, part_id=self.subblock_idx)
            src = tile_slice(self.ub_pair_score_fast, (64, 64), (0, field))
            mem_copy(dst, src)

    def store_pair_score(self, value, tile, row, mask):
        stride = self.ub_shared_score_nz.physical_layout.stride[0]
        vstore_strided(self.ub_shared_score_nz, (tile * 16 + row) * 16, value, mask, block_stride=stride // 16)

    @jit
    def pack_per16_score_panel(self, normalized_q, normalized_k, cumsum, panel_idx, destination):
        """Preserve bounded per16 coordinates while each AIV publishes its D half."""
        for half in range_constexpr(2):
            col_block = panel_idx * 2 + half
            with vf(mode="simd"):
                mask, _ = update_mask(64, elem_bits=32)
                low, _ = update_mask(64, elem_bits=16)
                ref = vload(cumsum, col_block * 16 * 64)
                for row in dsl_range(0, 16, 1, unroll=2):
                    off = (col_block * 16 + row) * 64
                    q = vcast(vload_unpack(normalized_q, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    k = vcast(vload_unpack(normalized_k, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(cumsum, off)
                    decay = vexp_sub(gate, ref, mask=mask)
                    self.store_pair_score(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, row, low)
                    self.store_pair_score(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, row, low)
                    for row_block in range_constexpr(4):
                        if const_expr(row_block >= col_block):
                            right_decay = vexp_sub(vload(cumsum, row_block * 16 * 64), gate, mask=mask)
                            self.store_pair_score(cast_and_pack_bf16(vmul(k, right_decay, mask=mask), mask), 2 + row_block, row, low)
            for kind in range_constexpr(2):
                dst = tile_slice(destination, (16, 128), (2 * col_block + kind, 0)).partition(dim=1, part_id=self.subblock_idx)
                mem_copy(dst, self.ub_shared_score_nz[kind * 16:kind * 16 + 16, 0:64])
            for row_block in range_constexpr(4):
                if const_expr(row_block >= col_block):
                    dst = tile_slice(destination, (16, 128), (8 + row_block * (row_block + 1) // 2 + col_block, 0)).partition(dim=1, part_id=self.subblock_idx)
                    mem_copy(dst, self.ub_shared_score_nz[(2 + row_block) * 16:(3 + row_block) * 16, 0:64])



class StageOneVectorRow32(_LegacyStageOneVector):
    """Each AIV owns32 full-D rows; compose gate coordinates at consumers."""

    @jit
    def _store_masked_mqk_to_bf16_gm(self, gm_tile, buffer_parity: int):
        self._store_masked_mqk_to_bf16_gm_per16(gm_tile, buffer_parity)


    def __init__(self, *, scale_value, subblock_idx):
        super().__init__(scale_value=scale_value, subblock_idx=subblock_idx, row32_layout=True)
        self.ub_q = [x.reshape((32, 128)) for x in self.ub_q]
        self.ub_k = [x.reshape((32, 128)) for x in self.ub_k]
        self.ub_g_raw = self.ub_g_raw.reshape((32, 128))
        self.ub_v_raw = self.ub_v_raw.reshape((32, 128))
        self.ub_cs_snapshot = [x.reshape((32, 128)) for x in self.ub_cs_snapshot]
        self.ub_raw_k = [x.reshape((32, 128)) for x in self.ub_raw_k]
        self.ub_cast_bf16 = self.ub_cast_bf16.reshape((32, 128))
        self.pair_refs = self.ub_qk_exchange.flatten()[768:1280,].reshape((4, 128))
        self.pair_totals = [self.ub_qk_exchange.flatten()[1280:1408,], self.ub_qk_exchange.flatten()[1408:1536,]]

        self.pair_offsets = [self.ub_qk_exchange.flatten()[1600:1728,], self.ub_qk_exchange.flatten()[1728:1856,]]


    @jit
    def local_valid(self, valid):
        rows = valid - self.subblock_idx * 32
        if rows < 0:
            rows = 0
        if rows > 32:
            rows = 32
        return rows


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
    def finish_and_publish_qk_partials(self, gm_qk_exchange, block_idx, valid_rows, buffer_parity: int):
        if self.subblock_idx == 0:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_EVENT_ID)
        else:
            vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_SUBBLOCK1_EVENT_ID)
        rows = self.local_valid(valid_rows)
        self._fill_bf16_invalid_rows(self.ub_q[buffer_parity], valid_rows=rows, cols=128, value=0.0)
        self._fill_bf16_invalid_rows(self.ub_k[buffer_parity], valid_rows=rows, cols=128, value=0.0)



    def issue_peer_qk_partials(self, gm_qk_exchange, block_idx):
        self.pair_exchange = gm_qk_exchange
        self.pair_block = block_idx


    @jit
    def finish_qk_partial_exchange(self, buffer_parity: int):
        return (self.ub_k[buffer_parity], self.ub_q[buffer_parity])


    @jit
    def issue_raw_gate(self, gm_g, gm_A_log, gm_dt_bias, batch_idx, head_idx, chunk_idx, valid_rows):
        rows = self.local_valid(valid_rows)
        gate = tile_slice(gm_g[batch_idx, head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        if rows > 0:
            mem_copy(self.ub_g_raw, _valid_rows_view(gate, rows, 128))
        mem_copy(self.ub_dt_bias, gm_dt_bias[head_idx, None].flatten())
        mem_copy(self.ub_alpha, tile_slice(gm_A_log, (1,), (head_idx,)))
        vec_sync_notify(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)


    @jit
    def activate_issued_gate(self, lower_bound, valid_rows, buffer_parity: int):
        vec_sync_wait(PIPE.MTE2, PIPE.V, GATE_MTE2_TO_V_EVENT_ID)
        outgoing = self.ub_qk_exchange.flatten()[0:384,].reshape((3, 128))
        incoming = self.ub_qk_exchange.flatten()[384:768,].reshape((3, 128))
        cs = self.ub_cs_snapshot[buffer_parity]
        rows = self.local_valid(valid_rows)
        activate_gate(self.ub_g_raw, self.ub_dt_bias, self.ub_alpha, lower_bound, rows, cs, outgoing)
        if self.scale_value >= -0.125 and self.scale_value <= 0.125:
            # Full32 coordinates need only total and center, two full-D rows.
            begin_exchange_gate(self.pair_exchange, self.pair_block, self.subblock_idx, outgoing[0:2, 0:128], incoming[0:2, 0:128], QK_V_TO_MTE3_EVENT_ID, QK_MTE2_TO_V_EVENT_ID)
        else:
            begin_exchange_gate(self.pair_exchange, self.pair_block, self.subblock_idx, outgoing, incoming, QK_V_TO_MTE3_EVENT_ID, QK_MTE2_TO_V_EVENT_ID)
        # The parity raw-K snapshot is dead until prepare_normalized_chunk_inputs
        # replaces its complete32x128 payload. Borrow its first256 bytes for norms.
        # This distinct root avoids the gate handoff root's MTE2 -> Vector lock.
        norm_scratch = reinterpret(self.ub_raw_k[buffer_parity], dtype=dtypes.float32, layout=make_layout((64,)), data_format="nd")
        if rows > 0:
            normalize_rows(self.ub_q[buffer_parity], self.ub_k[buffer_parity], norm_scratch)
        finish_exchange_gate(QK_MTE2_TO_V_EVENT_ID)
        snapshot_gate_boundaries(outgoing, incoming, self.pair_refs, self.pair_totals[buffer_parity], self.pair_offsets[buffer_parity], self.subblock_idx, self.scale_value < -0.125 or self.scale_value > 0.125)
        return cs


    @jit
    def _fill_bf16_invalid_rows(self, ub_tile, *, valid_rows, cols: int, value: float):
        with vf(mode="simd"):
            mask, _ = update_mask(cols, elem_bits=16)
            fill = vdups(value, dtypes.bfloat16, mask=mask)
            for row in dsl_range(valid_rows, 32, 1, unroll=2):
                vstore(ub_tile, row * cols, fill, mask)
            vmem_bar("vst_vld")


    @jit
    def issue_beta_weighted_v(self, gm_V, batch_idx, head_idx, chunk_idx, valid_rows):
        rows = self.local_valid(valid_rows)
        tile = tile_slice(gm_V[batch_idx, head_idx, None, None], (32, 128), (chunk_idx * 2 + self.subblock_idx, 0))
        if rows > 0:
            mem_copy(self.ub_v_raw, _valid_rows_view(tile, rows, 128))
        vec_sync_notify(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)


    @jit
    def prepare_normalized_chunk_inputs(self, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity: int):
        mem_copy(self.ub_raw_k[buffer_parity], normalized_k_dhalf[0:32, 0:128])
        if self.subblock_idx == 0:
            self._q_decay_known_owner(normalized_q_dhalf, gate_cumsum_dhalf, 0)
        else:
            self._q_decay_known_owner(normalized_q_dhalf, gate_cumsum_dhalf, 1)
        return (self.ub_cast_bf16, gate_cumsum_dhalf, normalized_k_dhalf, normalized_q_dhalf)


    @jit
    def finish_mqk(self, gm_Mqk_scratch, block_idx, subblock_base: int, buffer_parity: int):
        tile = self.scratch_half_tile(gm_Mqk_scratch, block_idx, CHUNK_SIZE)
        self._store_masked_mqk_to_bf16_gm(tile, buffer_parity)
        return self.pair_totals[buffer_parity]


    @jit
    def store_restored_state_inputs(self, gm_K_restored_scratch, gm_gamma_C_scratch, block_idx, gamma_c_slot, buffer_parity: int):
        raw_k = self.ub_raw_k[buffer_parity]
        cumsum = self.ub_cs_snapshot[buffer_parity]
        gate_offset = self.pair_offsets[buffer_parity]
        if self.subblock_idx == 0:
            self._restore_known_owner(raw_k, cumsum, gate_offset, gamma_c_slot, 0)
        else:
            self._restore_known_owner(raw_k, cumsum, gate_offset, gamma_c_slot, 1)
        mem_copy(self.scratch_dhalf_tile(gm_K_restored_scratch, block_idx), self.ub_cast_bf16)
        gamma_dst = tile_slice(gm_gamma_C_scratch, (64, 1), (block_idx * 2 + self.subblock_idx, 0))
        mem_copy(gamma_dst.view(1, 64), self.ub_gamma_c)


    @jit
    def _finish_beta_weighted_c3_operands(self, v_slot, beta_slot, raw_k_snapshot, gate_cumsum_snapshot, valid_rows, gate_offset):
        if self.subblock_idx == 0:
            self._k_beta_known_owner(beta_slot, raw_k_snapshot, gate_cumsum_snapshot, gate_offset, 0)
        else:
            self._k_beta_known_owner(beta_slot, raw_k_snapshot, gate_cumsum_snapshot, gate_offset, 1)
        nd2nz_tile(self.ub_bf16_nz.next_write(), self.ub_cast_bf16)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_K_decayed_beta_for_W, self.ub_bf16_nz.next_read())
        vec_sync_wait(PIPE.MTE2, PIPE.V, MTE2_TO_V_V_STAGING_EVENT_ID)
        self._fill_bf16_invalid_rows(v_slot, valid_rows=self.local_valid(valid_rows), cols=128, value=0.0)
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            for row in dsl_range(0, 32, 1, unroll=2):
                beta = vload_broadcast(beta_slot, self.subblock_idx * 32 + row)
                for d in range_constexpr(2):
                    off = row * 128 + d * 64
                    value = vcast(vload_unpack(v_slot, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    vstore_pack(self.ub_cast_bf16, off, vcast(vmul(value, beta, mask=mask), dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
        nd2nz_tile(self.ub_bf16_nz.next_write(), self.ub_cast_bf16)
        self._store_dhalf_nz_ub_to_full_l1(self.l1_v_beta, self.ub_bf16_nz.next_read())


    def _store_dhalf_nz_ub_to_full_l1(self, l1_dst, ub_nz_src):
        mem_copy(l1_dst.partition(dim=0, part_id=self.subblock_idx), ub_nz_src)


    @jit
    def pack_shared_score_panel(self, normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx):
        if self.subblock_idx == 0:
            self.pack_shared_score_panel_known(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx, 0)
        else:
            self.pack_shared_score_panel_known(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, panel_idx, 1)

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
                        gate = vadd(vload(self.ub_qk_exchange, 384 + d * 64), gate, mask=mask)
                    ref = vload(self.pair_refs, owner * 256 + 128 + d * 64)
                    decay = vexp_sub(gate, ref, mask=mask)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, panel_idx, row, d, low)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, panel_idx, row, d, low)
                    if const_expr(owner == 0):
                        front_decay = vexp_sub(vload(self.pair_refs, 128 + d * 64), gate, mask=mask)
                        self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, front_decay, mask=mask), mask), 2, panel_idx, row, d, low)
                    back_decay = vexp_sub(vload(self.pair_refs, 384 + d * 64), gate, mask=mask)
                    self.store_pair_score_fast(cast_and_pack_bf16(vmul(k, back_decay, mask=mask), mask), 3, panel_idx, row, d, low)


    def store_pair_score_fast(self, value, operand, panel, row, d, mask):
        stride = self.ub_pair_score_fast.physical_layout.stride[0]
        vstore_strided(self.ub_pair_score_fast, (operand * 8 + d * 4) * stride + panel * 256 + row * 16, value, mask, block_stride=stride // 16)


    def store_pair_score(self, value, tile, row, d, mask):
        vstore_strided(self.ub_shared_score_nz, (tile * 16 + row) * 16 + d * 4 * self.ub_shared_score_nz.physical_layout.stride[0], value, mask, block_stride=self.ub_shared_score_nz.physical_layout.stride[0] // 16)


    @jit
    def publish_pair_scores(self, destination):
        # Every published row belongs to this AIV; the peer's rows stay untouched.
        mem_copy(destination.partition(dim=0, part_id=self.subblock_idx), self.ub_pair_score_fast)


    @jit
    def pack_per16_score_panel(self, normalized_q, normalized_k, cumsum, panel_idx, destination):
        """Stream one owned16-row panel using bounded per16 references."""
        col_block = self.subblock_idx * 2 + panel_idx
        with vf(mode="simd"):
            mask, _ = update_mask(64, elem_bits=32)
            low, _ = update_mask(64, elem_bits=16)
            for row in dsl_range(0, 16, 1, unroll=2):
                for d in range_constexpr(2):
                    off = (panel_idx * 16 + row) * 128 + d * 64
                    q = vcast(vload_unpack(normalized_q, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    k = vcast(vload_unpack(normalized_k, off, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                    gate = vload(cumsum, off)
                    if self.subblock_idx == 1:
                        gate = vadd(vload(self.ub_qk_exchange, 384 + d * 64), gate, mask=mask)
                    ref = vload(self.pair_refs, col_block * 128 + d * 64)
                    decay = vexp_sub(gate, ref, mask=mask)
                    self.store_pair_score(cast_and_pack_bf16(vmul(k, decay, mask=mask), mask), 0, row, d, low)
                    self.store_pair_score(cast_and_pack_bf16(vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask), mask), 1, row, d, low)
                    for row_block in range_constexpr(4):
                        if row_block >= col_block:
                            right_decay = vexp_sub(vload(self.pair_refs, row_block * 128 + d * 64), gate, mask=mask)
                            self.store_pair_score(cast_and_pack_bf16(vmul(k, right_decay, mask=mask), mask), 2 + row_block, row, d, low)
        for kind in range_constexpr(2):
            dst = tile_slice(destination, (16, 128), (2 * col_block + kind, 0))
            mem_copy(dst, self.ub_shared_score_nz[kind * 16:kind * 16 + 16, 0:128])
        for row_block in range_constexpr(4):
            if row_block >= col_block:
                dst = tile_slice(destination, (16, 128), (8 + row_block * (row_block + 1) // 2 + col_block, 0))
                mem_copy(dst, self.ub_shared_score_nz[(2 + row_block) * 16:(3 + row_block) * 16, 0:128])


    @jit
    def prepare_beta_weighted_c3_operands(self, beta_slot, buffer_parity: int, valid_rows):
        self._finish_beta_weighted_c3_operands(self.ub_v_raw, beta_slot, self.ub_raw_k[buffer_parity], self.ub_cs_snapshot[buffer_parity], valid_rows, self.pair_offsets[buffer_parity])


    @jit
    def _q_decay_known_owner(self, normalized_q_dhalf, gate_cumsum_dhalf, owner):
        self._q_decay_known_owner_to(normalized_q_dhalf, gate_cumsum_dhalf, owner, self.ub_cast_bf16)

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
                        gate = vadd(vload(self.ub_qk_exchange, 384 + d * 64), gate, mask=mask)
                    decay = vexp(gate, mask=mask)
                    value = vmuls(vmul(q, decay, mask=mask), self.scale_value, mask=mask)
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
                    vstore_pack(self.ub_cast_bf16, off, vcast(vmul(k, decay, mask=mask), dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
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
                    vstore_pack(self.ub_cast_bf16, off, vcast(value, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)



@jit
def _run_stage1_body(
    tail_group,
    tail_rows,
    gm_K,
    gm_V,
    gm_Q,
    gm_beta_brc,
    gm_g,
    gm_qk_exchange,
    gm_A_log,
    gm_dt_bias,
    gm_q_decayed,
    gm_Mqk,
    gm_k_restored,
    gm_gamma,
    gm_U_pre,
    gm_w,
    gm_identity16,
    workspace_task_base: int,
    batch: int,
    head_count: int,
    chunks_total: int,
    seq_len: int,
    head_base: int,
    group_start: int,
    group_count: int,
    eff_group: int,
    active_core_num: int,
    task_start: int,
    task_end: int,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
):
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
        stage1_matmul = StageOneMatmul()
        stage1_matmul.score_scale = scale_value
        vector = vector_type(scale_value=scale_value, subblock_idx=subblock_idx)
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
            current_batch_index, current_value_head_index = idx2crd(
                current_global_head_index, [batch_count, value_head_count]
            )
            current_query_key_head_index = current_value_head_index // heads_per_key_head
            current_valid_rows = CHUNK_SIZE
            if tail_group:
                if current_group_chunk_index + 1 == group_count:
                    current_valid_rows = tail_rows
            buffer_parity = local_task_index % 2
            vector.issue_raw_gate(
                gm_g,
                gm_A_log,
                gm_dt_bias,
                current_batch_index,
                current_value_head_index,
                current_chunk_index,
                current_valid_rows,
            )
            if not qk_halves_prefetched:
                vector.issue_qk_local_halves(
                    gm_Q,
                    gm_K,
                    current_batch_index,
                    current_query_key_head_index,
                    current_chunk_index,
                    current_valid_rows,
                    buffer_parity,
                )
            else:
                vector.notify_qk_local_halves_ready()
            if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
                delayed_task_slot = (pipeline_tick - 1) % 2
                delayed_task_index = task_indices[delayed_task_slot]
                local_head_index = delayed_task_index // group_count
                group_chunk_index = delayed_task_index - local_head_index * group_count
                chunk_index = group_start + group_chunk_index
                global_head_index = head_base + local_head_index
                batch_index, value_head_index = idx2crd(global_head_index, [batch_count, value_head_count])
                buffer_parity = delayed_task_index % 2
                delayed_valid_rows = task_valid_row_counts[delayed_task_slot]
                vector.apply_beta_and_finish_t_for_neumann(
                    vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity
                )
                vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
                stage1_matmul.compute_pair_inverse(vector, identity, delayed_task_index - task_start)
            vector.issue_beta_weighted_v(
                gm_V, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows
            )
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
            vector.finish_and_publish_qk_partials(gm_qk_exchange, block_idx, current_valid_rows, buffer_parity)
            vector.issue_peer_qk_partials(gm_qk_exchange, block_idx)
            gate_cumsum_dhalf = vector.activate_issued_gate(lower_bound, current_valid_rows, buffer_parity)
            normalized_k_dhalf, normalized_q_dhalf = vector.finish_qk_partial_exchange(buffer_parity)
            vector.issue_raw_beta(gm_beta_brc, batch_index, value_head_index, chunk_index, current_valid_rows)
            decayed_q_dhalf, gate_cumsum_dhalf, normalized_k_dhalf, normalized_q_dhalf = (
                vector.prepare_normalized_chunk_inputs(
                    normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity
                )
            )
            vector.store_q_decayed_scratch(gm_q_decayed, workspace_task_index, decayed_q_dhalf)
            if local_task_index + 1 < task_end:
                next_local_task_index = local_task_index + 1
                next_local_head_index = next_local_task_index // group_count
                next_group_chunk_index = next_local_task_index - next_local_head_index * group_count
                next_chunk_index = group_start + next_group_chunk_index
                next_global_head_index = head_base + next_local_head_index
                next_batch_index, next_value_head_index = idx2crd(
                    next_global_head_index, [batch_count, value_head_count]
                )
                next_query_key_head_index = next_value_head_index // heads_per_key_head
                next_valid_rows = CHUNK_SIZE
                if tail_group:
                    if next_group_chunk_index + 1 == group_count:
                        next_valid_rows = tail_rows
                next_buffer_parity = next_local_task_index % 2
                vector.prefetch_qk_local_halves(
                    gm_Q,
                    gm_K,
                    next_batch_index,
                    next_query_key_head_index,
                    next_chunk_index,
                    next_valid_rows,
                    next_buffer_parity,
                )
                qk_halves_prefetched = True
            else:
                qk_halves_prefetched = False
            vector.activate_issued_beta(current_valid_rows)
            stage1_matmul.compute_shared_per_d_scores(
                vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, local_task_index - task_start, buffer_parity
            )
            stage1_matmul.finish_per_d_kkt(vector.ub_kkt)
            stage1_matmul.finish_per_d_mqk(vector.ub_mqk)
            issued_task_count = issued_task_count + 1
            if pipeline_tick >= 1 and pipeline_tick - 1 < issued_task_count:
                delayed_task_slot = (pipeline_tick - 1) % 2
                delayed_task_index = task_indices[delayed_task_slot]
                local_head_index = delayed_task_index // group_count
                group_chunk_index = delayed_task_index - local_head_index * group_count
                workspace_task_index = (
                    (head_base + local_head_index) * eff_group + group_chunk_index + workspace_task_base
                )
                buffer_parity = delayed_task_index % 2
                log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
                vector.store_restored_state_inputs(
                    gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity
                )
                stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(
                    gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W
                )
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
            vector.apply_beta_and_finish_t_for_neumann(
                vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity
            )
            vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
            stage1_matmul.compute_pair_inverse(vector, identity, delayed_task_index - task_start)
            log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
            vector.store_restored_state_inputs(
                gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity
            )
            stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(
                gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W
            )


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
                dtypes.bfloat16,
                make_layout((dv_base, CHUNK_SIZE)),
                depth=1,
            ).next_write()
            self.l0a_mqk = RingBuffer(
                MemLoc.L0A,
                dtypes.bfloat16,
                make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                depth=1,
            ).next_write()
            self.l0a_seed_identity = RingBuffer(
                MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1,
            ).next_write()
            self.l0b_u = RingBuffer(
                MemLoc.L0B,
                dtypes.bfloat16,
                make_layout((dv_base, CHUNK_SIZE)),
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
                dtypes.bfloat16,
                make_layout((SUPPORTED_HEAD_DIM, CHUNK_SIZE)),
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
            self.l0a_kr_t = reinterpret(shared.l0a_kr_t, layout=make_layout((dv_base, CHUNK_SIZE)), data_format="nz")
            self.l0a_mqk = shared.l0a_mqk
            self.l0a_seed_identity = shared.l0a_seed_identity
            self.l0b_u = reinterpret(shared.l0b_u, layout=make_layout((dv_base, CHUNK_SIZE)), data_format="nz")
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

    def load_seed_identity(self, identity_seed):
        mem_copy(self.l0a_seed_identity, identity_seed)

    def seed_u_pre_fp32(self, u_pre_l1):
        # U_pre is already BF16 in the Stage1 workspace; no new checkpoint.
        mem_copy(self.l0b_u, u_pre_l1.next_read().permute(1, 0))
        matmul(self.l0c_u[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_seed_identity, self.l0b_u, init=True)


    def accumulate_w_state_seed(self, w_l1):
        mem_copy(self.l0a_chunk.next_write(), w_l1.next_read())
        matmul(self.l0c_u[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_chunk.next_read(), self.l0b_state, init=False)


    def publish_seeded_u(self, u_l1):
        mem_copy(u_l1.next_write(), self.l0c_u[0:CHUNK_SIZE, 0:self.dv_base])


    def compute_q_state(self, q_decayed_l1):
        mem_copy(self.l0a_chunk.next_write(), q_decayed_l1.next_read())
        matmul(
            self.l0c_o[0:CHUNK_SIZE, 0:self.dv_base], self.l0a_chunk.next_read(),
            self.l0b_state, init=True,
        )

    @jit
    def load_k_restored_operand(self, k_restored_l1, valid_rows):
        source = k_restored_l1.next_read()
        mem_copy(self.l0b_kr, (source).permute(1, 0))

    @jit
    def load_mqk_operand(self, mqk_l1, valid_rows):
        source = mqk_l1.next_read()
        mem_copy(self._mqk_operand(CHUNK_SIZE), source)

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

    def _k_restored_operand(self, valid_rows):
        return self.l0b_kr[0:SUPPORTED_HEAD_DIM, 0:valid_rows]

    def _mqk_operand(self, valid_rows):
        return self.l0a_mqk[0:CHUNK_SIZE, 0:valid_rows]

    def _update_state_tail(self, u_slot, valid_rows):
        source = u_slot[0:CHUNK_SIZE, 0:self.dv_base][
            :CHUNK_SIZE, None
        ]
        operand = self.l0a_kr_t
        write_operand = self.l0a_kr_t
        mem_copy(write_operand, source.permute(1, 0))
        matmul(
            reinterpret(self.l0c_state, layout=make_layout((self.dv_base, SUPPORTED_HEAD_DIM)), data_format="nz"), operand,
            self._k_restored_operand(CHUNK_SIZE), init=True,
        )

    def _accumulate_mqk_u_tail(self, u_slot, valid_rows):
        source = u_slot[0:CHUNK_SIZE, 0:self.dv_base][
            :CHUNK_SIZE, None
        ]
        operand = self.l0b_u
        write_operand = self.l0b_u
        mem_copy(write_operand, source.permute(1, 0))
        matmul(
            self.l0c_o[0:CHUNK_SIZE, 0:self.dv_base], self._mqk_operand(CHUNK_SIZE),
            operand, init=False,
        )


class StageTwoVector:
    def __init__(self, *, u_row_block: int, dv_base: int, shared=None):
        self.dv_base = dv_base
        self.u_row_block = u_row_block
        self.half_dk = D_HALF
        if shared is None:
            self.ub_state_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)))
            self.tmp_state_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.dv_base, self.half_dk)))
            self.tmp_u_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((u_row_block, dv_base)))
            self.state_nd = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.dv_base, self.half_dk)), depth=1).next_write()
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
                dtypes.bfloat16,
                make_layout((u_row_block, dv_base)),
                depth=1,
                physical_layout=make_layout((((dv_base) + 16 - 1) // 16, ((u_row_block) + 15) // 16, 16, 16), stride=((((u_row_block) + 15) // 16) * 256 + 16, 256, 16, 1)),
                data_format="nz",
            ).next_write()
            self.state_in = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)), depth=1).next_write()
            self.state_out = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.dv_base, self.half_dk)), depth=1).next_write()
            self.u_in = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((u_row_block, dv_base)), depth=2)
        else:
            self.ub_state_fp32 = shared.ub_state_fp32
            self.tmp_state_bf16 = shared.tmp_state_bf16.flatten()[0:dv_base * self.half_dk,].reshape((dv_base, self.half_dk))
            self.tmp_u_bf16 = shared.tmp_u_bf16.flatten()[0:u_row_block * dv_base,].reshape((u_row_block, dv_base))
            self.state_nd = shared.state_nd.flatten()[0:dv_base * self.half_dk,].reshape((dv_base, self.half_dk))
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
        u_l1_rows = tile_slice(u_l1.next_write(), (self.u_row_block, self.dv_base), (subblock_idx, 0))
        u_in_read = self.u_in.next_read().flatten()[0:self.u_row_block * self.dv_base,].reshape((self.u_row_block, self.dv_base))
        delta = tmp_u_delta
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for base in range(0, self.u_row_block * self.dv_base, 2 * VL):
                u_raw_pre = vload_unpack(u_in_read, base, unpack_mode=UnpackMode.B16_TO_B32)
                u_raw_post = vload_unpack(u_in_read, base + VL, unpack_mode=UnpackMode.B16_TO_B32)
                u_fp32_pre = vcast(u_raw_pre, dtypes.float32, mask=mask)
                u_fp32_post = vcast(u_raw_post, dtypes.float32, mask=mask)
                delta_pre = vload(delta, base)
                delta_post = vload(delta, base + VL)
                u_next_pre = vadd(u_fp32_pre, delta_pre, mask=mask)
                u_next_post = vadd(u_fp32_post, delta_post, mask=mask)
                u_bf16_pre = vcast(u_next_pre, dtypes.bfloat16, mask=mask)
                u_bf16_post = vcast(u_next_post, dtypes.bfloat16, mask=mask)
                vstore_pack(self.tmp_u_bf16, base, u_bf16_pre, mask, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.tmp_u_bf16, base + VL, u_bf16_post, mask, pack_mode=PackMode.B32_TO_B16)
        u_nz_slot = self.u_nz[0:self.u_row_block, 0:self.dv_base]
        nd2nz_tile(u_nz_slot, self.tmp_u_bf16)
        u_nz_read = self.u_nz[0:self.u_row_block, 0:self.dv_base]
        mem_copy(u_l1_rows, u_nz_read)

    @jit
    def finish_u_delta_direct_nz(self, u_l1, tmp_u_delta, subblock_idx):
        u_l1_rows = tile_slice(u_l1.next_write(), (self.u_row_block, self.dv_base), (subblock_idx, 0))
        u_in = self.u_in.next_read().flatten()[0:self.u_row_block * self.dv_base,].reshape((self.u_row_block, self.dv_base))
        nz = self.u_nz[0:self.u_row_block, 0:self.dv_base]
        nz_stride = nz.physical_layout.stride[0]
        with vf(mode="simd"):
            for col_block in range_constexpr((self.dv_base + VL - 1) // VL):
                cols = self.dv_base - col_block * VL
                if const_expr(cols > VL):
                    cols = VL
                lane_mask, _ = update_mask(cols, elem_bits=32)
                store_mask, _ = update_mask(cols, elem_bits=16)
                for row in dsl_range(0, self.u_row_block, 1, unroll=4):
                    offset = row * self.dv_base + col_block * VL
                    raw = vload_unpack(u_in, offset, unpack_mode=UnpackMode.B16_TO_B32)
                    value = vcast(raw, dtypes.float32, mask=lane_mask)
                    delta = vload(tmp_u_delta, offset)
                    next_u = vadd(value, delta, mask=lane_mask)
                    packed = cast_and_pack_bf16(next_u, lane_mask)
                    nz_offset = row * 16 + col_block * (VL // 16) * nz_stride
                    vstore_strided(nz, nz_offset, packed, store_mask, block_stride=nz_stride // 16)
        mem_copy(u_l1_rows, nz)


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
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.mqk_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2)
        self.state_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.u_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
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


class _StageTwoSeedResources:
    """Whole-matrix U buffers with pure Cube writers; I64 has one Vec producer."""

    def __init__(self, *, dv_base: int):
        self.u_pre_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, dv_base)), depth=2)
        self.u_seed_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, dv_base)), depth=2)
        self.identity_ub = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE // 2, CHUNK_SIZE)),
            physical_layout=make_layout((4, 2, 16, 16), stride=(528, 256, 16, 1)), data_format="nz",
        )

    @jit
    def produce_seed_identity(self, identity_l1, subblock_idx):
        with vf(mode="simd"):
            mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
            low, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            columns = varange(0, dtypes.uint32)
            one = vdups(1.0, dtypes.float32, mask=mask)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for row in dsl_range(0, CHUNK_SIZE // 2, 1, unroll=4):
                diagonal = veq(columns, vdups(subblock_idx * (CHUNK_SIZE // 2) + row, dtypes.uint32), mask=mask)
                value = vselect_raw(one, zero, cond_mask=diagonal)
                packed = cast_and_pack_bf16(value, mask)
                vstore_strided(self.identity_ub, row * 16, packed, low, block_stride=33)
        target = identity_l1.next_write()[0:CHUNK_SIZE, 0:CHUNK_SIZE].partition(dim=0, part_id=subblock_idx)
        mem_copy(target, self.identity_ub)

    def load_u_pre(self, gm_tile):
        mem_copy(self.u_pre_l1.next_write(), gm_tile)



@jit
def _run_stage2_seed_body(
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
    direct_u_nz: bool = False,
    early_u_delta: bool = False,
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
    seed_resources = _StageTwoSeedResources(dv_base=dv_base)
    u_l1 = seed_resources.u_seed_l1
    s2_matmul = StageTwoMatmul(dv_base=dv_base, shared=resources.matmul)
    gamma_ub = resources.gamma_ub
    tmp_delta = resources.tmp_delta.flatten()[0:dv_base * half_dk,].reshape((dv_base, half_dk))
    s2_vector = StageTwoVector(u_row_block=u_row_block, dv_base=dv_base, shared=resources.vector)
    if block_idx < logical_core_num and item_start < item_end:
        # Reuse the old Vec-owned U handoff for a read-only I64 packet.
        # The seed path never writes U through this root; Ufinal is Cube-owned.
        seed_resources.produce_seed_identity(resources.u_l1, subblock_idx)
        identity_seed = resources.u_l1.next_read()[0:CHUNK_SIZE, 0:CHUNK_SIZE]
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
            seed_resources.load_u_pre(first_u_tile)
            if item == item_start:
                s2_matmul.load_seed_identity(identity_seed)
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
                    seed_resources.load_u_pre(next_u_tile)
                    next_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (next_linear, 0))
                    s2_matmul.load_k_restored(k_restored_l1, next_k_restored_chunk)
                    s2_matmul.load_mqk(mqk_l1, next_mqk_tile)
                if const_expr(dv_base == 128):
                    s2_matmul.seed_u_pre_fp32(seed_resources.u_pre_l1)
                    s2_matmul.load_state(state_l1)
                else:
                    s2_matmul.load_state(state_l1)
                    s2_matmul.seed_u_pre_fp32(seed_resources.u_pre_l1)
                s2_matmul.accumulate_w_state_seed(w_l1)
                s2_matmul.publish_seeded_u(u_l1)
                s2_matmul.compute_q_state(q_l1)
                s2_matmul.load_k_restored_operand(k_restored_l1, valid_rows)
                s2_matmul.load_mqk_operand(mqk_l1, valid_rows)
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
    direct_u_nz: bool = False,
    early_u_delta: bool = False,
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
                if early_u_delta:
                    s2_matmul.store_u_delta(tmp_u_delta)
                s2_matmul.compute_q_state(q_l1)
                s2_matmul.load_k_restored_operand(k_restored_l1, valid_rows)
                s2_matmul.load_mqk_operand(mqk_l1, valid_rows)
                if not early_u_delta:
                    s2_matmul.store_u_delta(tmp_u_delta)
                if direct_u_nz and dv_base == 64:
                    s2_vector.finish_u_delta_direct_nz(u_l1, tmp_u_delta, subblock_idx)
                else:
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
QK_PUBLISH_FLAG_ID = 10
QK_CONSUME_FLAG_ID = 11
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


def _device_block_num(ref: Optional[torch.Tensor] = None) -> int:
    """Use the shared stream quota while retaining this direct entry's launch hook."""
    from .flash_kda_dev import _device_block_num as device_block_num
    return device_block_num(ref)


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
        if const_expr(dv_base >= 64):
            if seq_len % CHUNK_SIZE == 0:
                _run_stage2_seed_body(
                    gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk,
                    workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads,
                    chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group,
                    eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end,
                    resources=resources, state_batch=logical_batch,
                )
            else:
                _run_stage2_body(
                    gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk,
                    workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads,
                    chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group,
                    eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end,
                    resources=resources, state_batch=logical_batch,
                )
        else:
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
def _warped_pair_finish():
    # Local pair only: never issue a mode-0 all-core barrier inside either team.
    cube_sync_all()
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, 2, mode=2)
    cube_sync_block_wait(PIPE.S, 2, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, 3, mode=2)
    vec_sync_block_wait(PIPE.S, 3, mode=2)





@jit
def _run_staged_serial(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if (
        gm_metadata[HEADER_MAGIC] == MAGIC
        and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
        and (metadata_status == STATUS_OK)
        and (metadata_core_num == block_num)
        and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED)
    ):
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
                _run_stage1_body(
                    tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed,
                    gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads,
                    chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num,
                    task_start, task_end, scale_value, lower_bound, vector_type=vector_type,
                )
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic(
                gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata,
                dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num,
                batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base,
                token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base,
                chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
                stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
                stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num,
            )
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()






@jit
def run_staged_flash_kda(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)




# Tail-aware stage-two scheduling.
@jit
def _full_stage2_chunks(seq_len, group_start, group_count):
    full_count = group_count
    if seq_len % CHUNK_SIZE != 0:
        if group_start + group_count == (seq_len + CHUNK_SIZE - 1) // CHUNK_SIZE:
            full_count = full_count - 1
    return full_count


@jit
def _run_stage2_prefill_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, *, workspace_task_base: int, dv_base: int, head_base: int, head_count: int, chunks_total: int, seq_len: int, group_start: int, group_count: int, eff_group: int, logical_core_num: int, item_start: int, item_end: int, resources, state_batch, direct_u_nz: bool=False, early_u_delta: bool=False, seed_resources):
    full_count = _full_stage2_chunks(seq_len, group_start, group_count)
    if full_count > 0:
        _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, workspace_task_base=workspace_task_base, dv_base=dv_base, head_base=head_base, head_count=head_count, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=full_count, eff_group=eff_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=state_batch, direct_u_nz=direct_u_nz, early_u_delta=early_u_delta, seed_resources=seed_resources)
    if full_count < group_count:
        if full_count > 0:
            _warped_pair_finish()
        _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, workspace_task_base=workspace_task_base + full_count, dv_base=dv_base, head_base=head_base, head_count=head_count, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start + full_count, group_count=group_count - full_count, eff_group=eff_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=state_batch, direct_u_nz=direct_u_nz, early_u_delta=early_u_delta)


@jit
def _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, *, workspace_task_base: int, dv_base: int, head_base: int, head_count: int, chunks_total: int, seq_len: int, group_start: int, group_count: int, eff_group: int, logical_core_num: int, item_start: int, item_end: int, resources, state_batch, direct_u_nz: bool=False, early_u_delta: bool=False, seed_resources):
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
    u_l1 = seed_resources.u_seed_l1
    s2_matmul = StageTwoMatmul(dv_base=dv_base, shared=resources.matmul)
    gamma_ub = resources.gamma_ub
    tmp_delta = resources.tmp_delta.flatten()[0:dv_base * half_dk,].reshape((dv_base, half_dk))
    s2_vector = StageTwoVector(u_row_block=u_row_block, dv_base=dv_base, shared=resources.vector)
    if block_idx < logical_core_num and item_start < item_end:
        seed_resources.produce_seed_identity(resources.u_l1, subblock_idx)
        identity_seed = resources.u_l1.next_read()[0:CHUNK_SIZE, 0:CHUNK_SIZE]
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
            seed_resources.load_u_pre(first_u_tile)
            if item == item_start:
                s2_matmul.load_seed_identity(identity_seed)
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
                    seed_resources.load_u_pre(next_u_tile)
                    next_k_restored_chunk = tile_slice(gm_k_restored, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (next_linear, 0))
                    next_mqk_tile = tile_slice(gm_Mqk, (CHUNK_SIZE, CHUNK_SIZE), (next_linear, 0))
                    s2_matmul.load_k_restored(k_restored_l1, next_k_restored_chunk)
                    s2_matmul.load_mqk(mqk_l1, next_mqk_tile)
                s2_matmul.load_state(state_l1)
                s2_matmul.seed_u_pre_fp32(seed_resources.u_pre_l1)
                s2_matmul.accumulate_w_state_seed(w_l1)
                s2_matmul.publish_seeded_u(u_l1)
                s2_matmul.compute_q_state(q_l1)
                s2_matmul.load_k_restored_operand(k_restored_l1, valid_rows)
                s2_matmul.load_mqk_operand(mqk_l1, valid_rows)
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


@jit
def _run_stage2_round_tail(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata, *, dv_base: int, value_heads, active_batch_num, batch_idx_base, storage_batch_idx_base, token_start_base, valid_seq_len_base, chunk_start_base, chunk_num_base, stage1_task_prefix_base, stage2_task_prefix_base, stage2_core_start, stage2_core_end, logical_core_num, resources):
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
        if const_expr(dv_base >= 64):
            seed_resources = _StageTwoSeedResources(dv_base=dv_base)
            if seq_len % CHUNK_SIZE == 0:
                _run_stage2_seed_shared_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch, seed_resources=seed_resources)
            elif seq_len >= 2048:
                _run_stage2_prefill_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch, seed_resources=seed_resources)
            else:
                _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch)
        else:
            _run_stage2_body(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, o, gm_state_in, gm_state_out, gm_mqk, workspace_task_base=workspace_slot_start, dv_base=dv_base, head_base=0, head_count=value_heads, chunks_total=chunks_total, seq_len=seq_len, group_start=group_start, group_count=chunk_num_per_group, eff_group=chunk_num_per_group, logical_core_num=logical_core_num, item_start=item_start, item_end=item_end, resources=resources, state_batch=logical_batch)


@jit
def _run_stage2_dynamic_tail(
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
        _run_stage2_round_tail(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=128, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 2:
        _run_stage2_round_tail(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=64, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    elif dv_splits_num == 4:
        _run_stage2_round_tail(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=32, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )
    else:
        _run_stage2_round_tail(
            gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_u, gm_o, gm_state_in, gm_state_out, gm_mqk, gm_metadata,
            dv_base=16, value_heads=value_heads, active_batch_num=active_batch_num, batch_idx_base=batch_idx_base,
            storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base,
            valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
            stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
            stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=logical_core_num,
            resources=resources,
        )


@jit
def _run_staged_serial_tail(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
):
    block_idx = get_block_idx()
    block_num = get_block_num()
    metadata_status = gm_metadata[HEADER_STATUS]
    metadata_core_num = gm_metadata[HEADER_CORE_NUM]
    if (
        gm_metadata[HEADER_MAGIC] == MAGIC
        and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
        and (metadata_status == STATUS_OK)
        and (metadata_core_num == block_num)
        and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED)
    ):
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
                _run_stage1_body(
                    tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed,
                    gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads,
                    chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num,
                    task_start, task_end, scale_value, lower_bound, vector_type=vector_type,
                )
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic_tail(
                gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata,
                dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num,
                batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base,
                token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base,
                chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base,
                stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base,
                stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num,
            )
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()


@jit
def run_staged_flash_kda_tail(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_k_restored: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_w: Tensor,
    gm_Mqk: Tensor,
    gm_U: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    *,
    vector_type=StageOneVector,
):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_tail(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)


# Pipeline1 stage-one implementation and scheduling.
def _init_pipeline1_legacy(self, *, scale_value, subblock_idx):
    self.scale_value = scale_value
    self.subblock_idx = subblock_idx
    self.ub_q = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_qk_exchange = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)))
    self.ub_diag_inv_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout((4, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz').next_write()
    self.ub_inverse_input_full = Buffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)))
    self.ub_inverse_prefix = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 32)))
    self.ub_inverse_indices = reinterpret(self.ub_inverse_prefix, layout=make_layout((2, 32)), offset=11 * 32 * 4, dtype=dtypes.uint32)
    self.ub_g_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    self.ub_alpha = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1).next_write()
    self.ub_beta_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, 1)), depth=1).next_write()
    self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)))
    self.ub_v_raw = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_gamma_c = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, D_HALF)), depth=1).next_write()
    self.ub_cs_snapshot = [Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_mqk = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((32, 64)), depth=2)
    self.ub_bf16_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 128)), depth=2, physical_layout=make_layout((8, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz')
    self.ub_cast_bf16 = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF)), depth=1).next_write()
    self.ub_mqk_bf16 = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
    self.ub_raw_k = [Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))) for _ in range(2)]
    self.ub_kkt = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1).next_write()
    self.ub_kkt_nz = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((HALF_CHUNK_SIZE, CHUNK_SIZE)), depth=1, physical_layout=make_layout(((CHUNK_SIZE + 16 - 1) // 16, (HALF_CHUNK_SIZE + 15) // 16, 16, 16), stride=((HALF_CHUNK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz').next_write()
    self.ub_per_d_nd = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, D_HALF)), depth=2)
    self.ub_per_d_nz = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, D_HALF)), depth=2, physical_layout=make_layout(((D_HALF + 16 - 1) // 16, (NEUMANN_BLOCK_SIZE + 15) // 16, 16, 16), stride=((NEUMANN_BLOCK_SIZE + 15) // 16 * 256 + 16, 256, 16, 1)), data_format='nz')
    self.l1_per_d_operand = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)), depth=2)
    self.beta_packet = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((64, 256)), depth=1).next_write()
    self.l1_K_decayed_beta_for_W = self.beta_packet[0:64, 0:128]
    self.l1_v_beta = self.beta_packet[0:64, 128:256]
    self.ub_pair_score_fast = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((32, 512)), physical_layout=make_layout((32, 2, 16, 16), stride=(528, 256, 16, 1)), data_format='nz')
    self.ub_shared_score_nz = reinterpret(self.ub_pair_score_fast, layout=make_layout((128, 128)), data_format='nz', physical_layout=make_layout((8, 8, 16, 16), stride=(2064, 256, 16, 1)))


class StageOneMatmulPipeline1(StageOneMatmul):
    """Original P1 inverse composition and early score publication."""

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
    def compute_pair_inverse(self, vector, identity, inverse_index):
        vector.compute_diagonal_inverse16(self, inverse_index)
        self.compute_pair_inverse_from_ready(identity)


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
        self.score_scale = vector.scale_value
        destination = self.l1_score_ring.next_write()
        fast_destination = reinterpret(destination, layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0)
        vector.pack_shared_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1)
        vector.publish_pair_scores(fast_destination)
        source = reinterpret(self.l1_score_ring.next_read(), layout=make_layout((64, 512)), data_format='nz', physical_layout=make_layout((32, 4, 16, 16)))
        return source


    @jit
    def compute_per16_scores(self, vector, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, inverse_index, buffer_parity):
        self.score_scale = vector.scale_value
        destination = self.l1_score_ring.next_write()
        vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 0, destination)
        vector.pack_per16_score_panel(normalized_q_dhalf, normalized_k_dhalf, gate_cumsum_dhalf, 1, destination)
        self.l1_shared_score_cache = self.l1_score_ring.next_read()
        self.issue_per16_cached_scores()


class StageOneVectorRow32Pipeline1(StageOneVectorRow32):
    """Owned full-pitch N32 survives current-score FIX through delayed D16."""

    @jit
    def prepare_normalized_chunk_inputs(self, normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity: int):
        mem_copy(self.ub_raw_k[buffer_parity], normalized_k_dhalf[0:32, 0:128])
        # The previous K snapshot is dead after delayed restore. Its next use
        # is next-tick norm scratch, allowing the Q GM read to finish first.
        output = self.ub_raw_k[1 - buffer_parity]
        if self.subblock_idx == 0:
            self._q_decay_known_owner_to(normalized_q_dhalf, gate_cumsum_dhalf, 0, output)
        else:
            self._q_decay_known_owner_to(normalized_q_dhalf, gate_cumsum_dhalf, 1, output)
        return (output, gate_cumsum_dhalf, normalized_k_dhalf, normalized_q_dhalf)

    def __init__(self, *, scale_value, subblock_idx):
        _init_pipeline1_legacy(self, scale_value=scale_value, subblock_idx=subblock_idx)
        self.ub_q = [x.reshape((32, 128)) for x in self.ub_q]
        self.ub_k = [x.reshape((32, 128)) for x in self.ub_k]
        self.ub_g_raw = self.ub_g_raw.reshape((32, 128))
        self.ub_v_raw = self.ub_v_raw.reshape((32, 128))
        self.ub_cs_snapshot = [x.reshape((32, 128)) for x in self.ub_cs_snapshot]
        self.ub_raw_k = [x.reshape((32, 128)) for x in self.ub_raw_k]
        self.ub_cast_bf16 = self.ub_cast_bf16.reshape((32, 128))
        self.pair_refs = self.ub_qk_exchange.flatten()[768:1280,].reshape((4, 128))
        self.pair_totals = [self.ub_qk_exchange.flatten()[1280:1408,], self.ub_qk_exchange.flatten()[1408:1536,]]
        self.pair_offsets = [self.ub_qk_exchange.flatten()[1600:1728,], self.ub_qk_exchange.flatten()[1728:1856,]]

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
def _run_stage1_body_pipeline1_fast(tail_group, tail_rows, gm_K, gm_V, gm_Q, gm_beta_brc, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U_pre, gm_w, gm_identity16, workspace_task_base: int, batch: int, head_count: int, chunks_total: int, seq_len: int, head_base: int, group_start: int, group_count: int, eff_group: int, active_core_num: int, task_start: int, task_end: int, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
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
        stage1_matmul = StageOneMatmulPipeline1()
        stage1_matmul.score_scale = scale_value
        vector = vector_type(scale_value=scale_value, subblock_idx=subblock_idx)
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
            vector.issue_raw_gate(gm_g, gm_A_log, gm_dt_bias, current_batch_index, current_value_head_index, current_chunk_index, current_valid_rows)
            if not qk_halves_prefetched:
                vector.issue_qk_local_halves(gm_Q, gm_K, current_batch_index, current_query_key_head_index, current_chunk_index, current_valid_rows, buffer_parity)
            else:
                vector.notify_qk_local_halves_ready()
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
                vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
                vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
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
            vector.finish_and_publish_qk_partials(gm_qk_exchange, block_idx, current_valid_rows, buffer_parity)
            vector.issue_peer_qk_partials(gm_qk_exchange, block_idx)
            gate_cumsum_dhalf = vector.activate_issued_gate(lower_bound, current_valid_rows, buffer_parity)
            normalized_k_dhalf, normalized_q_dhalf = vector.finish_qk_partial_exchange(buffer_parity)
            vector.issue_raw_beta(gm_beta_brc, batch_index, value_head_index, chunk_index, current_valid_rows)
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
            chunk_inputs = vector.prepare_normalized_chunk_inputs(normalized_k_dhalf, normalized_q_dhalf, gate_cumsum_dhalf, buffer_parity)
            vector.store_q_decayed_scratch(gm_q_decayed, workspace_task_index, chunk_inputs[0])
            vector.activate_issued_beta(current_valid_rows)
            stage1_matmul.finish_per_d_kkt(vector.ub_kkt)
            stage1_matmul.finish_per_d_mqk(vector.ub_mqk)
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
            vector.apply_beta_and_finish_t_for_neumann(vector.ub_beta, stage1_matmul.neumann_power_handoff_l1, subblock_idx, buffer_parity)
            vector.prepare_beta_weighted_c3_operands(vector.ub_beta, buffer_parity, delayed_valid_rows)
            stage1_matmul.compute_pair_inverse(vector, identity, delayed_task_index - task_start)
            log_gamma_c_dhalf = vector.finish_mqk(gm_Mqk, workspace_task_index, subblock_idx, buffer_parity)
            vector.store_restored_state_inputs(gm_k_restored, gm_gamma, workspace_task_index, log_gamma_c_dhalf, buffer_parity)
            stage1_matmul.compute_u_pre_and_w_from_resident_inv_beta(gm_U_pre, gm_w, workspace_task_index, vector.l1_v_beta, vector.l1_K_decayed_beta_for_W)


@jit
def _run_staged_serial_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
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
                _run_stage1_body_pipeline1_fast(tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads, chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num, task_start, task_end, scale_value, lower_bound, vector_type=vector_type)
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
def run_staged_pipeline1(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_pipeline1(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)


@jit
def _run_staged_serial_pipeline1_tail(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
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
                _run_stage1_body_pipeline1_fast(tail_group, tail_rows, k, v, q, beta, gate, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_q_decayed, gm_Mqk, gm_k_restored, gm_gamma, gm_U, gm_w, gm_identity16, prefix_start, value_heads, value_heads, chunks_total, seq_len, 0, group_start, chunk_num_per_group, chunk_num_per_group, block_num, task_start, task_end, scale_value, lower_bound, vector_type=vector_type)
            _stage_boundary_reset(STAGE1_BOUNDARY_FLAG_ID)
            stage2_core_range_word = stage2_core_ranges_base + block_idx * 2
            stage2_core_start = gm_metadata[stage2_core_range_word]
            stage2_core_end = gm_metadata[stage2_core_range_word + 1]
            round_dv_splits_num = gm_metadata[dv_splits_num_base]
            _run_stage2_dynamic_tail(gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_U, gm_O, gm_state_in, gm_state_out, gm_Mqk, gm_metadata, dv_splits_num=round_dv_splits_num, value_heads=gm_V.shape[1], active_batch_num=active_batch_num, batch_idx_base=batch_idx_base, storage_batch_idx_base=storage_batch_idx_base, token_start_base=token_start_base, valid_seq_len_base=valid_seq_len_base, chunk_start_base=chunk_start_base, chunk_num_base=chunk_num_base, stage1_task_prefix_base=stage1_task_prefix_base, stage2_task_prefix_base=stage2_task_prefix_base, stage2_core_start=stage2_core_start, stage2_core_end=stage2_core_end, logical_core_num=block_num)
            if global_round_idx + 1 < stage12_round_num:
                _stage_boundary_reset(STAGE2_BOUNDARY_FLAG_ID)
            cube_sync_all()
            vec_sync_all()


@jit
def run_staged_pipeline1_tail(gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float, *, vector_type=StageOneVectorRow32Pipeline1):
    onchip_rewind(reset_sync_id=True)
    _run_staged_serial_pipeline1_tail(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=vector_type)


@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="staged_flash_kda_dev", op_type="FlashKDA_dev",
        inputs=("gm_K", "gm_V", "gm_Q", "gm_beta", "gm_g", "gm_A_log", "gm_dt_bias", "gm_state_in", "gm_metadata",),
        outputs=("gm_O",), inouts=("gm_state_out",),
    ),
)
class staged_flash_kda_kernel:
    def __call__(
        self,
        gm_K: Tensor,
        gm_V: Tensor,
        gm_Q: Tensor,
        gm_beta: Tensor,
        gm_g: Tensor,
        gm_qk_exchange: Tensor,
        gm_A_log: Tensor,
        gm_dt_bias: Tensor,
        gm_k_restored: Tensor,
        gm_gamma: Tensor,
        gm_q_decayed: Tensor,
        gm_w: Tensor,
        gm_Mqk: Tensor,
        gm_U: Tensor,
        gm_O: Tensor,
        gm_state_in: Tensor,
        gm_state_out: Tensor,
        gm_identity16: Tensor,
        gm_metadata: Tensor,
        scale_value: float,
        lower_bound: float,
    ):
        run_staged_flash_kda(
            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value,
            lower_bound,
        )


class StagedFlashKDA:
    """Compiled AICore entry used by :func:`staged_flash_kda`."""

    @host
    def run(
        self,
        K: Tensor,
        V: Tensor,
        Q: Tensor,
        beta: Tensor,
        g: Tensor,
        qk_exchange: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        kr: Tensor,
        gamma: Tensor,
        qd: Tensor,
        w: Tensor,
        mqk: Tensor,
        u: Tensor,
        out: Tensor,
        state_in: Tensor,
        state_out: Tensor,
        identity: Tensor,
        metadata: Tensor,
        scale: float,
        lower_bound: float,
        core_num: int,
    ):
        op = staged_flash_kda_kernel()
        op[core_num](
            K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w, mqk, u, out, state_in, state_out, identity,
            metadata, scale, lower_bound,
        )


@compile_cache
def _compile_flash_kda():
    from .flash_kda_dev import _compile_staged_entry
    return _compile_staged_entry(StagedFlashKDA)


def staged_flash_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    layout_qkv: str,
    metadata: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the direct staged AICore template; see :func:`flash_kda` for arguments."""
    from .flash_kda_dev import _flash_kda_impl
    return _flash_kda_impl(
        q, k, v, g, beta, scale, initial_state, A_log, dt_bias, lower_bound, layout_qkv, metadata,
        internal_template=TEMPLATE_STAGED,
    )


def clear_caches():
    _compile_flash_kda.cache_clear()


@aot.export("dev_staged_flash_kda")
def export_flash_kda():
    _compile_flash_kda()


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_dev_staged_flash_kda", "DEF")
_GRAPH_LIBRARY.define(
    "flash_kda_dev(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, Tensor "
    "initial_state, Tensor a_log, Tensor dt_bias, float lower_bound, str layout_qkv, "
    "Tensor metadata) -> (Tensor, Tensor)",
)


@torch.library.impl(_GRAPH_LIBRARY, "flash_kda_dev", "Meta")
def _flash_kda_meta(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    a_log,
    dt_bias,
    lower_bound,
    layout_qkv,
    metadata,
):
    from .flash_kda_dev import _flash_kda_meta_impl
    return _flash_kda_meta_impl(
        q, k, v, g, beta, scale, initial_state, a_log, dt_bias, lower_bound, layout_qkv, metadata,
    )


@torch.library.impl(_GRAPH_LIBRARY, "flash_kda_dev", "PrivateUse1")
def _flash_kda_privateuse1(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    a_log,
    dt_bias,
    lower_bound,
    layout_qkv,
    metadata,
):
    return staged_flash_kda(q, k, v, g, beta, scale, initial_state, a_log, dt_bias, lower_bound, layout_qkv, metadata)


flash_kda_dev = staged_flash_kda
flash_kda_dev_op = torch.ops.cannbotdsl_dev_staged_flash_kda.flash_kda_dev
flash_kda_op = flash_kda_dev_op
__all__ += ["flash_kda_dev", "flash_kda_dev_op"]
torch._dynamo.substitute_in_graph(staged_flash_kda, can_constant_fold_through=False)(
    lambda *args, **kwargs: flash_kda_op(*args, **kwargs),
)


def cast_and_pack_bf16(value, lane_mask):
    value_bf16 = vcast(value, dtypes.bfloat16, mask=lane_mask)
    packed_value = vpack(vreinterpret_lanes(value_bf16, dtypes.uint32), dtypes.uint16)
    return vreinterpret(packed_value, dtypes.bfloat16)
