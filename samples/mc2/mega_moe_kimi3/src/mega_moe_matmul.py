# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""Matrix-multiplication helpers for MegaMoE."""

from __future__ import annotations

from src.api082_compat import Buffer, Channel, make_copy_engine, matmul, mem_copy, reinterpret

from dataclasses import dataclass
from types import MappingProxyType

from cannbotdsl import TensorSpec, const_expr, dtypes, get_mem_size, host, jit, kernel, range_constexpr, range as dsl_range, vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_id


from cannbotdsl.ops.sync import PIPE, vec_sync_all, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import MemLoc, Tensor, tile_slice
from src.api082_compat import tile_view
from cannbotdsl.types._numeric import Int32, Int64

from src.mega_moe_tiling import MatmulV3Hardware, align_up, ceil_div, platform_hardware

# Format50 packed FP4 weight layout
FORMAT50_CELL_BYTES = 256
FORMAT50_CELL_N = 16  # columns of N per cell
FORMAT50_CELL_K = 32  # elements of K per cell

# FP4 -> FP8 widening for equal-width cube operands; exact because every e2m1 value is representable in e4m3.
LANES_B8 = 256  # uint8 lanes in one 256-byte register
E2M1_BIAS = 1
E4M3_BIAS = 7
_EXP_SHIFT = E4M3_BIAS - E2M1_BIAS  # 6
E4M3_HALF = 0x30  # 2^(6-7) = 0.5, the only e2m1 subnormal magnitude
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
UNBIASED_EXPONENT_SHIFT = 6  # E8M0 shift to compensate the unbiased widen

# Routed expert topology
ROUTED_EXPERTS_PER_RANK = 14
TARGET_ROUTED_EXPERTS = 896
EP_THRESHOLD_FOR_TARGET = 32
TARGET_EP_WORLD_SIZE = TARGET_ROUTED_EXPERTS // ROUTED_EXPERTS_PER_RANK
ROUTED_EXPERTS = TARGET_ROUTED_EXPERTS  # backward-compatible alias

# GMM tile sizing
TOP_K = 16
BLOCK_DIM = 32
EXPERT_ALIGNMENT = 64
M_TILE_ROWS = 64
SUPPORTED_BATCH_SIZES = tuple(range(8, 257, 8))
SUPPORTED_EP_WORLD_SIZES = (2, 4, 8, 16, 32, 64, 128)
GMM_KINDS = ("gmm1", "gmm2")
M_CAPACITY_CLASSES = (0, 16, 32, 64, 128, 256)

# On-chip memory limits
_L0A_BYTES = get_mem_size("l0a")
_L0B_BYTES = get_mem_size("l0b")
_L0C_BYTES = get_mem_size("l0c")
_L1_BYTES = get_mem_size("l1")
_UB_BYTES = get_mem_size("ub")
_L0_BYTES = 64 * 1024

# Model versioning: v2 derives local_experts per rank so the compile key stays valid when per-rank counts change.
_MODEL_VERSION = 2

# Data-type aliases
FP8 = dtypes.float8_e4m3fn
E8M0 = dtypes.float8_e8m0

# QBMMV3 MX scale constants
MX_SCALE_PAIR = 2
MX_GROUP_SIZE = 32
ESTIMATED_SCALE_K = 4096


def format50_cells(n: int, k: int) -> int:
    """Number of 256-byte cells in one expert's [n, k] FP4 weight."""
    if n % FORMAT50_CELL_N or k % FORMAT50_CELL_K:
        raise ValueError(f"format50 weight [{n}, {k}] must tile by " f"[{FORMAT50_CELL_N}, {FORMAT50_CELL_K}]")
    return (n // FORMAT50_CELL_N) * (k // FORMAT50_CELL_K)


def format50_expert_bytes(n: int, k: int) -> int:
    """Byte size of one expert's format-50 allocation."""
    return format50_cells(n, k) * FORMAT50_CELL_BYTES


def format50_pack(packed):
    """Block packed [E, N, K/2] uint8 FP4 weights into format-50 cells."""
    experts, n, k_bytes = packed.shape
    if n % FORMAT50_CELL_N or (2 * k_bytes) % FORMAT50_CELL_K:
        raise ValueError(f"packed weight [{experts}, {n}, {k_bytes}] does not tile by " f"[{FORMAT50_CELL_N}, {FORMAT50_CELL_K}]")
    n_blocks = n // FORMAT50_CELL_N
    k_blocks = (2 * k_bytes) // FORMAT50_CELL_K
    # (E, nb, n0, kb, k0) -> (E, kb, nb, n0, k0)
    blocked = packed.reshape(experts, n_blocks, 16, k_blocks, 16)
    if hasattr(blocked, "permute"):  # torch
        blocked = blocked.permute(0, 3, 1, 2, 4).contiguous()
    else:  # numpy
        blocked = blocked.transpose(0, 3, 1, 2, 4).copy()
    return blocked.reshape(experts, k_blocks * n_blocks * FORMAT50_CELL_BYTES)


# Blaze-style FP4 [N, K] -> NZ byte contract (docs/design-blaze-fp4nz-weight.md §2):
#   fractal = 16 K-rows x 32 N fp4 elements = 256B; N contiguous per fractal
#   row (16B = 32 fp4, N-paired: one byte holds two adjacent n, low nibble =
#   the even n); fractals run contiguously along K (256B step); N is panelled
#   by 32 columns, panel = 16*K bytes, panels outermost.
# Reference: blaze A8W4 NZ path, kernel_wqmm_mix_pergroup.h CopyInTensorWeight
# (K0_FRACTAL=16, C0_SIZE_B8=32, n1 pitch 32*kLen) and epilogue dequant.h
# RunNz (per-n scale lanes over N-paired fp4x2 bytes).
BLAZE_PANEL_N = 32
BLAZE_FRACTAL_K = 16
BLAZE_FRACTAL_BYTES = 256


def blaze_expert_bytes(n: int, k: int) -> int:
    """Byte size of one expert's [n, k] FP4 weight in the blaze NZ layout."""
    if n % BLAZE_PANEL_N or k % BLAZE_FRACTAL_K:
        raise ValueError(f"blaze weight [{n}, {k}] must tile by " f"[{BLAZE_PANEL_N}, {BLAZE_FRACTAL_K}]")
    return (n // BLAZE_PANEL_N) * (k // BLAZE_FRACTAL_K) * BLAZE_FRACTAL_BYTES


def blaze_pack(packed):
    """Reorder packed [E, N, K/2] uint8 K-paired FP4 into blaze NZ bytes.

    Input bytes are K-paired: byte (n, kb) holds fp4 k=2*kb in the low
    nibble and k=2*kb+1 in the high nibble.  The output is the flat
    (E, N*K/2) blaze byte stream: panel (n//32) outer, then K fractals
    (k//16) of 256B, then fractal row (k%16) of 16B, then byte (n%32)//2
    holding the adjacent-n pair (even n low, odd n high).  Pure elementwise
    gather + nibble swap, runs on CPU or NPU torch tensors.
    """
    import torch

    experts, n, k_bytes = packed.shape
    k = 2 * k_bytes
    if n % BLAZE_PANEL_N or k % BLAZE_FRACTAL_K:
        raise ValueError(f"packed weight [{experts}, {n}, {k_bytes}] does not tile by " f"[{BLAZE_PANEL_N}, {BLAZE_FRACTAL_K}]")
    panels = n // BLAZE_PANEL_N
    fractals = k // BLAZE_FRACTAL_K
    # Pair-wise view along N: [E, panels, 16 pairs, K/2 bytes], K-paired.
    even = packed[:, 0::2, :].reshape(experts, panels, BLAZE_PANEL_N // 2, k_bytes)
    odd = packed[:, 1::2, :].reshape(experts, panels, BLAZE_PANEL_N // 2, k_bytes)
    # (kf, krow) -> source byte index and nibble shift within the K-paired byte.
    byte_idx = (BLAZE_FRACTAL_K // 2) * torch.arange(fractals).view(-1, 1) \
        + torch.arange(BLAZE_FRACTAL_K).view(1, -1) // 2
    shift = ((torch.arange(BLAZE_FRACTAL_K).view(1, -1) % 2) * 4).to(torch.uint8)
    # Trailing advanced index appends the (kf, krow) dims.
    lo = (even[:, :, :, byte_idx] >> shift) & 0x0F  # [E, panels, 16, fractals, 16]
    hi = (odd[:, :, :, byte_idx] >> shift) & 0x0F
    out = lo | (hi << 4)  # [E, panels, 16 pairs, fractals, 16 krow]
    return out.permute(0, 1, 3, 4, 2).reshape(experts, blaze_expert_bytes(n, k))


def _nibble_to_e4m3(nibble, *, mask):
    """Convert one e2m1 nibble to an e4m3 byte, all in uint8."""
    sign = rr.vshl(rr.vbitwise_and(nibble, rr.vdups(0x8, dtypes.uint8, mask=mask), mask=mask,), 4, mask=mask,)

    # Normal E2M1 codes c in [2, 7] map to 0x30 + 4*c; only c=0 and c=1 are special.
    magnitude_code = rr.vbitwise_and(nibble, rr.vdups(0x7, dtypes.uint8, mask=mask), mask=mask,)
    encoded = rr.vadds(rr.vshl(magnitude_code, 2, mask=mask), 0x30, mask=mask,)
    is_zero = rr.veqs(magnitude_code, 0, mask=mask)
    magnitude = rr.vselect(rr.vdups(0, dtypes.uint8, mask=mask), encoded, cond_mask=is_zero,)
    is_half = rr.veqs(magnitude_code, 1, mask=mask)
    magnitude = rr.vselect(rr.vdups(E4M3_HALF, dtypes.uint8, mask=mask), magnitude, cond_mask=is_half,)

    return rr.vbitwise_or(sign, magnitude, mask=mask)


def widen_fp4_to_fp8(dst_u8, src_u8, packed_bytes: int, *, mode: str = "lut", layout: str = "nk_format50"):
    """Widen packed FP4 bytes to FP8 bytes."""
    if packed_bytes % LANES_B8 != 0:
        raise ValueError(f"widen_fp4_to_fp8: packed_bytes must be a multiple of {LANES_B8}, " f"got {packed_bytes}")
    if layout == "nk_format29":
        if mode == "lut":
            _widen_impl_nz(dst_u8, src_u8, packed_bytes)
        elif mode == "unbiased":
            _widen_impl_unbiased_nz(dst_u8, src_u8, packed_bytes)
        else:
            raise ValueError(f"widen_fp4_to_fp8: mode must be lut or unbiased, got {mode!r}")
        return
    if layout == "nk_blaze":
        if mode == "lut":
            _widen_impl_blaze(dst_u8, src_u8, packed_bytes)
        elif mode == "unbiased":
            _widen_impl_unbiased_blaze(dst_u8, src_u8, packed_bytes)
        else:
            raise ValueError(f"widen_fp4_to_fp8: mode must be lut or unbiased, got {mode!r}")
        return
    if mode == "lut":
        _widen_impl(dst_u8, src_u8, packed_bytes)
    elif mode == "unbiased":
        _widen_impl_unbiased(dst_u8, src_u8, packed_bytes)
    else:
        raise ValueError(f"widen_fp4_to_fp8: mode must be lut or unbiased, got {mode!r}")


def _nibble_at_high_bits_to_unbiased(aligned, *, mask, and_mask):
    """One nibble register at bits 4..7 -> unbiased E4M3, in two operations."""
    signed = rr.vreinterpret(aligned, dtypes.int8)
    shifted = rr.vreinterpret(rr.vshr(signed, 2, mask=mask), dtypes.uint8)
    return rr.vbitwise_and(shifted, and_mask, mask=mask)


@jit
def _widen_impl_unbiased(dst_u8, src_u8, packed_bytes: int):
    """Expand each packed register with shifts and interleave the two nibbles."""
    with vf(mode="simd"):
        mask = rr.create_mask("all", elem_bits=8)
        and_mask = rr.vdups(0x9C, dtypes.uint8, mask=mask)
        for offset in range(0, packed_bytes, LANES_B8):
            packed = rr.vload(src_u8, offset)
            low_aligned = rr.vshl(packed, 4, mask=mask)
            low = _nibble_at_high_bits_to_unbiased(low_aligned, mask=mask, and_mask=and_mask)
            high = _nibble_at_high_bits_to_unbiased(packed, mask=mask, and_mask=and_mask)
            rr.vstore_interleave(dst_u8, offset * 2, low, high, width="b8")
        rr.vmem_bar("vst_vld")


@jit
def _widen_impl(dst_u8, src_u8, packed_bytes: int):
    """LUT-based exact e2m1 -> e4m3 widening."""
    with vf(mode="simd"):
        mask, _ = rr.update_mask(LANES_B8, elem_bits=8)
        # A byte-wide register has 256 lanes; build the lookup table once.
        lookup = _nibble_to_e4m3(rr.varange(0, dtypes.uint8), mask=mask)
        for offset in range_constexpr(0, packed_bytes, LANES_B8):
            packed = rr.vload(src_u8, offset)
            high = rr.vshr(packed, 4, mask=mask)
            # Byte i becomes elements 2i (low nibble) and 2i+1 (high nibble).
            rr.vstore_interleave(dst_u8, offset * 2, rr.vgather_reg(lookup, packed), rr.vgather_reg(lookup, high), width="b8",)
        rr.vmem_bar("vst_vld")


# One FRACTAL_NZ fp4 source block (16n x 32 packed bytes = 64 fp4 K) widens
# into the two 512B blocks (2*kb, nb) and (2*kb+1, nb) of the fp8 NZ frame:
# the k1-half [0,16) fills block (2*kb, nb), the half [16,32) fills (2*kb+1, nb).
NZ_BLOCK_BYTES = 512


@jit
def _nz_gather_indices(mask):
    """Register-lane indices that split 32B NZ rows into their two 16B k1 halves.

    ``idx_lo[i] == (i // 16) * 32 + i % 16`` and ``idx_hi == idx_lo + 16`` select
    the low/high 16 bytes of each 32B row inside one 256B register (8 rows).
    Computed as ``i + (i & 0xF0)``; the u8 wraparound keeps lanes 128..255
    addressing rows 8..15 of the *second* register of an NZ 512B chunk, so one
    pair of indices serves both 256B halves.
    """
    lane = rr.varange(0, dtypes.uint8)
    row_base = rr.vbitwise_and(lane, rr.vdups(0xF0, dtypes.uint8, mask=mask), mask=mask,)
    idx_lo = rr.vadd(lane, row_base, mask=mask)
    idx_hi = rr.vadds(idx_lo, 16, mask=mask)
    lanes_lo = rr.vlts(lane, LANES_B8 // 2, mask=mask)
    return idx_lo, idx_hi, lanes_lo


@jit
def _widen_impl_nz(dst_u8, src_u8, packed_bytes: int):
    """LUT widen for FRACTAL_NZ-packed fp4 tiles (natural NZ block order in UB).

    The UB packed tile holds one K-half in the natural FRACTAL_NZ byte order
    (kb_s, nb, n0, k1): kb_s indexes 64-fp4 K blocks, nb the 16-column N
    blocks.  Each 512B source chunk (kb_s, nb) widens into the two 512B
    FRACTAL_NZ blocks (2*kb_s, nb) and (2*kb_s+1, nb) of the (tile_n,
    worker_tile_k) fp8 destination frame; block (2*kb_s+h, nb) receives the
    k1-half [16h, 16h+16) bytes, low nibble -> even byte, high nibble -> odd.
    """
    with vf(mode="simd"):
        mask, _ = rr.update_mask(LANES_B8, elem_bits=8)
        lookup = _nibble_to_e4m3(rr.varange(0, dtypes.uint8), mask=mask)
        idx_lo, idx_hi, lanes_lo = _nz_gather_indices(mask)
        for chunk in range_constexpr(0, packed_bytes // NZ_BLOCK_BYTES):
            rows_lo = rr.vload(src_u8, chunk * NZ_BLOCK_BYTES)
            rows_hi = rr.vload(src_u8, chunk * NZ_BLOCK_BYTES + LANES_B8)
            half0 = rr.vselect(rr.vgather_reg(rows_lo, idx_lo), rr.vgather_reg(rows_hi, idx_lo), cond_mask=lanes_lo,)
            half1 = rr.vselect(rr.vgather_reg(rows_lo, idx_hi), rr.vgather_reg(rows_hi, idx_hi), cond_mask=lanes_lo,)
            kb_s, nb = chunk // 16, chunk % 16
            block0 = ((2 * kb_s) * 16 + nb) * NZ_BLOCK_BYTES
            block1 = ((2 * kb_s + 1) * 16 + nb) * NZ_BLOCK_BYTES
            rr.vstore_interleave(dst_u8, block0, rr.vgather_reg(lookup, half0), rr.vgather_reg(lookup, rr.vshr(half0, 4, mask=mask)), width="b8",)
            rr.vstore_interleave(dst_u8, block1, rr.vgather_reg(lookup, half1), rr.vgather_reg(lookup, rr.vshr(half1, 4, mask=mask)), width="b8",)
        rr.vmem_bar("vst_vld")


@jit
def _widen_impl_unbiased_nz(dst_u8, src_u8, packed_bytes: int):
    """Unbiased (shift-based) widen for FRACTAL_NZ-packed fp4 tiles.

    Same source order and destination block mapping as ``_widen_impl_nz``;
    each 256B destination region covers 8 rows of one fp8 NZ block, with even
    destination bytes taking the low-nibble conversion and odd bytes the
    high-nibble conversion (explicit parity mask, cf. the upsample-pair select
    in the format50 path).
    """
    with vf(mode="simd"):
        mask = rr.create_mask("all", elem_bits=8)
        and_mask = rr.vdups(0x9C, dtypes.uint8, mask=mask)
        lane = rr.varange(0, dtypes.uint8)
        one = rr.vdups(1, dtypes.uint8, mask=mask)
        row32 = rr.vshl(rr.vshr(lane, 5, mask=mask), 5, mask=mask)
        col = rr.vshr(rr.vbitwise_and(lane, rr.vdups(0x1F, dtypes.uint8, mask=mask), mask=mask), 1, mask=mask,)
        idx_base = rr.vadd(row32, col, mask=mask)
        # Even destination bytes take the low-nibble conversion, odd bytes the
        # high-nibble conversion (k1' parity == nibble parity).
        even = rr.veqs(rr.vbitwise_and(lane, one, mask=mask), 0, mask=mask)
        for chunk in range_constexpr(0, packed_bytes // NZ_BLOCK_BYTES):
            rows_lo = rr.vload(src_u8, chunk * NZ_BLOCK_BYTES)
            rows_hi = rr.vload(src_u8, chunk * NZ_BLOCK_BYTES + LANES_B8)
            kb_s, nb = chunk // 16, chunk % 16
            for h in range_constexpr(2):
                idx = rr.vadds(idx_base, 16 * h, mask=mask)
                for t in range_constexpr(2):
                    src_reg = rows_lo if t == 0 else rows_hi
                    gathered = rr.vgather_reg(src_reg, idx)
                    signed = rr.vreinterpret(gathered, dtypes.int8)
                    high = rr.vshr(signed, 2, mask=mask)
                    shifted = rr.vshl(signed, 4, mask=mask)
                    low = rr.vshr(shifted, 2, mask=mask)
                    selected = rr.vselect(low, high, cond_mask=even)
                    result = rr.vbitwise_and(rr.vreinterpret(selected, dtypes.uint8), and_mask, mask=mask)
                    block = ((2 * kb_s + h) * 16 + nb) * NZ_BLOCK_BYTES
                    rr.vstore(dst_u8, block + t * LANES_B8, result, mask)
        rr.vmem_bar("vst_vld")


@jit
def _blaze_chunk_indices(mask):
    """Lane decomposition for the blaze-NZ widen gather.

    Lane ``l`` of a 256B destination chunk covers fp8 element
    (n' = h*8 + l//32, k1 = l%32) of one 512B FRACTAL_NZ destination block.
    Its packed source byte sits in the 512B source fractal pair (k halves
    2*kb, 2*kb+1 of one 32-wide N panel) at offset
    ``((l>>4)&1)*256 + ((l&15)<<4) + (l>>6)`` relative to the pair base:
    bit 4 selects the K fractal, (l&15) the fractal row (16B), l>>6 the
    N-pair byte, and bit 5 parity (n' odd) the high nibble of the pair.
    """
    lane = rr.varange(0, dtypes.uint8)
    idx = rr.vadd(
        rr.vshl(rr.vbitwise_and(lane, rr.vdups(0x0F, dtypes.uint8, mask=mask), mask=mask), 4, mask=mask),
        rr.vshr(lane, 6, mask=mask),
        mask=mask,
    )
    one = rr.vdups(1, dtypes.uint8, mask=mask)
    from_lo_fractal = rr.veqs(rr.vbitwise_and(rr.vshr(lane, 4, mask=mask), one, mask=mask), 0, mask=mask)
    even_n = rr.veqs(rr.vbitwise_and(rr.vshr(lane, 5, mask=mask), one, mask=mask), 0, mask=mask)
    nib_mask = rr.vdups(0x0F, dtypes.uint8, mask=mask)
    return idx, from_lo_fractal, even_n, nib_mask


@jit
def _widen_impl_blaze(dst_u8, src_u8, packed_bytes: int):
    """LUT widen for blaze-NZ packed fp4 tiles (panel-major slot order).

    The UB packed slot holds one worker K-half in the blaze NZ byte order:
    panel (32 N columns) outermost, then K fractals of 256B, each 16 fractal
    rows of 16B holding 32 N-paired fp4 (low nibble = even n).  Each 512B
    source fractal pair (32 fp4 K x 32 N) widens into the two 512B
    FRACTAL_NZ destination blocks (kb, 2p) and (kb, 2p+1) of the fp8 frame.
    """
    with vf(mode="simd"):
        mask = rr.create_mask("all", elem_bits=8)
        lookup = _nibble_to_e4m3(rr.varange(0, dtypes.uint8), mask=mask)
        idx, from_lo, even_n, nib_mask = _blaze_chunk_indices(mask)
        kb_count = (2 * packed_bytes) // (16 * NZ_BLOCK_BYTES)
        panel_stride = kb_count * NZ_BLOCK_BYTES
        for chunk in range_constexpr((2 * packed_bytes) // LANES_B8):
            block, h = chunk // 2, chunk % 2
            kb, nb16 = block // 16, block % 16
            panel, half_panel = nb16 // 2, nb16 % 2
            src_base = panel * panel_stride + kb * NZ_BLOCK_BYTES
            idx_c = rr.vadds(idx, 8 * half_panel + 4 * h, mask=mask)
            rows_lo = rr.vload(src_u8, src_base)
            rows_hi = rr.vload(src_u8, src_base + LANES_B8)
            byte = rr.vselect(rr.vgather_reg(rows_lo, idx_c), rr.vgather_reg(rows_hi, idx_c), cond_mask=from_lo,)
            lo_val = rr.vgather_reg(lookup, rr.vbitwise_and(byte, nib_mask, mask=mask))
            hi_val = rr.vgather_reg(lookup, rr.vshr(byte, 4, mask=mask))
            rr.vstore(dst_u8, chunk * LANES_B8, rr.vselect(lo_val, hi_val, cond_mask=even_n), mask)
        rr.vmem_bar("vst_vld")


@jit
def _widen_impl_unbiased_blaze(dst_u8, src_u8, packed_bytes: int):
    """Unbiased (shift-based) widen for blaze-NZ packed fp4 tiles.

    Same source order and destination block mapping as ``_widen_impl_blaze``;
    even destination lanes (n' even) take the low-nibble conversion and odd
    lanes the high-nibble conversion of the N-paired source byte.
    """
    with vf(mode="simd"):
        mask = rr.create_mask("all", elem_bits=8)
        and_mask = rr.vdups(0x9C, dtypes.uint8, mask=mask)
        idx, from_lo, even_n, _ = _blaze_chunk_indices(mask)
        kb_count = (2 * packed_bytes) // (16 * NZ_BLOCK_BYTES)
        panel_stride = kb_count * NZ_BLOCK_BYTES
        for chunk in range_constexpr((2 * packed_bytes) // LANES_B8):
            block, h = chunk // 2, chunk % 2
            kb, nb16 = block // 16, block % 16
            panel, half_panel = nb16 // 2, nb16 % 2
            src_base = panel * panel_stride + kb * NZ_BLOCK_BYTES
            idx_c = rr.vadds(idx, 8 * half_panel + 4 * h, mask=mask)
            rows_lo = rr.vload(src_u8, src_base)
            rows_hi = rr.vload(src_u8, src_base + LANES_B8)
            byte = rr.vselect(rr.vgather_reg(rows_lo, idx_c), rr.vgather_reg(rows_hi, idx_c), cond_mask=from_lo,)
            signed = rr.vreinterpret(byte, dtypes.int8)
            high = rr.vshr(signed, 2, mask=mask)
            low = rr.vshr(rr.vshl(signed, 4, mask=mask), 2, mask=mask)
            selected = rr.vselect(low, high, cond_mask=even_n)
            result = rr.vbitwise_and(rr.vreinterpret(selected, dtypes.uint8), and_mask, mask=mask)
            rr.vstore(dst_u8, chunk * LANES_B8, result, mask)
        rr.vmem_bar("vst_vld")


def routed_experts_per_rank(ep_world_size: int) -> int:
    """Return routed experts hosted on each rank (14 for EP<32, else 896//EP)."""
    ep = int(ep_world_size)
    if ep < EP_THRESHOLD_FOR_TARGET:
        return ROUTED_EXPERTS_PER_RANK
    if TARGET_ROUTED_EXPERTS % ep:
        raise ValueError(f"TARGET_ROUTED_EXPERTS={TARGET_ROUTED_EXPERTS} is not divisible by EP={ep}")
    return TARGET_ROUTED_EXPERTS // ep


def routed_experts_total(ep_world_size: int) -> int:
    """Return total routed experts for the EP topology."""
    return routed_experts_per_rank(ep_world_size) * int(ep_world_size)


def _require_int(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class TileResourceUsage:
    """High-water bytes for one MXFP4 BlockMmad tile."""
    ub: int
    l1: int
    l0a: int
    l0b: int
    l0c: int

    @property
    def fits(self) -> bool:
        return (self.ub <= _UB_BYTES and self.l1 <= _L1_BYTES and self.l0a <= _L0A_BYTES and self.l0b <= _L0B_BYTES and self.l0c <= _L0C_BYTES)


@dataclass(frozen=True, slots=True, order=True)
class GmmTilePolicy:
    """Compile-time N/K tile choice; runtime M selects M16/M32/M64."""
    base_n: int
    base_k: int

    def __post_init__(self) -> None:
        _require_int("base_n", self.base_n, minimum=1)
        _require_int("base_k", self.base_k, minimum=1)
        if self.base_n % 16:
            raise ValueError("base_n must be 16-aligned")
        if self.base_k % 256:
            raise ValueError("base_k must be 256-aligned")

    @property
    def name(self) -> str:
        return f"n{self.base_n}_k{self.base_k}"

    def resource_usage(self, m_capacity: int = 64) -> TileResourceUsage:
        """Return on-chip resource usage for the tile policy."""
        if m_capacity not in M_CAPACITY_CLASSES[1:]:
            raise ValueError("m_capacity must be one of 16, 32, 64, 128, 256")
        scale_groups = self.base_k // 64
        packed_b = self.base_n * self.base_k // 2
        wide_b = self.base_n * self.base_k
        vector_rows = m_capacity // 2
        fp32_out = vector_rows * self.base_n * 4
        bf16_out = vector_rows * self.base_n * 2
        return TileResourceUsage(
            ub=packed_b + wide_b + fp32_out + bf16_out,
            l1=(
                self.base_n * self.base_k
                + m_capacity * self.base_k
                + m_capacity * 2 * scale_groups
                + 2 * scale_groups * self.base_n
            ),
            l0a=m_capacity * self.base_k,
            l0b=self.base_n * self.base_k,
            l0c=m_capacity * self.base_n * 4,
        )


@dataclass(frozen=True, slots=True)
class GmmKindSpec:
    """Fixed semantic shape plus allowed compile-time tile candidates."""
    kind: str
    k: int
    n: int
    tile_candidates: tuple[GmmTilePolicy, ...]
    default_policy: GmmTilePolicy

    def __post_init__(self) -> None:
        if self.kind not in GMM_KINDS:
            raise ValueError(f"kind must be one of {GMM_KINDS}")
        if not self.tile_candidates:
            raise ValueError("tile_candidates must not be empty")
        if self.default_policy not in self.tile_candidates:
            raise ValueError("default_policy must be a tile candidate")
        for policy in self.tile_candidates:
            if self.n % policy.base_n or self.k % policy.base_k:
                raise ValueError("tile policy must divide the GMM N/K shape")
            if not policy.resource_usage(64).fits:
                raise ValueError("tile policy exceeds on-chip resource limits")


def _policies(*pairs: tuple[int, int]) -> tuple[GmmTilePolicy, ...]:
    return tuple(GmmTilePolicy(base_n=n, base_k=k) for n, k in pairs)


_DEFAULT_POLICY = GmmTilePolicy(base_n=64, base_k=512)
GMM_SPECS = MappingProxyType(
    {
        "gmm1": GmmKindSpec(
            kind="gmm1",
            k=3584,
            n=6144,
            tile_candidates=_policies((256, 256), (128, 512), (64, 512), (32, 512), (16, 512), (128, 256), (64, 256), (32, 256), (16, 256),),
            default_policy=_DEFAULT_POLICY,
        ),
        "gmm2": GmmKindSpec(
            kind="gmm2",
            k=3072,
            n=3584,
            tile_candidates=_policies(
                (256, 256),
                (128, 512), (64, 512), (32, 512), (16, 512),
                (64, 1024), (32, 1024), (16, 1024),
                (128, 256), (64, 256), (32, 256), (16, 256),
            ),
            default_policy=_DEFAULT_POLICY,
        ),
    }
)


def get_gmm_spec(kind: str) -> GmmKindSpec:
    if not isinstance(kind, str):
        raise TypeError("kind must be a string")
    try:
        return GMM_SPECS[kind]
    except KeyError as error:
        raise ValueError(f"kind must be one of {GMM_KINDS}") from error


@dataclass(frozen=True, slots=True)
class MTile:
    """One runtime M chunk and its compile-time capacity class."""
    row_offset: int
    valid_rows: int
    capacity_class: int

    def __post_init__(self) -> None:
        _require_int("row_offset", self.row_offset)
        _require_int("valid_rows", self.valid_rows, minimum=1)
        if self.capacity_class not in M_CAPACITY_CLASSES[1:]:
            raise ValueError("capacity_class must be one of 16, 32, 64")
        if self.valid_rows > self.capacity_class:
            raise ValueError("valid_rows exceeds the M capacity class")


@dataclass(frozen=True, slots=True)
class RuntimeMPlan:
    """Runtime M split into full M64 chunks and one classified tail."""
    m: int
    tiles: tuple[MTile, ...]

    def __post_init__(self) -> None:
        _require_int("m", self.m)
        expected_offset = 0
        valid_rows = 0
        for index, tile in enumerate(self.tiles):
            if tile.row_offset != expected_offset:
                raise ValueError("M tiles must be contiguous")
            if index + 1 < len(self.tiles):
                if tile.valid_rows != 64 or tile.capacity_class != 64:
                    raise ValueError("only the final M tile may be a tail")
            expected_offset += tile.valid_rows
            valid_rows += tile.valid_rows
        if valid_rows != self.m:
            raise ValueError("M tile valid rows must sum to m")
        if self.m == 0 and self.tiles:
            raise ValueError("M=0 must not emit tiles")

    @property
    def tail_class(self) -> int:
        return self.tiles[-1].capacity_class if self.tiles else 0

    @property
    def allocated_rows(self) -> int:
        return sum(tile.capacity_class for tile in self.tiles)

    @property
    def tile_count(self) -> int:
        return len(self.tiles)


def plan_runtime_m(m: int) -> RuntimeMPlan:
    """Classify M as 0/16/32/64 and split values above 64 by M64."""
    _require_int("m", m)
    tiles: list[MTile] = []
    offset = 0
    remaining = m
    while remaining > 64:
        tiles.append(MTile(offset, 64, 64))
        offset += 64
        remaining -= 64
    if remaining:
        capacity = 16 if remaining <= 16 else 32 if remaining <= 32 else 64
        tiles.append(MTile(offset, remaining, capacity))
    return RuntimeMPlan(m=m, tiles=tuple(tiles))


def classify_m_tail(m: int) -> int:
    """Return the final runtime M capacity class."""
    return plan_runtime_m(m).tail_class


@dataclass(frozen=True, slots=True)
class RoutedGmmGeometry:
    """Compile-time routed layout for one supported (BS, EP) pair."""
    batch_size: int
    ep_world_size: int

    def __post_init__(self) -> None:
        _require_int("batch_size", self.batch_size, minimum=1)
        _require_int("ep_world_size", self.ep_world_size, minimum=1)
        if self.batch_size not in SUPPORTED_BATCH_SIZES:
            raise ValueError("batch_size must be in [8, 256] with step 8")
        if self.ep_world_size not in SUPPORTED_EP_WORLD_SIZES:
            raise ValueError("ep_world_size must be one of 2, 4, 8, 16, 32, 64, 128")

    @property
    def bs(self) -> int:
        return self.batch_size

    @property
    def local_experts(self) -> int:
        return routed_experts_per_rank(self.ep_world_size)

    @property
    def routed_experts(self) -> int:
        return self.local_experts * self.ep_world_size

    @property
    def max_expert_m(self) -> int:
        return self.batch_size * self.ep_world_size

    @property
    def expert_stride(self) -> int:
        return align_up(self.max_expert_m, EXPERT_ALIGNMENT)

    @property
    def route_capacity(self) -> int:
        return (self.batch_size * self.ep_world_size * min(self.local_experts, TOP_K))

    @property
    def m_groups_per_expert(self) -> int:
        return ceil_div(self.expert_stride, M_TILE_ROWS)

    @property
    def max_m_groups(self) -> int:
        return self.local_experts * self.m_groups_per_expert

    @property
    def reserved_rows(self) -> int:
        return self.local_experts * self.expert_stride

    @property
    def logical_rows(self) -> int:
        return self.local_experts * self.max_expert_m

    def _validate_expert(self, local_expert: int) -> int:
        _require_int("local_expert", local_expert)
        if local_expert >= self.local_experts:
            raise IndexError("local_expert is out of range")
        return local_expert

    def expert_base(self, local_expert: int) -> int:
        return self._validate_expert(local_expert) * self.expert_stride

    def expert_storage_bounds(self, local_expert: int) -> tuple[int, int]:
        """Return reserved expert row range [begin, end)."""
        begin = self.expert_base(local_expert)
        return begin, begin + self.expert_stride

    def expert_valid_bounds(self, local_expert: int, m: int | None = None) -> tuple[int, int]:
        """Return valid row addresses for an expert, excluding stride padding."""
        rows = self.max_expert_m if m is None else m
        _require_int("m", rows)
        if rows > self.max_expert_m:
            raise ValueError("m exceeds the per-expert routed capacity")
        begin = self.expert_base(local_expert)
        return begin, begin + rows

    def row_address(self, local_expert: int, local_row: int) -> int:
        _require_int("local_row", local_row)
        if local_row >= self.max_expert_m:
            raise IndexError("local_row is out of range")
        return self.expert_base(local_expert) + local_row

    def m_group_base(self, local_expert: int, group_index: int) -> int:
        _require_int("group_index", group_index)
        if group_index >= self.m_groups_per_expert:
            raise IndexError("group_index is out of range")
        return self.expert_base(local_expert) + group_index * M_TILE_ROWS

    def plan_expert_m(self, local_expert: int, m: int) -> RuntimeMPlan:
        self._validate_expert(local_expert)
        _require_int("m", m)
        if m > self.max_expert_m:
            raise ValueError("m exceeds the per-expert routed capacity")
        plan = plan_runtime_m(m)
        if plan.allocated_rows > self.expert_stride:
            raise AssertionError("M plan exceeds the expert stride")
        return plan

    def as_tuple(self) -> tuple[int | str, ...]:
        return (self.model_version, self.batch_size, self.ep_world_size, self.kind, self.policy.base_n, self.policy.base_k, self.block_dim,)


@dataclass(frozen=True, slots=True)
class RoutedGmmTiling:
    """Resolved compile-time model for one routed GMM specialization."""
    geometry: RoutedGmmGeometry
    kind: str
    policy: GmmTilePolicy | None = None
    block_dim: int = BLOCK_DIM

    def __post_init__(self) -> None:
        if not isinstance(self.block_dim, int) or self.block_dim <= 0:
            raise ValueError("block_dim must be a positive integer")
        if not isinstance(self.geometry, RoutedGmmGeometry):
            raise TypeError("geometry must be RoutedGmmGeometry")
        spec = get_gmm_spec(self.kind)
        policy = spec.default_policy if self.policy is None else self.policy
        if not isinstance(policy, GmmTilePolicy):
            raise TypeError("policy must be GmmTilePolicy")
        if policy not in spec.tile_candidates:
            raise ValueError(f"policy is not a candidate for {self.kind}")
        object.__setattr__(self, "policy", policy)

    @property
    def spec(self) -> GmmKindSpec:
        return get_gmm_spec(self.kind)

    @property
    def k(self) -> int:
        return self.spec.k

    @property
    def n(self) -> int:
        return self.spec.n

    @property
    def n_tiles(self) -> int:
        return self.n // self.policy.base_n

    @property
    def k_tiles(self) -> int:
        return self.k // self.policy.base_k

    @property
    def compile_key(self) -> RoutedGmmCompileKey:
        return RoutedGmmCompileKey(
            batch_size=self.geometry.batch_size,
            ep_world_size=self.geometry.ep_world_size,
            kind=self.kind,
            policy=self.policy,
            block_dim=self.block_dim,
        )

    @property
    def cache_key(self) -> RoutedGmmCompileKey:
        return self.compile_key

    def plan_m(self, m: int) -> RuntimeMPlan:
        _require_int("m", m)
        if m > self.geometry.max_expert_m:
            raise ValueError("m exceeds the per-expert routed capacity")
        return plan_runtime_m(m)

    def output_tile_count(self, m: int) -> int:
        return self.plan_m(m).tile_count * self.n_tiles


def make_packed_weight_slots(cfg):
    """Create UB packed-weight ring slots."""
    if cfg.weight_layout == "nk_format29":
        # One slot per K-half: the logical (1, tile_n, worker_tile_k/2) NZ tile.
        return [Buffer(MemLoc.UB, (1, cfg.tile_n, cfg.worker_k_bytes_nz), dtypes.uint8) for _ in range(cfg.ub_depth)]
    if cfg.weight_layout == "nk_blaze":
        # One slot per K-half: (panels, one K-half run) of the panel-major
        # blaze NZ byte matrix, row pitch 16*K bytes in GM.
        return [Buffer(MemLoc.UB, (cfg.panels_per_tile, cfg.blaze_run_bytes), dtypes.uint8) for _ in range(cfg.ub_depth)]
    return [Buffer(MemLoc.UB, (cfg.worker_k_blocks, cfg.cell_bytes), dtypes.uint8) for _ in range(cfg.ub_depth)]


@jit
def make_weight_l1_slots(cfg):
    """Create L1 widened-weight ring slots."""
    physical = [Buffer(MemLoc.L1, (cfg.tile_n, cfg.tile_k), FP8, data_format='nz') for _ in range(cfg.b_depth)]
    if const_expr(cfg.interleave_b):
        # Preserve independent ownership while alternating physical L1 halves.
        return [physical[(slot & 1) * ((cfg.b_depth + 1) // 2) + slot // 2] for slot in range(cfg.b_depth)]
    return physical


def weight_writer_guard(cfg):
    """Trace-time-resolvable participation guard for the weight prologue.

    0.7.x 的参与集合分析可证明 `get_subblock_id() == 0` 形态；`< weight_workers`
    在单 AIV 路径（weight_workers==1，生产配置）下可能回退双 AIV 参与，
    为 L1 weight slot 生成配对错位的动态 intra barrier（slot+16）导致首次
    launch 死锁（见 docs/E2E_LAUNCH_HANG_ANALYSIS_20261016.md §4）。
    """
    if cfg.weight_workers == 1:
        return get_subblock_id() == 0
    return get_subblock_id() < cfg.weight_workers


@dataclass(frozen=True)
class StandaloneGmmConfig:
    """One compile-time specialization of the standalone grouped matmul."""
    experts: int
    rows_per_expert: int
    n: int
    k: int
    tile_n: int = 256  # reference SetMatMulTiling baseN
    tile_k: int = 256  # L1 K block, stepKb * baseK
    tile_m: int = 16
    block_dim: int = 32
    base_k: int = 128  # MMAD K step; zero selects tile_k
    cube_depth: int = 2  # L0A/L0B double-buffer depth
    b_depth: int = 4  # L1 weight ring depth
    ub_depth: int = 4  # UB gather/widen ring depth
    a_depth: int = 2
    scale_window_k: int = 0  # zero preserves full-K scale residency
    interleave_b: bool = False
    widen_mode: str = 'unbiased'  # lut or unbiased; see widen_fp4_to_fp8
    weight_layout: str = 'nk_format50'  # nk_format50 / nk_format29 (native NZ via PR-528 import alias) / nk_blaze byte order
    single_aiv_prologue: bool = False
    scale_depth: int = 2

    def __post_init__(self):
        if self.rows_per_expert % self.tile_m:
            raise ValueError("rows_per_expert must be a multiple of tile_m")
        if self.n % self.tile_n or self.tile_n % 16:
            raise ValueError("tile_n must be 16-aligned and divide N")
        # asc_mmad_mx needs K % 64; Format50 cells are 32 K elements.
        if self.k % self.tile_k or self.tile_k % 64:
            raise ValueError("tile_k must be a 64-aligned divisor of K")
        if self.mmad_k % 64 or self.tile_k % self.mmad_k:
            raise ValueError("base_k must be a 64-aligned divisor of tile_k")
        if self.packed_tile_bytes % 256:
            raise ValueError("widen_fp4_to_fp8 requires a 256-byte multiple of packed bytes")
        if self.scale_window_k and (self.scale_window_k < self.tile_k or self.scale_window_k % self.tile_k):
            raise ValueError('Scale K window must be a positive multiple of L1 K')
        if self.cube_depth < 1 or self.b_depth < 1 or self.ub_depth < 1 or self.a_depth < 1 or self.scale_depth < 1:
            raise ValueError("ring depths must be >= 1")
        if self.widen_mode not in ("lut", "unbiased"):
            raise ValueError("widen_mode must be lut or unbiased")
        if self.weight_layout not in ("nk_format50", "nk_format29", "nk_blaze"):
            raise ValueError("weight_layout must be nk_format50, nk_format29 or nk_blaze")
        if self.weight_layout == "nk_format29" and self.n % 16:
            raise ValueError("FRACTAL_NZ weights require N % 16 == 0")
        if self.weight_layout == "nk_blaze":
            if self.n % BLAZE_PANEL_N or self.k % BLAZE_FRACTAL_K:
                raise ValueError("blaze NZ weights require N % 32 == 0 and K % 16 == 0")
            if self.worker_tile_k % (2 * BLAZE_FRACTAL_K):
                raise ValueError("blaze widen needs the worker K-half to tile by 32 fp4")
            if self.panels_per_tile * self.blaze_run_bytes != self.packed_tile_bytes:
                raise ValueError("blaze slot geometry disagrees with packed_tile_bytes")
        for space, used, limit in (
            ("L0A", self.tile_m * self.mmad_k * self.cube_depth, _L0_BYTES),
            ("L0B", self.tile_n * self.mmad_k * self.cube_depth, _L0_BYTES),
            ("L0C", self.tile_m * self.tile_n * 4, _L0C_BYTES),
            ("L1", self.l1_bytes, _L1_BYTES),
            ("UB", self.ub_bytes, _UB_BYTES),
        ):
            if used > limit:
                raise ValueError(f"{space} ring needs {used} bytes, capacity is {limit}")

    @property
    def rows(self) -> int:
        return self.experts * self.rows_per_expert

    @property
    def m_tiles_per_expert(self) -> int:
        return self.rows_per_expert // self.tile_m

    @property
    def m_groups(self) -> int:
        return self.experts * self.m_tiles_per_expert

    @property
    def n_tiles(self) -> int:
        return self.n // self.tile_n

    @property
    def k_tiles(self) -> int:
        return self.k // self.tile_k

    @property
    def scale_groups(self) -> int:
        return self.k // 64

    @property
    def scale_l1_groups(self) -> int:
        span = min(self.k, self.scale_window_k or self.k)
        return span // 64

    @property
    def a_window_k(self) -> int:
        """A and B advance by the same K256 L1 block."""
        return self.tile_k

    @property
    def a_tiles_per_window(self) -> int:
        return self.a_window_k // self.tile_k

    @property
    def tile_scale_groups(self) -> int:
        return self.tile_k // 64

    @property
    def mmad_k(self) -> int:
        """Resolved MMAD K step; base_k with zero meaning tile_k."""
        return self.base_k or self.tile_k

    @property
    def base_k_steps(self) -> int:
        """MMAD steps per L1 K block (reference stepKb)."""
        return self.tile_k // self.mmad_k

    @property
    def base_k_scale_groups(self) -> int:
        return self.mmad_k // 64

    @property
    def weight_workers(self) -> int:
        """AIVs sharing the Format50 gather/widen prologue for one K tile."""
        if self.single_aiv_prologue:
            return 1
        return 2 if (self.tile_k // 32) % 2 == 0 else 1

    @property
    def worker_tile_k(self) -> int:
        return self.tile_k // 2

    @property
    def weight_parts_per_worker(self) -> int:
        """One AIV handles two K halves; paired AIVs handle one each."""
        return 2 // self.weight_workers

    @property
    def worker_k_blocks(self) -> int:
        """Format50 32-element K blocks one weight worker gathers per K tile."""
        return self.worker_tile_k // 32

    @property
    def cell_bytes(self) -> int:
        """Contiguous Format50 bytes of one tile_n tile in one K block."""
        return self.tile_n * 16

    @property
    def k_block_bytes(self) -> int:
        """Format50 bytes of one whole K block across all of N (the stride)."""
        return self.n * 16

    @property
    def packed_tile_bytes(self) -> int:
        return self.worker_k_blocks * self.cell_bytes

    @property
    def l1_bytes(self) -> int:
        return (
            self.b_depth * self.tile_n * self.tile_k
            + self.a_depth * self.tile_m * self.a_window_k
            + self.scale_l1_bytes
        )

    @property
    def scale_l1_bytes(self) -> int:
        return self.scale_depth * 2 * self.scale_l1_groups * (self.tile_m + self.tile_n)

    @property
    def ub_bytes(self) -> int:
        # One packed byte per two FP4 elements plus its widened FP8 twin.
        return self.ub_depth * 3 * self.packed_tile_bytes

    @property
    def worker_k_bytes_nz(self):
        """Packed bytes one weight worker gathers per K tile from FRACTAL_NZ."""
        return self.worker_tile_k // 2

    @property
    def panels_per_tile(self) -> int:
        """32-column N panels one tile_n tile spans in the blaze NZ layout."""
        return self.tile_n // BLAZE_PANEL_N

    @property
    def blaze_fractals_per_run(self) -> int:
        """256B K fractals one worker K-half run covers in the blaze NZ layout."""
        return self.worker_tile_k // BLAZE_FRACTAL_K

    @property
    def blaze_run_bytes(self) -> int:
        """Contiguous blaze bytes of one panel in one worker K-half run."""
        return self.blaze_fractals_per_run * BLAZE_FRACTAL_BYTES

    @property
    def blaze_panel_bytes(self) -> int:
        """GM row pitch of the blaze panel matrix: 16 bytes per fp4 K element."""
        return self.k * (BLAZE_FRACTAL_BYTES // BLAZE_FRACTAL_K)

    def tensor_specs(self):
        """Return tensor specs in @host argument order."""
        if self.weight_layout == "nk_format29":
            weight_spec = TensorSpec((self.experts, self.n, self.k // 2), dtypes.uint8, storage_format="nz",)
        elif self.weight_layout == "nk_blaze":
            weight_spec = TensorSpec((self.experts, blaze_expert_bytes(self.n, self.k)), dtypes.uint8,)
        else:
            weight_spec = TensorSpec((self.experts, self.k // 32, self.k_block_bytes), dtypes.uint8)
        return (
            TensorSpec((self.rows, self.k), FP8),
            TensorSpec((self.rows, self.scale_groups, 2), E8M0),
            weight_spec,
            TensorSpec((self.experts, self.n, self.scale_groups, 2), E8M0),
            TensorSpec((self.experts,), dtypes.int32),
            TensorSpec((self.rows, self.n), dtypes.bfloat16),
        )


class StandalonePipelineResources:
    """One physical UB/L1/L0 lease across GMM1 and GMM2, like AscendC BlockContext."""

    def __init__(self, cfg):
        self.scale_groups = cfg.scale_l1_groups
        self.packed = make_packed_weight_slots(cfg)
        self.wide_u8 = [Buffer(MemLoc.UB, (cfg.tile_n, cfg.worker_tile_k), dtypes.uint8, data_format='nz') for _ in range(cfg.ub_depth)]
        self.b = make_weight_l1_slots(cfg)
        self.a = Channel(MemLoc.L1, (cfg.tile_m, cfg.a_window_k), FP8, depth=cfg.a_depth)
        self.sa = Channel(MemLoc.L1, (cfg.tile_m, 2 * cfg.scale_l1_groups), E8M0, depth=cfg.scale_depth, data_format='zn')
        self.sb = Channel(MemLoc.L1, (2 * cfg.scale_l1_groups, cfg.tile_n), E8M0, depth=cfg.scale_depth, data_format='nz')
        self.l0a = Channel(MemLoc.L0A, (cfg.tile_m, cfg.mmad_k), FP8, depth=cfg.cube_depth)
        self.l0b = Channel(MemLoc.L0B, (cfg.tile_n, cfg.mmad_k), FP8, depth=cfg.cube_depth)
        self.l0c = Channel(MemLoc.L0C, (cfg.tile_m, cfg.tile_n), dtypes.float32, depth=1)


class StandaloneMxfp4Gmm:
    """Full-grid MXFP4 grouped matmul over compact routed rows."""

    def __init__(self, cfg: StandaloneGmmConfig):
        self.cfg = cfg

    @jit
    def stage_tensor_job(
        self, a, sa, weight_bytes, weight_scale, out, *,
        expert, a_row_tile, out_row_tile, n_tile,
        packed_slots=None, b_l1_slots=None, b_start=0, ub_start=0, resources=None, concat_halves=False,
    ):
        """Shared standalone/production body; caller owns job ordering."""
        cfg = self.cfg
        if const_expr(resources is not None):
            packed_slots = resources.packed
            b_l1_slots = resources.b
        if packed_slots is None:
            packed_slots = make_packed_weight_slots(cfg)
        if const_expr(cfg.weight_layout == "nk_format29"):
            # The PR-528 import_fractal_nz ND alias whose logical shape IS
            # the NZ physical frame (E, K/64, N/16, 16, 32): a contiguous
            # byte stream in format-29 order.  Flattening to [E, N*K/2] and
            # slicing the expert gives the (K/64, N*32) view with manual
            # physical addressing.
            weight_bytes = weight_bytes.view(cfg.experts, cfg.n * cfg.k // 2)
            expert_bytes = weight_bytes[expert, None].view(cfg.k // 64, cfg.n * 32)
        elif const_expr(cfg.weight_layout == "nk_blaze"):
            # Plain ND panel matrix; physical addresses come from the manual
            # tile_view below, so the DSL layout engine stays out of the path.
            expert_bytes = weight_bytes[expert, None].view(cfg.n // 32, cfg.blaze_panel_bytes)
        else:
            expert_bytes = weight_bytes[expert, None].view(cfg.k // 32, cfg.k_block_bytes)
        packed_flat_slots = [reinterpret(slot, dtypes.uint8, shape=(cfg.packed_tile_bytes,)) for slot in packed_slots]
        if const_expr(resources is None):
            wide_u8_slots = [Buffer(MemLoc.UB, (cfg.tile_n, cfg.worker_tile_k), dtypes.uint8, data_format='nz') for _ in range(cfg.ub_depth)]
        else:
            wide_u8_slots = resources.wide_u8
        wide_slots = [reinterpret(slot, FP8, shape=(cfg.tile_n, cfg.worker_tile_k)) for slot in wide_u8_slots]
        if b_l1_slots is None:
            b_l1_slots = make_weight_l1_slots(cfg)
        if const_expr(resources is None):
            a_l1 = Channel(MemLoc.L1, (cfg.tile_m, cfg.a_window_k), FP8, depth=cfg.a_depth)
            sa_l1 = Channel(MemLoc.L1, (cfg.tile_m, 2 * cfg.scale_l1_groups), E8M0, depth=cfg.scale_depth, data_format='zn')
            sb_l1 = Channel(MemLoc.L1, (2 * cfg.scale_l1_groups, cfg.tile_n), E8M0, depth=cfg.scale_depth, data_format='nz')
            l0a = Channel(MemLoc.L0A, (cfg.tile_m, cfg.mmad_k), FP8, depth=cfg.cube_depth)
            l0b = Channel(MemLoc.L0B, (cfg.tile_n, cfg.mmad_k), FP8, depth=cfg.cube_depth)
            l0c = Channel(MemLoc.L0C, (cfg.tile_m, cfg.tile_n), dtypes.float32, depth=1)
        else:
            a_l1, sa_l1, sb_l1 = resources.a, resources.sa, resources.sb
            l0a, l0b, l0c = resources.l0a, resources.l0b, resources.l0c
        nd2nz = make_copy_engine(format_transform='nd2nz')
        eng_sa = make_copy_engine(format_transform='mx_scale_and')
        eng_sb = make_copy_engine(format_transform='mx_scale_bdn')
        expert_scale = weight_scale[expert, None, None, None]
        if const_expr(cfg.scale_window_k == 0):
            # The shared lease reserves max-K capacity; each stage uses a compact
            # physical view of its own K, matching the copy and MTE1 scale layouts.
            sa_slot = reinterpret(sa_l1.produce(), shape=(cfg.tile_m, 2 * cfg.scale_groups), stride=(2 * cfg.scale_groups, 1))
            mem_copy(sa_slot, tile_view(sa, (cfg.tile_m, cfg.scale_groups, 2), (a_row_tile, 0, 0)), engine=eng_sa)
            sa_held = reinterpret(sa_l1.consume(), shape=(cfg.tile_m, 2 * cfg.scale_groups), stride=(2 * cfg.scale_groups, 1))
            sb_slot = reinterpret(sb_l1.produce(), shape=(2 * cfg.scale_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
            if const_expr(concat_halves):
                half_n = cfg.tile_n // 2
                half_tiles = (cfg.n // 2) // half_n
                for half in range_constexpr(2):
                    mem_copy(tile_view(sb_slot, (2 * cfg.scale_groups, half_n), (0, half)),
                             tile_view(expert_scale, (half_n, cfg.scale_groups, 2), (n_tile + half * half_tiles, 0, 0)),
                             engine=eng_sb)
            else:
                mem_copy(sb_slot, tile_view(expert_scale, (cfg.tile_n, cfg.scale_groups, 2), (n_tile, 0, 0)), engine=eng_sb)
            sb_held = reinterpret(sb_l1.consume(), shape=(2 * cfg.scale_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
        acc = l0c.produce()
        weight_lookahead = min(2, cfg.ub_depth, cfg.k_tiles * cfg.weight_parts_per_worker)
        if weight_writer_guard(cfg):
            for load in range_constexpr(weight_lookahead):
                self._copy_weight_to_ub(
                    expert_bytes,
                    packed_slots[(ub_start + load) % cfg.ub_depth],
                    n_tile,
                    load // cfg.weight_parts_per_worker,
                    load % cfg.weight_parts_per_worker,
                    expert=expert, concat_halves=concat_halves,
                )
        a_windows = cfg.k // cfg.a_window_k
        a_lookahead = min(cfg.a_depth, a_windows)
        # Scale windows are queued before the matching A load. The two
        # scale slots and A prefetch cursor remain independent, including tails.
        span_k = min(cfg.k, cfg.scale_window_k or cfg.k)
        span_a_windows = span_k // cfg.a_window_k
        for preload in range_constexpr(a_lookahead):
            if const_expr(cfg.scale_window_k > 0 and preload % span_a_windows == 0):
                self._copy_scale_span(sa, expert_scale, sa_l1, sb_l1,
                                      a_row_tile, n_tile, preload * cfg.a_window_k, concat_halves)
            mem_copy(a_l1.produce(), tile_view(a, (cfg.tile_m, cfg.a_window_k), (a_row_tile, preload)), engine=nd2nz)
        for a_window in range_constexpr(a_windows):
            if const_expr(cfg.scale_window_k > 0 and a_window % span_a_windows == 0):
                span_begin = a_window * cfg.a_window_k
                span_groups = min(span_k, cfg.k - span_begin) // 64
                sa_held = reinterpret(sa_l1.consume(), shape=(cfg.tile_m, 2 * span_groups), stride=(2 * span_groups, 1))
                sb_held = reinterpret(sb_l1.consume(), shape=(2 * span_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
            a_held = a_l1.consume()
            for k_in_window in range_constexpr(cfg.a_tiles_per_window):
                k_tile = a_window * cfg.a_tiles_per_window + k_in_window
                slot = (b_start + k_tile) % cfg.b_depth
                # A single prologue AIV fills the K256 L1 slot in two K128 halves.
                for part in range_constexpr(cfg.weight_parts_per_worker):
                    slice_idx = k_tile * cfg.weight_parts_per_worker + part
                    ub_slot = (ub_start + slice_idx) % cfg.ub_depth
                    if weight_writer_guard(cfg):
                        widen_fp4_to_fp8(wide_u8_slots[ub_slot], packed_flat_slots[ub_slot], cfg.packed_tile_bytes, mode=cfg.widen_mode, layout=cfg.weight_layout,)
                        next_slice = slice_idx + weight_lookahead
                        if next_slice < cfg.k_tiles * cfg.weight_parts_per_worker:
                            next_ub = (ub_start + next_slice) % cfg.ub_depth
                            self._copy_weight_to_ub(
                                expert_bytes, packed_slots[next_ub], n_tile,
                                next_slice // cfg.weight_parts_per_worker,
                                next_slice % cfg.weight_parts_per_worker,
                                expert=expert, concat_halves=concat_halves,
                            )
                        self._copy_weight_to_l1(wide_slots[ub_slot], b_l1_slots[slot], part)
                for step in range_constexpr(cfg.base_k_steps):
                    base_step = (k_tile * cfg.base_k_steps + step) % (span_k // cfg.mmad_k)
                    window_step = k_in_window * cfg.base_k_steps + step
                    mem_copy(
                        l0a.produce(),
                        tile_view(a_held, (cfg.tile_m, cfg.mmad_k), (0, window_step)),
                        mx_scale=tile_view(sa_held, (cfg.tile_m, 2 * cfg.base_k_scale_groups), (0, base_step)),
                    )
                    mem_copy(
                        l0b.produce(),
                        tile_view(b_l1_slots[slot], (cfg.tile_n, cfg.mmad_k), (0, step)),
                        mx_scale=tile_view(sb_held, (2 * cfg.base_k_scale_groups, cfg.tile_n), (base_step, 0)),
                    )
                    matmul(acc, l0a.consume(), l0b.consume(), init=k_tile == 0 and step == 0, mx_mode=True)
            next_a = a_window + a_lookahead
            if const_expr(next_a < a_windows):
                # Queue the future scale span before future A, as in ASC.
                if const_expr(cfg.scale_window_k > 0 and next_a % span_a_windows == 0):
                    self._copy_scale_span(sa, expert_scale, sa_l1, sb_l1,
                                          a_row_tile, n_tile, next_a * cfg.a_window_k, concat_halves)
                mem_copy(a_l1.produce(), tile_view(a, (cfg.tile_m, cfg.a_window_k), (a_row_tile, next_a)), engine=nd2nz)
        acc_read = l0c.consume()
        mem_copy(tile_view(out, (cfg.tile_m, cfg.tile_n), (out_row_tile, n_tile)), acc_read, deq_scale=64.0 if cfg.widen_mode == 'unbiased' else 1.0,)


    @jit
    def stage_tensor_job_actual_m(
        self, a, sa, weight_bytes, weight_scale, out, *,
        expert, a_row_tile, out_row_tile, n_tile, valid_m,
        packed_slots=None, b_l1_slots=None, b_start=0, ub_start=0, resources=None, concat_halves=False,
        b_scale_prefetched=False, packed_weight_l2=0,
    ):
        """Use the actual valid rows within the selected tile capacity."""
        cfg = self.cfg
        active_m = Int64(min(cfg.tile_m, max(0, valid_m)))
        if const_expr(resources is not None):
            packed_slots = resources.packed
            b_l1_slots = resources.b
        if packed_slots is None:
            packed_slots = make_packed_weight_slots(cfg)
        if const_expr(cfg.weight_layout == "nk_format29"):
            # The PR-528 import_fractal_nz ND alias whose logical shape IS
            # the NZ physical frame (E, K/64, N/16, 16, 32): a contiguous
            # byte stream in format-29 order.  Flattening to [E, N*K/2] and
            # slicing the expert gives the (K/64, N*32) view with manual
            # physical addressing.
            weight_bytes = weight_bytes.view(cfg.experts, cfg.n * cfg.k // 2)
            expert_bytes = weight_bytes[expert, None].view(cfg.k // 64, cfg.n * 32)
        elif const_expr(cfg.weight_layout == "nk_blaze"):
            # Plain ND panel matrix; physical addresses come from the manual
            # tile_view below, so the DSL layout engine stays out of the path.
            expert_bytes = weight_bytes[expert, None].view(cfg.n // 32, cfg.blaze_panel_bytes)
        else:
            expert_bytes = weight_bytes[expert, None].view(cfg.k // 32, cfg.k_block_bytes)
        packed_flat_slots = [reinterpret(slot, dtypes.uint8, shape=(cfg.packed_tile_bytes,)) for slot in packed_slots]
        if const_expr(resources is None):
            wide_u8_slots = [Buffer(MemLoc.UB, (cfg.tile_n, cfg.worker_tile_k), dtypes.uint8, data_format='nz') for _ in range(cfg.ub_depth)]
        else:
            wide_u8_slots = resources.wide_u8
        wide_slots = [reinterpret(slot, FP8, shape=(cfg.tile_n, cfg.worker_tile_k)) for slot in wide_u8_slots]
        if b_l1_slots is None:
            b_l1_slots = make_weight_l1_slots(cfg)
        if const_expr(resources is None):
            a_l1 = Channel(MemLoc.L1, (cfg.tile_m, cfg.a_window_k), FP8, depth=cfg.a_depth)
            sa_l1 = Channel(MemLoc.L1, (cfg.tile_m, 2 * cfg.scale_l1_groups), E8M0, depth=cfg.scale_depth, data_format='zn')
            sb_l1 = Channel(MemLoc.L1, (2 * cfg.scale_l1_groups, cfg.tile_n), E8M0, depth=cfg.scale_depth, data_format='nz')
            l0a = Channel(MemLoc.L0A, (cfg.tile_m, cfg.mmad_k), FP8, depth=cfg.cube_depth)
            l0b = Channel(MemLoc.L0B, (cfg.tile_n, cfg.mmad_k), FP8, depth=cfg.cube_depth)
            l0c = Channel(MemLoc.L0C, (cfg.tile_m, cfg.tile_n), dtypes.float32, depth=1)
        else:
            a_l1, sa_l1, sb_l1 = resources.a, resources.sa, resources.sb
            l0a, l0b, l0c = resources.l0a, resources.l0b, resources.l0c
        nd2nz = make_copy_engine(format_transform='nd2nz')
        eng_sa = make_copy_engine(format_transform='mx_scale_and')
        expert_scale = weight_scale[expert, None, None, None]
        if const_expr(cfg.scale_window_k == 0):
            # The shared lease reserves max-K capacity; each stage uses a compact
            # physical view of its own K, matching the copy and MTE1 scale layouts.
            sa_slot = reinterpret(sa_l1.produce(), shape=(active_m, 2 * cfg.scale_groups), stride=(2 * cfg.scale_groups, 1))
            mem_copy(sa_slot, sa[a_row_tile * cfg.tile_m:a_row_tile * cfg.tile_m + active_m, 0:cfg.scale_groups, 0:2], engine=eng_sa)
            sa_held = reinterpret(sa_l1.consume(), shape=(active_m, 2 * cfg.scale_groups), stride=(2 * cfg.scale_groups, 1))
            if const_expr(not b_scale_prefetched):
                self._copy_full_b_scale(expert_scale, sb_l1, n_tile, concat_halves)
            sb_held = reinterpret(sb_l1.consume(), shape=(2 * cfg.scale_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
        acc = reinterpret(l0c.produce(), shape=(active_m, cfg.tile_n), stride=(cfg.tile_n, 1))
        weight_lookahead = min(2, cfg.ub_depth, cfg.k_tiles * cfg.weight_parts_per_worker)
        if weight_writer_guard(cfg):
            for load in range_constexpr(weight_lookahead):
                self._copy_weight_to_ub(
                    expert_bytes,
                    packed_slots[(ub_start + load) % cfg.ub_depth],
                    n_tile,
                    load // cfg.weight_parts_per_worker,
                    load % cfg.weight_parts_per_worker,
                    expert=expert, concat_halves=concat_halves, l2_cache_ctl=packed_weight_l2,
                )
        a_windows = cfg.k // cfg.a_window_k
        a_lookahead = min(cfg.a_depth, a_windows)
        # Scale windows are queued before the matching A load. The two
        # scale slots and A prefetch cursor remain independent, including tails.
        span_k = min(cfg.k, cfg.scale_window_k or cfg.k)
        span_a_windows = span_k // cfg.a_window_k
        for preload in range_constexpr(a_lookahead):
            if const_expr(cfg.scale_window_k > 0 and preload % span_a_windows == 0):
                self._copy_scale_span_actual_m(sa, expert_scale, sa_l1, sb_l1,
                                      a_row_tile, n_tile, preload * cfg.a_window_k, concat_halves, active_m)
            self._copy_a_window_actual_m(a, a_l1, a_row_tile, preload, active_m)
        for a_window in range_constexpr(a_windows):
            if const_expr(cfg.scale_window_k > 0 and a_window % span_a_windows == 0):
                span_begin = a_window * cfg.a_window_k
                span_groups = min(span_k, cfg.k - span_begin) // 64
                sa_held = reinterpret(sa_l1.consume(), shape=(active_m, 2 * span_groups), stride=(2 * span_groups, 1))
                sb_held = reinterpret(sb_l1.consume(), shape=(2 * span_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
            a_held = reinterpret(a_l1.consume(), shape=(active_m, cfg.a_window_k), stride=(cfg.a_window_k, 1))
            for k_in_window in range_constexpr(cfg.a_tiles_per_window):
                k_tile = a_window * cfg.a_tiles_per_window + k_in_window
                slot = (b_start + k_tile) % cfg.b_depth
                # A single prologue AIV fills the K256 L1 slot in two K128 halves.
                for part in range_constexpr(cfg.weight_parts_per_worker):
                    slice_idx = k_tile * cfg.weight_parts_per_worker + part
                    ub_slot = (ub_start + slice_idx) % cfg.ub_depth
                    if weight_writer_guard(cfg):
                        widen_fp4_to_fp8(wide_u8_slots[ub_slot], packed_flat_slots[ub_slot], cfg.packed_tile_bytes, mode=cfg.widen_mode, layout=cfg.weight_layout,)
                        next_slice = slice_idx + weight_lookahead
                        if next_slice < cfg.k_tiles * cfg.weight_parts_per_worker:
                            next_ub = (ub_start + next_slice) % cfg.ub_depth
                            self._copy_weight_to_ub(
                                expert_bytes, packed_slots[next_ub], n_tile,
                                next_slice // cfg.weight_parts_per_worker,
                                next_slice % cfg.weight_parts_per_worker,
                                expert=expert, concat_halves=concat_halves, l2_cache_ctl=packed_weight_l2,
                            )
                        self._copy_weight_to_l1(wide_slots[ub_slot], b_l1_slots[slot], part)
                for step in range_constexpr(cfg.base_k_steps):
                    base_step = (k_tile * cfg.base_k_steps + step) % (span_k // cfg.mmad_k)
                    window_step = k_in_window * cfg.base_k_steps + step
                    mem_copy(
                        reinterpret(l0a.produce(), shape=(active_m, cfg.mmad_k), stride=(cfg.mmad_k, 1)),
                        a_held[0:active_m, window_step * cfg.mmad_k:(window_step + 1) * cfg.mmad_k],
                        mx_scale=sa_held[0:active_m, base_step * 2 * cfg.base_k_scale_groups:(base_step + 1) * 2 * cfg.base_k_scale_groups],
                    )
                    mem_copy(
                        l0b.produce(),
                        tile_view(b_l1_slots[slot], (cfg.tile_n, cfg.mmad_k), (0, step)),
                        mx_scale=tile_view(sb_held, (2 * cfg.base_k_scale_groups, cfg.tile_n), (base_step, 0)),
                    )
                    matmul(acc, reinterpret(l0a.consume(), shape=(active_m, cfg.mmad_k), stride=(cfg.mmad_k, 1)), l0b.consume(), init=k_tile == 0 and step == 0, mx_mode=True)
            next_a = a_window + a_lookahead
            if const_expr(next_a < a_windows):
                # Queue the future scale span before future A, as in ASC.
                if const_expr(cfg.scale_window_k > 0 and next_a % span_a_windows == 0):
                    self._copy_scale_span_actual_m(sa, expert_scale, sa_l1, sb_l1,
                                          a_row_tile, n_tile, next_a * cfg.a_window_k, concat_halves, active_m)
                self._copy_a_window_actual_m(a, a_l1, a_row_tile, next_a, active_m)
        acc_read = reinterpret(l0c.consume(), shape=(active_m, cfg.tile_n), stride=(cfg.tile_n, 1))
        row_begin = out_row_tile * cfg.tile_m
        col_begin = n_tile * cfg.tile_n
        mem_copy(out[row_begin:row_begin + active_m, col_begin:col_begin + cfg.tile_n], acc_read,
                 deq_scale=64.0 if cfg.widen_mode == 'unbiased' else 1.0)

    @jit
    def prefetch_full_b_scale(self, weight_scale, resources, expert, n_tile, *, concat_halves):
        """Issue the immutable B scales without consuming the GMM A operand."""
        self._copy_full_b_scale(weight_scale[expert, None, None, None], resources.sb, n_tile, concat_halves)

    @jit
    def _copy_full_b_scale(self, expert_scale, sb_l1, n_tile, concat_halves):
        cfg = self.cfg
        eng_sb = make_copy_engine(format_transform='mx_scale_bdn')
        sb_slot = reinterpret(sb_l1.produce(), shape=(2 * cfg.scale_groups, cfg.tile_n), stride=(cfg.tile_n, 1))
        if const_expr(concat_halves):
            half_n = cfg.tile_n // 2
            half_tiles = (cfg.n // 2) // half_n
            for half in range_constexpr(2):
                mem_copy(tile_view(sb_slot, (2 * cfg.scale_groups, half_n), (0, half)),
                         tile_view(expert_scale, (half_n, cfg.scale_groups, 2), (n_tile + half * half_tiles, 0, 0)),
                         engine=eng_sb)
        else:
            mem_copy(sb_slot, tile_view(expert_scale, (cfg.tile_n, cfg.scale_groups, 2), (n_tile, 0, 0)), engine=eng_sb)

    @jit
    def _copy_a_window_actual_m(self, a, a_l1, a_row_tile, window, active_m):
        cfg = self.cfg
        row_begin = a_row_tile * cfg.tile_m
        k_begin = window * cfg.a_window_k
        target = reinterpret(a_l1.produce(), shape=(active_m, cfg.a_window_k), stride=(cfg.a_window_k, 1))
        mem_copy(target, a[row_begin:row_begin + active_m, k_begin:k_begin + cfg.a_window_k],
                 engine=make_copy_engine(format_transform='nd2nz'))

    @jit
    def _copy_scale_span_actual_m(self, sa, expert_scale, sa_l1, sb_l1, a_row_tile, n_tile, k_begin, concat_halves, active_m):
        cfg = self.cfg
        span_k = min(cfg.scale_window_k or cfg.k, cfg.k - k_begin)
        groups = span_k // 64
        first = k_begin // 64
        # Expert indexing retains a leading singleton dimension.
        expert_scale = expert_scale.view(cfg.n, cfg.scale_groups, 2)
        sa_write = reinterpret(sa_l1.produce(), shape=(active_m, 2 * groups), stride=(2 * groups, 1))
        mem_copy(sa_write, sa[a_row_tile * cfg.tile_m:a_row_tile * cfg.tile_m + active_m, first:first + groups, 0:2],
                 engine=make_copy_engine(format_transform='mx_scale_and'))
        sb_write = reinterpret(sb_l1.produce(), shape=(2 * groups, cfg.tile_n), stride=(cfg.tile_n, 1))
        if const_expr(concat_halves):
            half_n = cfg.tile_n // 2
            for half in range_constexpr(2):
                n_begin = n_tile * half_n + half * (cfg.n // 2)
                mem_copy(tile_view(sb_write, (2 * groups, half_n), (0, half)),
                         expert_scale[n_begin:n_begin + half_n, first:first + groups, 0:2],
                         engine=make_copy_engine(format_transform='mx_scale_bdn'))
        else:
            n_begin = n_tile * cfg.tile_n
            mem_copy(sb_write, expert_scale[n_begin:n_begin + cfg.tile_n, first:first + groups, 0:2],
                     engine=make_copy_engine(format_transform='mx_scale_bdn'))

    @jit
    def stage(self, a: Tensor, sa: Tensor, weight_bytes: Tensor, weight_scale: Tensor, group_list: Tensor, out: Tensor):
        """Distribute every N tile, including grids larger than block_dim."""
        cfg = self.cfg
        core = get_block_idx()
        start_core = Int32(0)
        for expert in dsl_range(cfg.experts):
            rows = group_list[expert]
            if rows > 0:
                for m0 in dsl_range(0, rows, cfg.tile_m):
                    logical_core = ((core - start_core + cfg.block_dim) % cfg.block_dim)
                    row_tile = (expert * cfg.rows_per_expert + m0) // cfg.tile_m
                    for n_tile in dsl_range(logical_core, cfg.n_tiles, cfg.block_dim):
                        self.stage_tensor_job(a, sa, weight_bytes, weight_scale, out, expert=expert, a_row_tile=row_tile, out_row_tile=row_tile, n_tile=n_tile)
                    start_core = (start_core + cfg.n_tiles) % cfg.block_dim
        vec_sync_all()

    @kernel
    def kernel(self, a: Tensor, sa: Tensor, weight_bytes: Tensor, weight_scale: Tensor, group_list: Tensor, out: Tensor):
        self.stage(a, sa, weight_bytes, weight_scale, group_list, out)

    @host
    def run(self, a, sa, weight_bytes, weight_scale, group_list, out):
        self.kernel[self.cfg.block_dim](a, sa, weight_bytes, weight_scale, group_list, out)

    @jit
    def _copy_scale_span(self, sa, expert_scale, sa_l1, sb_l1, a_row_tile, n_tile, k_begin, concat_halves):
        cfg = self.cfg
        span_k = min(cfg.scale_window_k or cfg.k, cfg.k - k_begin)
        groups = span_k // 64
        first = k_begin // 64
        # Expert indexing retains a leading singleton dimension.
        expert_scale = expert_scale.view(cfg.n, cfg.scale_groups, 2)
        sa_write = reinterpret(sa_l1.produce(), shape=(cfg.tile_m, 2 * groups), stride=(2 * groups, 1))
        mem_copy(sa_write, sa[a_row_tile * cfg.tile_m:(a_row_tile + 1) * cfg.tile_m, first:first + groups, 0:2],
                 engine=make_copy_engine(format_transform='mx_scale_and'))
        sb_write = reinterpret(sb_l1.produce(), shape=(2 * groups, cfg.tile_n), stride=(cfg.tile_n, 1))
        if const_expr(concat_halves):
            half_n = cfg.tile_n // 2
            for half in range_constexpr(2):
                n_begin = n_tile * half_n + half * (cfg.n // 2)
                mem_copy(tile_view(sb_write, (2 * groups, half_n), (0, half)),
                         expert_scale[n_begin:n_begin + half_n, first:first + groups, 0:2],
                         engine=make_copy_engine(format_transform='mx_scale_bdn'))
        else:
            n_begin = n_tile * cfg.tile_n
            mem_copy(sb_write, expert_scale[n_begin:n_begin + cfg.tile_n, first:first + groups, 0:2],
                     engine=make_copy_engine(format_transform='mx_scale_bdn'))

    @jit
    def _copy_weight_to_ub(self, expert_bytes, packed, n_tile, k_tile, part=0, expert=0, concat_halves=False,
                           l2_cache_ctl=0):
        """Gather one worker's packed W4 slice with one MTE2 descriptor."""
        cfg = self.cfg
        half = part * cfg.weight_workers + get_subblock_id()
        if const_expr(concat_halves):
            # Alternate gate128/up128 for each K32 row in one 2-D DMA.
            # The compact UB byte order is exactly one logical N256 tile.
            concat_source = expert_bytes.view(cfg.k // 32 * 2, cfg.k_block_bytes // 2)
            destination = reinterpret(packed, shape=(cfg.worker_k_blocks * 2, cfg.cell_bytes // 2), stride=(cfg.cell_bytes // 2, 1))
            mem_copy(destination, tile_view(concat_source, (cfg.worker_k_blocks * 2, cfg.cell_bytes // 2),
                                            (k_tile * 2 + half, n_tile)), l2_cache_ctl=l2_cache_ctl)
            return
        if const_expr(cfg.weight_layout == "nk_format29"):
            # The weight_bytes view holds the format-29 byte order (the
            # PR-528 import alias of the native NZ storage).  One worker
            # K-half slot = two 512B-block rows of 8 KiB (16 N-blocks of
            # 16n x 32B each, contiguous), i.e. a single 2D strided MTE2 in
            # the format50 lowering class.  tile_view offsets are in TILE
            # units: the tile IS the 2-row K-half, so the row offset is the
            # run index (k_tile*2+half) itself -- NOT times 2.
            mem_copy(
                packed,
                tile_view(
                    expert_bytes,
                    (2, cfg.tile_n * 32),
                    (k_tile * 2 + half, n_tile),
                ),
                l2_cache_ctl=l2_cache_ctl,
            )
            return
        if const_expr(cfg.weight_layout == "nk_blaze"):
            # ND panel matrix, one 2D strided MTE2 in the format50 lowering
            # class: 8 panel rows (row = one K-half run of
            # blaze_fractals_per_run*256B), row pitch 16*K bytes.  tile_view
            # offsets are in TILE units: the row offset counts 8-panel tiles,
            # so it is the n_tile index itself (NOT n_tile*panels_per_tile --
            # that overshoots 8x, verified the hard way).
            mem_copy(
                packed,
                tile_view(
                    expert_bytes,
                    (cfg.panels_per_tile, cfg.blaze_run_bytes),
                    (n_tile, k_tile * 2 + half),
                ),
                l2_cache_ctl=l2_cache_ctl,
            )
            return
        mem_copy(packed, tile_view(expert_bytes, (cfg.worker_k_blocks, cfg.cell_bytes),
                                   (k_tile * 2 + half, n_tile)), l2_cache_ctl=l2_cache_ctl)

    @jit
    def _copy_weight_to_l1(self, wide, b_l1_slot, part=0):
        """Publish widened W8 after its L1 slot has been consumed by MTE1."""
        cfg = self.cfg
        half = part * cfg.weight_workers + get_subblock_id()
        vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
        vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
        mem_copy(tile_view(b_l1_slot, (cfg.tile_n, cfg.worker_tile_k), (0, half)), wide,)


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ceil_align(v, a):
    return (v + a - 1) // a * a


def _floor_align(v, a):
    return v // a * a


def _aligned_divisor(value, align, extent, what):
    """Largest align-aligned divisor of extent not above value."""
    candidate = _floor_align(value, align)
    while candidate >= align:
        if extent % candidate == 0:
            return candidate
        candidate -= align
    raise ValueError(f"no {align}-aligned divisor of {what}={extent} <= {value}; the " "QBMMV3 plan would need edge-tile paths this stage does not port")


@dataclass(frozen=True)
class QbmmMxPlan:
    """QBMMV3 arch35 host decision for one MX GEMM."""
    tile_m: int
    tile_n: int
    base_k: int
    k_l1: int
    scale_k_l1: int
    l1_buffers: int
    l0c_depth: int
    m_tiles: int
    n_tiles: int

    @property
    def tasks(self):
        return self.m_tiles * self.n_tiles

    @property
    def scale_span_len(self):
        """E8M0 bytes per scale span row (scaleKL1 window)."""
        return (self.scale_k_l1 // 64) * MX_SCALE_PAIR

    @property
    def span_windows(self):
        """Data windows covered by one scale span (scaleKIter)."""
        return self.scale_k_l1 // self.k_l1

    @property
    def scale_l0_len(self):
        return (self.base_k // 64) * MX_SCALE_PAIR


def _calc_used_l1(tile_m, tile_n, k_l1, scale_k_l1, buffers):
    # SelectMxL1Plan::CalcUsedL1Size (no bias, 1-byte MX operands).
    size = tile_n * k_l1 * buffers
    size += tile_n * _ceil_div(scale_k_l1, MX_GROUP_SIZE) * MX_SCALE_PAIR
    size += tile_m * k_l1 * buffers
    size += tile_m * _ceil_div(scale_k_l1, MX_GROUP_SIZE) * MX_SCALE_PAIR
    return size


def plan_qbmm_mx(m, n, k, cores, hardware, *, tile_n_hint=0):
    """Port of arch35 MX host tiling for transA=False/transB=True FP8."""
    if any(v <= 0 for v in (m, n, k, cores)):
        raise ValueError("QBMM MX dimensions must be positive")
    if not hardware.available:
        raise RuntimeError("QBMM MX tiling requires CANN platform information; " "get_mem_size/get_platform_info returned an unavailable snapshot")
    l1_bytes = hardware.l1_bytes
    l0a_bytes = hardware.l0a_bytes
    l0c_bytes = hardware.l0c_bytes

    # BaseBlockCalculator::ComputeBaseBlockDefault
    base_m = _ceil_align(min(m, 256), 16)
    base_n = _ceil_align(min(n, 256), 16)
    base_k = _ceil_align(min(128, k), 64)

    # OptimizeBaseBlockForCoreUtilization -> AdjustBaseBlockDefault
    ori_block = _ceil_div(m, base_m) * _ceil_div(n, base_n)
    if ori_block < cores:
        base_m_align = base_n_align = 16
        base_k_align = 128
        m_maxtile = _ceil_div(m, base_m_align)
        n_maxtile = _ceil_div(n, base_n_align)
        temp_m, temp_n = base_m, base_n
        core_num_mn = cores
        if m_maxtile * n_maxtile >= core_num_mn:
            m_core = _ceil_div(m, base_m)
            n_core = _ceil_div(n, base_n)
            if m_maxtile < n_maxtile or (m_maxtile == n_maxtile and base_n_align == 16):
                temp_m = _ceil_align(_ceil_div(m, m_core), 16)
                m_core = _ceil_div(m, temp_m)
                n_core = core_num_mn // m_core
                temp_n = _ceil_align(_ceil_div(n, n_core), 16)
            else:
                temp_n = _ceil_align(_ceil_div(n, n_core), 16)
                n_core = _ceil_div(n, temp_n)
                m_core = core_num_mn // n_core
                temp_m = _ceil_align(_ceil_div(m, m_core), 16)
            while (temp_n >= temp_m * 2 and n_core < core_num_mn // 2 and temp_n != base_n_align):
                n_core *= 2
                m_core = core_num_mn // n_core
                temp_m = _ceil_align(_ceil_div(m, m_core), 16)
                temp_n = _ceil_align(_ceil_div(n, n_core), 16)
                m_core = _ceil_div(m, temp_m)
                n_core = _ceil_div(n, temp_n)
            while (temp_m >= temp_n * 2 and m_core < core_num_mn // 2 and temp_m != base_m_align):
                m_core *= 2
                n_core = core_num_mn // m_core
                temp_m = _ceil_align(_ceil_div(m, m_core), 16)
                temp_n = _ceil_align(_ceil_div(n, n_core), 16)
                m_core = _ceil_div(m, temp_m)
                n_core = _ceil_div(n, temp_n)
            # TrySwapBaseMNForMxFalseTrue is a transposition no-op here.
            k_value_align = _ceil_align(k, base_k_align)
            k_value_max = (l0a_bytes // 2) // max(temp_m, temp_n)
            if k_value_max >= base_k_align:
                base_m, base_n = temp_m, temp_n
                base_k = min(k_value_align, _floor_align(k_value_max, base_k_align))

    # Host shrinks ragged edge tiles at run time; snap base blocks to exact axis divisors.
    base_m = _aligned_divisor(base_m, 16, m, "M")
    # B is consumed from the [K, N] NZ carrier: tile_n sits on the NZ fractal
    # minor axis, and the fp8 view pads that axis to the 64-element MX group
    # (2x C0=32 fractals), so the N tile leaf must be 64-aligned or the u8
    # slot (exact tile_n*k_l1 bytes) cannot host the reinterpreted fp8 view.
    base_n = _aligned_divisor(base_n, 64, n, "N")
    # Optional geometry experiment: keep the existing L1/K planner and require
    # an exact NZ-minor divisor. This changes no scale or accumulation math.
    if type(tile_n_hint) is not int or tile_n_hint < 0:
        raise ValueError("tile_n_hint must be a non-negative integer")
    if tile_n_hint:
        if tile_n_hint % 64 or n % tile_n_hint:
            raise ValueError("tile_n_hint must be a 64-aligned exact N divisor")
        base_n = tile_n_hint
    base_k = _aligned_divisor(base_k, 64, k, "K")

    # OptimizeBaseBlockForLoadBalance only rewrites multi-round grids.

    # L1TilingDataCalculator::ComputeL1TilingDefault (MX branch)
    base_a = base_m * base_k
    base_b = base_n * base_k
    scale_kl1_est = min(k, ESTIMATED_SCALE_K)
    base_ab = base_a + base_b
    base_scale = base_m + base_n
    scale_l1 = base_scale * _ceil_div(scale_kl1_est, 64) * MX_SCALE_PAIR * 2
    depth = 1
    while depth * base_ab + scale_l1 <= l1_bytes:
        depth *= 2
        k_l1_probe = depth // 2 * base_k
        if k_l1_probe > scale_kl1_est:
            scale_kl1_est = k_l1_probe
            scale_l1 = (base_scale * _ceil_div(scale_kl1_est, 64) * MX_SCALE_PAIR * 2)
    depth = 1 if depth == 1 else depth // 2
    # CalStepKs (MX caps stepK at 4)
    step_ka = step_kb = depth // 2
    if step_ka * base_k > k:
        step_ka = _ceil_div(k, base_k)
    if step_kb * base_k > k:
        step_kb = _ceil_div(k, base_k)
    step_ka = min(step_ka, 4)
    step_kb = min(step_kb, 4)
    # This stage is statically tiled; shrink stepK to a divisor position.
    while step_ka > 1 and k % (step_ka * base_k):
        step_ka -= 1
    while step_kb > 1 and k % (step_kb * base_k):
        step_kb -= 1
    if step_ka == 0 or step_kb == 0:
        raise ValueError("no L1 depth for even one base-K block")
    depth_ka = step_ka * 2
    depth_kb = step_kb * 2
    # CalScaleFactors
    left_l1 = l1_bytes - (depth_ka * base_a + depth_kb * base_b)
    step_k = min(step_ka, step_kb)
    k_l1 = step_k * base_k
    scale_group_l1 = (base_m + base_n) * MX_SCALE_PAIR * 2
    max_scale_kl1_by_l1 = left_l1 // scale_group_l1 * 64
    scale_kl1 = min(max_scale_kl1_by_l1, _ceil_align(k, k_l1))
    scale_kl1 = scale_kl1 // k_l1 * k_l1
    if scale_kl1 == 0:
        raise ValueError("insufficient L1 for the MX scale buffer")

    # AdaptiveSlidingWindowMXBasicAPITiling::SelectMxL1Plan
    def half_k_fallback(s_kl1, k_l1_v):
        if s_kl1 % ESTIMATED_SCALE_K == 0:
            return s_kl1
        half_k = _ceil_div(k, 2)
        if half_k < s_kl1 < k:
            adj = _ceil_align(half_k, k_l1_v)
            s_kl1 = adj if adj < s_kl1 else s_kl1
        return s_kl1

    def with_full_cover(s_kl1, k_l1_v, buffers):
        full_cover = _ceil_align(k, k_l1_v)
        if full_cover > s_kl1 and _calc_used_l1(base_m, base_n, k_l1_v, full_cover, buffers) <= l1_bytes:
            return full_cover
        return s_kl1

    params_scale = half_k_fallback(scale_kl1, k_l1)
    chosen = None
    if _calc_used_l1(base_m, base_n, k_l1, params_scale, 4) <= l1_bytes:
        chosen = (k_l1, 4)
    else:
        two_buf_over_k = k_l1 * 2 < k
        can_reduce = (two_buf_over_k and step_k in (3, 4) and k % 128 == 0 and (2 * base_k) % 256 == 0 and k % (2 * base_k) == 0)
        if can_reduce:
            k_l1_two = 2 * base_k
            s_two = half_k_fallback(scale_kl1, k_l1_two)
            if _calc_used_l1(base_m, base_n, k_l1_two, s_two, 4) <= l1_bytes:
                chosen = (k_l1_two, 4)
        if chosen is None and _calc_used_l1(base_m, base_n, k_l1, params_scale, 3) <= l1_bytes:
            chosen = (k_l1, 3)
    if chosen is None:
        chosen = (k_l1, 2)
    k_l1, buffers = chosen
    scale_kl1 = with_full_cover(params_scale, k_l1, buffers)
    # Span cursor needs spans that tile K exactly.
    while scale_kl1 > k_l1 and k % scale_kl1:
        scale_kl1 -= k_l1

    l0c_depth = 2 if base_m * base_n * 4 * 2 <= l0c_bytes else 1
    return QbmmMxPlan(
        tile_m=base_m, tile_n=base_n, base_k=base_k,
        k_l1=k_l1, scale_k_l1=scale_kl1, l1_buffers=buffers,
        l0c_depth=l0c_depth,
        m_tiles=_ceil_div(m, base_m),
        n_tiles=_ceil_div(n, base_n),
    )


class QbmmMxMatmul:
    """One statically tiled ND-activation/NZ-weight MX matmul, QBMMV3-style."""

    def __init__(self, *, m_capacity, n, k, block_dim, cores=None, hardware=None, tile_n_hint=0, k_l1_hint=0, l1_buffers_hint=0):
        if any(type(v) is not int or v <= 0 for v in (m_capacity, n, k, block_dim)):
            raise ValueError("QBMM MX dimensions must be positive integers")
        if cores is None:
            cores = block_dim
        hardware = hardware if hardware is not None else platform_hardware()
        if not hardware.available:
            raise RuntimeError("QBMM MX tiling requires CANN platform information; " "get_mem_size/get_platform_info returned an unavailable " "snapshot")
        plan = plan_qbmm_mx(m_capacity, n, k, cores, hardware, tile_n_hint=tile_n_hint)
        if type(k_l1_hint) is not int or type(l1_buffers_hint) is not int:
            raise ValueError("QBMM MX window hints must be integers")
        if bool(k_l1_hint) != bool(l1_buffers_hint):
            raise ValueError("QBMM MX K window and depth hints must be specified together")
        if k_l1_hint or l1_buffers_hint:
            if (k_l1_hint < plan.base_k or k_l1_hint % plan.base_k
                    or k % k_l1_hint or plan.scale_k_l1 % k_l1_hint
                    or not 2 <= l1_buffers_hint <= 4):
                raise ValueError("QBMM MX window hints must exactly cover K and the scale span")
            # Retain the same MMAD K order and scale span; only panel size and
            # automatic Channel rotation change. Physical L1/L0 checks follow.
            from dataclasses import replace
            plan = replace(plan, k_l1=k_l1_hint, l1_buffers=l1_buffers_hint)
        if _calc_used_l1(plan.tile_m, plan.tile_n, plan.k_l1, plan.scale_k_l1, plan.l1_buffers) > hardware.l1_bytes:
            raise ValueError("QBMM MX plan exceeds L1")
        if (max(plan.tile_m, plan.tile_n) * plan.base_k * 2 > hardware.l0a_bytes or max(plan.tile_m, plan.tile_n) * plan.base_k * 2 > hardware.l0b_bytes):
            raise ValueError("QBMM MX plan exceeds L0A/L0B")
        if (plan.l0c_depth > 1 and plan.tile_m * plan.tile_n * 4 * 2 > hardware.l0c_bytes):
            raise ValueError("QBMM MX plan exceeds L0C")
        self.plan = plan
        self.m_capacity = m_capacity
        self.n = n
        self.k = k
        self.block_dim = block_dim
        self.cores = cores

    @jit
    def _load_window(self, a_q, b_q, l1_a, l1_b, m_tile, n_tile, w):
        # A then B per window; scales follow their own span cursor.
        mem_copy(l1_a.produce(), tile_slice(a_q, (self.plan.tile_m, self.plan.k_l1), (m_tile, w)), engine=make_copy_engine(format_transform='nd2nz'))
        mem_copy(l1_b.produce(), tile_slice(b_q, (self.plan.k_l1, self.plan.tile_n), (w, n_tile)))

    @jit
    def _run_span(self, span, a_q, a_scale, b_q, b_scale, l1_a, l1_b, l1_sa, l1_sb, l0a, l0b, acc_valid, m_tile, n_tile):
        """Load one scaleKL1 span and run its data windows."""
        p = self.plan
        scale_a_copy = make_copy_engine(format_transform='mx_scale_and')
        scale_b_copy = make_copy_engine(format_transform='mx_scale_bnd')
        windows = self.k // p.k_l1
        steps = p.k_l1 // p.base_k
        lookahead = min(p.l1_buffers - 1, windows)
        span_groups = p.scale_k_l1 // 64

        # tile_slice offsets are tile indices: span indexes the span_groups-wide middle dimension directly.
        mem_copy(l1_sa.produce(), tile_slice(a_scale, (p.tile_m, span_groups, MX_SCALE_PAIR), (m_tile, span, 0)), engine=scale_a_copy)
        mem_copy(l1_sb.produce(), tile_slice(b_scale, (span_groups, p.tile_n, MX_SCALE_PAIR), (span, n_tile, 0)), engine=scale_b_copy)
        sa_read = l1_sa.consume()
        sb_read = l1_sb.consume()
        for local_w in range_constexpr(p.span_windows):
            w = span * p.span_windows + local_w
            if const_expr(w + lookahead < windows):
                self._load_window(a_q, b_q, l1_a, l1_b, m_tile, n_tile, w + lookahead)
            a_read = l1_a.consume()
            b_read = reinterpret(l1_b.consume(), dtypes.float8_e4m3fn, shape=(p.k_l1, p.tile_n), data_format='nz')
            for step in range_constexpr(steps):
                # tile_slice offsets are tile indices, not elements.
                pair = local_w * steps + step
                sa_l0 = tile_slice(sa_read, (p.tile_m, p.scale_l0_len), (0, pair))
                sb_l0 = tile_slice(sb_read, (p.scale_l0_len, p.tile_n), (pair, 0))
                mem_copy(l0a.produce(), tile_slice(a_read, (p.tile_m, p.base_k), (0, step)), mx_scale=sa_l0)
                mem_copy(l0b.produce(), tile_slice(b_read, (p.base_k, p.tile_n), (step, 0)), mx_scale=sb_l0, transpose=True)
                matmul(acc_valid, l0a.consume(), l0b.consume(), init=w == 0 and step == 0, mx_mode=True)

    @jit
    def prefetch_first_b(self, b_q):
        """Issue the first output tile's existing B lookahead on each active AIC."""
        p = self.plan
        buffers = Channel(MemLoc.L1, (p.k_l1, p.tile_n), dtypes.uint8, depth=p.l1_buffers, data_format='nz')
        first = get_block_idx()
        if first < p.tasks:
            n_tile = first % p.n_tiles
            lookahead = min(p.l1_buffers - 1, self.k // p.k_l1)
            for w in range_constexpr(lookahead):
                mem_copy(buffers.produce(), tile_slice(b_q, (p.k_l1, p.tile_n), (w, n_tile)))
        return buffers

    @jit
    def run(self, a_q, a_scale, b_q, b_scale, output, *, prefetched_b=None):
        """Compute output = dequant(a_q) @ dequant(b_q) with b_q in [K, N] NZ."""
        p = self.plan
        nd2nz = make_copy_engine(format_transform='nd2nz')
        scale_a_copy = make_copy_engine(format_transform='mx_scale_and')
        scale_b_copy = make_copy_engine(format_transform='mx_scale_bnd')
        fix = make_copy_engine()

        l1_a = Channel(MemLoc.L1, (p.tile_m, p.k_l1), dtypes.float8_e4m3fn, depth=p.l1_buffers, data_format='nz')
        l1_b = prefetched_b
        if const_expr(prefetched_b is None):
            l1_b = Channel(MemLoc.L1, (p.k_l1, p.tile_n), dtypes.uint8, depth=p.l1_buffers, data_format='nz')
        # One scaleKL1 span per slot with an independent cursor.
        l1_sa = Channel(MemLoc.L1, (p.tile_m, p.scale_span_len), dtypes.float8_e8m0, depth=2, data_format='zn')
        l1_sb = Channel(MemLoc.L1, (p.scale_span_len, p.tile_n), dtypes.float8_e8m0, depth=2, data_format='nz')
        l0a = Channel(MemLoc.L0A, (p.tile_m, p.base_k), dtypes.float8_e4m3fn, depth=2)
        l0b = Channel(MemLoc.L0B, (p.tile_n, p.base_k), dtypes.float8_e4m3fn, depth=2)
        l0c = Channel(MemLoc.L0C, (p.tile_m, p.tile_n), dtypes.float32, depth=p.l0c_depth)

        windows = self.k // p.k_l1
        spans = windows // p.span_windows
        lookahead = min(p.l1_buffers - 1, windows)

        for task in dsl_range(get_block_idx(), p.tasks, self.block_dim):
            m_tile = task // p.n_tiles
            n_tile = task % p.n_tiles
            m0 = m_tile * p.tile_m
            valid_m = min(p.tile_m, self.m_capacity - m0)

            acc = l0c.produce()
            acc_valid = reinterpret(acc, shape=(valid_m, p.tile_n), stride=(p.tile_n, 1))

            if const_expr(prefetched_b is None):
                for w in range_constexpr(lookahead):
                    self._load_window(a_q, b_q, l1_a, l1_b, m_tile, n_tile, w)
            else:
                if task == get_block_idx():
                    for w in range_constexpr(lookahead):
                        mem_copy(l1_a.produce(), tile_slice(a_q, (p.tile_m, p.k_l1), (m_tile, w)), engine=nd2nz)
                else:
                    for w in range_constexpr(lookahead):
                        self._load_window(a_q, b_q, l1_a, l1_b, m_tile, n_tile, w)
            for span in range_constexpr(spans):
                self._run_span(span, a_q, a_scale, b_q, b_scale, l1_a, l1_b, l1_sa, l1_sb, l0a, l0b, acc_valid, m_tile, n_tile)

            mem_copy(tile_slice(output, (p.tile_m, p.tile_n), (m_tile, n_tile)), acc_valid, engine=fix)


__all__ = [
    'FORMAT50_CELL_BYTES', 'FORMAT50_CELL_K', 'FORMAT50_CELL_N',
    'BLAZE_PANEL_N', 'BLAZE_FRACTAL_K', 'BLAZE_FRACTAL_BYTES',
    'format50_cells', 'format50_expert_bytes', 'format50_pack',
    'blaze_expert_bytes', 'blaze_pack',
    'LANES_B8', 'E2M1_VALUES', 'UNBIASED_EXPONENT_SHIFT',
    'widen_fp4_to_fp8', 'BLOCK_DIM', 'EXPERT_ALIGNMENT', 'GMM_KINDS',
    'GMM_SPECS', 'M_CAPACITY_CLASSES', 'M_TILE_ROWS', 'ROUTED_EXPERTS',
    'ROUTED_EXPERTS_PER_RANK', 'routed_experts_per_rank',
    'SUPPORTED_BATCH_SIZES', 'SUPPORTED_EP_WORLD_SIZES',
    'TARGET_EP_WORLD_SIZE', 'TOP_K', 'GmmKindSpec', 'GmmTilePolicy',
    'MTile', 'RoutedGmmCompileKey', 'RoutedGmmGeometry', 'RoutedGmmTiling',
    'RuntimeMPlan', 'TileResourceUsage', 'align_up', 'ceil_div',
    'classify_m_tail', 'get_gmm_spec', 'plan_runtime_m',
    'StandaloneGmmConfig', 'StandaloneMxfp4Gmm', 'make_packed_weight_slots',
    'make_weight_l1_slots', 'QbmmMxMatmul', 'QbmmMxPlan', 'plan_qbmm_mx',
]
