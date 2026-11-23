# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""Quantization, normalization and activation helpers for MegaMoE."""

from __future__ import annotations

from src.api082_compat import Buffer, Channel, mem_copy, reinterpret

import math

from cannbotdsl import const_expr, dtypes, jit, range_constexpr, range as dsl_range, vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_block_num

from cannbotdsl.ops.reg import (
    PackMode, UnpackMode, full_mask, update_mask,
    vadd, vadds, vcast, vgts as vcmp_gt_scalar, vdiv, vdups as vdup_scalar,
    vload, vload_broadcast as vload_brc, vload_unpack, vmaxs, vmem_bar,
    vmul, vmuls, vreduce_sum, vselect, vsqrt,
    vstore, vstore_first, vstore_pack, vdup as vdup_lane0,
)
from cannbotdsl.ops.reg import RoundingMode
from cannbotdsl.ops.sync import PIPE, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import MemLoc, Tensor, tile_slice
from src.api082_compat import tile_view

# MX online quantization constants
MX_BLOCK = 32
CHUNK_B16 = 256
BLOCKS_PER_CHUNK = CHUNK_B16 // MX_BLOCK
BF16_EXP_MASK = 32640
BF16_EXP_SHIFT = 7
E4M3_EMAX = 8
E4M3_MAX = 448.0
E8M0_NAN = 255
F32_EXP_SHIFT = 23
F32_RECIP_BIAS = 262
F32_NAN_BITS = 2139160576
LANES_B32 = 64
LANES_B16 = 128

# RMSNorm kernel constants
VL = 64
FULL_LOAD_R_MAX = 16384
COL_TILE_CAP = 4096
COL_TILE_CAP_LARGE = 8192
DICHOTOMY_ADD_COEFF = 2
RETAINED_SIZE_1K = 2 * 1024
DOUBLE_BUFFER_NUM = 2
X_REDUCE_TMP_NUM = 1
MULTI_FACTOR_2 = 2
FLOAT_BYTE_SIZE = 4
UB_SIZE = 192 * 1024
_F32_MAX = float.fromhex('0x1.fffffep+127')

# SiTU + MX wave constants
CHANNEL_DEPTH = 2


# SiTU activation helpers
def reciprocal(x, *, mask):
    """1 / x."""
    ones = rr.vdups(1.0, x.dtype, mask=mask)
    return rr.vdiv(ones, x, mask=mask)


def rsqrt(x, *, mask):
    """1 / sqrt(x)."""
    ones = rr.vdups(1.0, x.dtype, mask=mask)
    return rr.vdiv(ones, rr.vsqrt(x, mask=mask), mask=mask)


def sigmoid(x, *, mask):
    """1 / (1 + exp(-x))."""
    negated = rr.vmuls(x, -1.0, mask=mask)
    denominator = rr.vadds(rr.vexp(negated, mask=mask), 1.0, mask=mask)
    ones = rr.vdups(1.0, x.dtype, mask=mask)
    return rr.vdiv(ones, denominator, mask=mask)


def tanh(z, *, mask):
    """2 / (1 + exp(-2z)) - 1."""
    negated = rr.vmuls(z, -2.0, mask=mask)
    denominator = rr.vadds(rr.vexp(negated, mask=mask), 1.0, mask=mask)
    twos = rr.vdups(2.0, z.dtype, mask=mask)
    return rr.vadds(rr.vdiv(twos, denominator, mask=mask), -1.0, mask=mask)


def _scaled_tanh(x, scale, *, mask):
    """``scale * tanh(x / scale)`` as ``2s/(1+exp(-2x/s)) - s``."""
    negated = rr.vmuls(x, -2.0 / scale, mask=mask)
    denominator = rr.vadds(rr.vexp(negated, mask=mask), 1.0, mask=mask)
    numerator = rr.vdups(2.0 * scale, x.dtype, mask=mask)
    return rr.vadds(rr.vdiv(numerator, denominator, mask=mask), -scale, mask=mask)


def situ_gate(gate, beta, *, mask):
    """``beta * tanh(gate / beta) * sigmoid(gate)``."""
    compressed = _scaled_tanh(gate, beta, mask=mask)
    negated = rr.vmuls(gate, -1.0, mask=mask)
    sigmoid_denominator = rr.vadds(rr.vexp(negated, mask=mask), 1.0, mask=mask)
    return rr.vdiv(compressed, sigmoid_denominator, mask=mask)


def situ_up(up, alpha, *, mask):
    """``alpha * tanh(up / alpha)``."""
    return _scaled_tanh(up, alpha, mask=mask)


def round_to_bf16(x, *, mask):
    """f32 -> bf16 -> f32 round trip."""
    if x.dtype != dtypes.float32 and str(x.dtype) != "f32":
        raise ValueError(f"round_to_bf16: expected float32, got {x.dtype}")
    narrowed = rr.vcast(x, dtypes.bfloat16, mask=mask)
    return rr.vcast(narrowed, dtypes.float32, mask=mask)


def situ(gate, up, beta, alpha, *, mask, high_precision=True):
    """Full SiTU: ``[beta*tanh(g/beta)*sigmoid(g)] * [alpha*tanh(u/alpha)]``."""
    gated = situ_gate(gate, beta, mask=mask)
    upped = situ_up(up, alpha, mask=mask)
    if not high_precision:
        gated = round_to_bf16(gated, mask=mask)
        upped = round_to_bf16(upped, mask=mask)
    return rr.vmul(gated, upped, mask=mask)


# MX online quantization helpers
def block_amax_exponent(src, offset, elements=CHUNK_B16):
    """Exponent field of |amax| for each 32-element block in a chunk."""
    (mask16, _) = rr.update_mask(elements // 2, elem_bits=16)
    if elements == CHUNK_B16:
        (even, odd) = rr.vload_deinterleave(src, offset, width='b16')
    else:
        values = rr.vreinterpret(rr.vload(src, offset), dtypes.uint16)
        (even, odd) = rr.vdeinterleave(values, values)
    field = rr.vdups(BF16_EXP_MASK, dtypes.uint16, mask=mask16)
    even_exp = rr.vbitwise_and(rr.vreinterpret(even, dtypes.uint16), field, mask=mask16)
    odd_exp = rr.vbitwise_and(rr.vreinterpret(odd, dtypes.uint16), field, mask=mask16)
    return rr.vreduce_max_datablock(rr.vmax(even_exp, odd_exp, mask=mask16), mask=mask16)


def _biased_exponent(amax_field, *, mask):
    """``max(e, E4M3_EMAX)`` from the masked bf16 exponent field."""
    return rr.vmaxs(rr.vshr(amax_field, BF16_EXP_SHIFT, mask=mask), E4M3_EMAX, mask=mask)


def block_scale_bytes(amax_field_u32, *, mask):
    """e8m0 scale byte per block: ``eb - E4M3_EMAX`` (FLOOR)."""
    eb = _biased_exponent(amax_field_u32, mask=mask)
    scale = rr.vadds(eb, -E4M3_EMAX, mask=mask)
    is_nan = rr.veqs(amax_field_u32, BF16_EXP_MASK, mask=mask)
    return rr.vselect(rr.vdups(E8M0_NAN, dtypes.int32, mask=mask), scale, cond_mask=is_nan)


def block_reciprocal_f32(amax_field_u32, *, mask):
    """``1 / scale`` as f32, built from bits rather than divided."""
    eb = _biased_exponent(amax_field_u32, mask=mask)
    exponent = rr.vsub(rr.vdups(F32_RECIP_BIAS, dtypes.int32, mask=mask), eb, mask=mask)
    bits = rr.vshl(exponent, F32_EXP_SHIFT, mask=mask)
    is_nan = rr.veqs(amax_field_u32, BF16_EXP_MASK, mask=mask)
    patched = rr.vselect(rr.vdups(F32_NAN_BITS, dtypes.int32, mask=mask), bits, cond_mask=is_nan)
    return rr.vreinterpret(patched, dtypes.float32)


def mx_quantize_row(q_out, scale_out, amax_scratch, src, cols: int):
    """One row: bf16 src -> e4m3 q + e8m0 scale (cols/32 entries)."""
    if cols <= 0 or cols % LANES_B16 != 0:
        raise ValueError('mx_quantize_row: cols must be a positive multiple of 128')
    _mx_quantize_row_impl(q_out, scale_out, amax_scratch, src, cols)


@jit
def _mx_quantize_row_impl(q_out, scale_out, amax_scratch, src, cols: int):
    with vf(mode='simd'):
        _mx_quantize_row_body(q_out, scale_out, amax_scratch, src, cols, 0, 0, 0)


@jit
def mx_quantize_rows(q_out, scale_out, amax_scratch, src, rows, cols: int, scale_stride: int):
    """Quantize a packed multi-row tile in one VF with aligned scale rows."""
    with vf(mode='simd'):
        for row in dsl_range(rows):
            _mx_quantize_row_body(q_out, scale_out, amax_scratch, src, cols, row * cols, row * cols, row * scale_stride)
            rr.vmem_bar('vld_vst')


def _mx_quantize_row_body(q_out, scale_out, amax_scratch, src, cols, src_offset, q_offset, scale_offset):
    """Loop body shared by single-row and multi-row MX quantize."""
    num_chunks = (cols + CHUNK_B16 - 1) // CHUNK_B16
    num_blocks = cols // MX_BLOCK
    for chunk in range_constexpr(num_chunks):
        elements = min(CHUNK_B16, cols - chunk * CHUNK_B16)
        (mask8_32, _) = rr.update_mask(elements // MX_BLOCK, elem_bits=32)
        amax16 = block_amax_exponent(src, src_offset + chunk * CHUNK_B16, elements)
        amax32 = rr.vreinterpret(rr.vunpack(amax16, dtypes.uint32, part='lower'), dtypes.int32)
        rr.vstore(amax_scratch, chunk * BLOCKS_PER_CHUNK, amax32, mask8_32)
    rr.vmem_bar('vst_vld')
    for block in range_constexpr(0, num_blocks, LANES_B32):
        (mask32, _) = rr.update_mask(num_blocks - block, elem_bits=32)
        amax32 = rr.vload(amax_scratch, block)
        scale = block_scale_bytes(amax32, mask=mask32)
        rr.vstore_pack(scale_out, scale_offset + block, scale, mask32, pack_mode=rr.PackMode.B32_TO_B8)
    for col in range_constexpr(0, cols, LANES_B32):
        (mask32, _) = rr.update_mask(cols - col, elem_bits=32)
        widened = rr.vload_unpack(src, src_offset + col, unpack_mode=rr.UnpackMode.UNPACK2)
        value = rr.vcast(widened, dtypes.float32, mask=mask32)
        index = rr.vshr(rr.varange(col, dtypes.uint32), 5, mask=mask32)
        amax32 = rr.vgather(amax_scratch, index, mask=mask32)
        recip = block_reciprocal_f32(amax32, mask=mask32)
        scaled = rr.vmul(value, recip, mask=mask32)
        quantized = rr.vcast(scaled, dtypes.float8_e4m3fn, mask=mask32, rounding=RoundingMode.RN, saturate=True)
        rr.vstore_pack(q_out, q_offset + col, quantized, mask32, pack_mode=rr.PackMode.B32_TO_B8)


# RMSNorm kernels
def _find_power_two(n):
    """Largest power of two <= n, with floor at 1."""
    if n <= 2:
        return 1
    return 2 ** int(math.floor(math.log2(n - 1)))


class RowFullLoadKernel:
    """RMSNorm kernel that folds the full row in UB."""

    def __init__(self, num_col, dtype=dtypes.bfloat16):
        self._num_col = int(num_col)
        self._dtype = dtype
        self._x_is_16bit = dtype in (dtypes.bfloat16, dtypes.float16)
        self._num_seg = math.ceil(self._num_col / VL)
        self._w = self._num_seg * VL
        self._nca = self._w
        self._fp = _find_power_two(self._nca)
        fold_loops = math.ceil(self._fp / VL)
        self._tmp_stride = math.ceil(fold_loops / 8) * 8
        elem_bytes = 2 if self._x_is_16bit else 4
        gamma_bytes = self._w * FLOAT_BYTE_SIZE
        self._depth = DOUBLE_BUFFER_NUM
        for d in (DOUBLE_BUFFER_NUM, 1):
            if (RETAINED_SIZE_1K + gamma_bytes
                    + self._w * elem_bytes * MULTI_FACTOR_2 * d
                    + FLOAT_BYTE_SIZE * (d + X_REDUCE_TMP_NUM)
                    + max(self._tmp_stride, VL) * FLOAT_BYTE_SIZE <= UB_SIZE):
                self._depth = d
                break
        buf_dtype = dtype if self._x_is_16bit else dtypes.float32
        self._gamma_fp32 = Channel(MemLoc.UB, shape=(1, self._w), dtype=dtypes.float32, depth=1)
        self._x_ch = Channel(MemLoc.UB, shape=(1, self._w), dtype=buf_dtype, depth=self._depth)
        self._y_ch = Channel(MemLoc.UB, shape=(1, self._w), dtype=buf_dtype, depth=self._depth)
        self._rstd_ch = Channel(MemLoc.UB, shape=(1, VL), dtype=dtypes.float32, depth=self._depth)
        self._tmp = Buffer(MemLoc.UB, (1, max(self._tmp_stride, VL)), dtypes.float32)
        self._reduce = Buffer(MemLoc.UB, (1, VL), dtypes.float32)

    @jit
    def run_token(self, gm_x, gm_gamma, gm_y, token, epsilon):
        gamma_view = self._load_gamma(gm_gamma)
        mem_copy(self._x_ch.produce(), tile_view(gm_x, (1, self._num_col), (token, 0)))
        self._compute(gamma_view, 1.0 / self._num_col, epsilon)
        mem_copy(tile_view(gm_y, (1, self._num_col), (token, 0)), self._y_ch.consume())

    @jit
    def run_rows(self, gm_x, gm_gamma, gm_y, tokens, epsilon):
        num_col = self._num_col
        avg = 1.0 / num_col
        bi = get_block_idx()
        bn = get_block_num()

        nr = tokens
        lcn = bn if bn < nr else nr
        rpc = (nr + lcn - 1) // lcn
        rs = bi * rpc
        re = rs + rpc
        if re > nr:
            re = nr

        if bi < lcn:
            gamma_view = self._load_gamma(gm_gamma)
            if self._depth == 2:
                mem_copy(self._x_ch.produce(), tile_view(gm_x, (1, num_col), (rs, 0)))
            for row in dsl_range(rs, re):
                if self._depth == 1:
                    mem_copy(self._x_ch.produce(), tile_view(gm_x, (1, num_col), (row, 0)))
                else:
                    nxt = row + 1
                    if nxt < re:
                        mem_copy(self._x_ch.produce(), tile_view(gm_x, (1, num_col), (nxt, 0)))
                self._compute(gamma_view, avg, epsilon)
                mem_copy(tile_view(gm_y, (1, num_col), (row, 0)), self._y_ch.consume())

    @jit
    def _compute(self, gamma_fp32, avg, epsilon):
        x_buf = self._x_ch.consume()
        y_buf = self._y_ch.produce()
        rstd_ub = self._rstd_ch.produce()
        tmp_buf = self._tmp
        reduce_tmp = self._reduce
        nca = self._nca
        fp = self._fp
        num_col = self._num_col
        is_16bit = self._x_is_16bit
        out_dtype = self._dtype
        with vf(mode="simd"):
            full = full_mask()
            zero = vdup_scalar(0.0, dtypes.float32, mask=full)
            fold_loops = math.ceil(fp / VL)
            last_num = fp // VL
            tail = nca - fp if nca > fp else 0
            tail_full = tail // VL
            tail_ceil = math.ceil(tail / VL)

            # Phase 1: dichotomy fold of x^2.
            for r in range(tail_full):
                off = r * VL
                if const_expr(is_16bit):
                    xu0 = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    xu1 = vload_unpack(x_buf, off + fp, unpack_mode=UnpackMode.B16_TO_B32)
                    x0 = vcast(xu0, dtypes.float32, mask=full)
                    x1 = vcast(xu1, dtypes.float32, mask=full)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                    x1 = vselect(x1, zero, cond_mask=update_mask(num_col - off - fp, elem_bits=32)[0])
                else:
                    x0 = vload(x_buf, off)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                    x1 = vload(x_buf, off + fp)
                    x1 = vselect(x1, zero, cond_mask=update_mask(num_col - off - fp, elem_bits=32)[0])
                x0 = vmul(x0, x0, mask=full)
                x1 = vmul(x1, x1, mask=full)
                s = vadd(x0, x1, mask=full)
                vstore_first(tmp_buf, r, vreduce_sum(s, mask=full))
            tail_remain = tail - tail_full * VL
            if tail_remain != 0:
                preg_t = update_mask(tail_remain, elem_bits=32)[0]
                off = tail_full * VL
                if const_expr(is_16bit):
                    xu0 = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    xu1 = vload_unpack(x_buf, off + fp, unpack_mode=UnpackMode.B16_TO_B32)
                    x0 = vcast(xu0, dtypes.float32, mask=full)
                    x1 = vcast(xu1, dtypes.float32, mask=preg_t)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                    x1 = vselect(x1, zero, cond_mask=update_mask(num_col - off - fp, elem_bits=32)[0])
                else:
                    x0 = vload(x_buf, off)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                    x1 = vload(x_buf, off + fp)
                    x1 = vselect(x1, zero, cond_mask=update_mask(num_col - off - fp, elem_bits=32)[0])
                x0 = vmul(x0, x0, mask=full)
                x1 = vmul(x1, x1, mask=preg_t)
                x1 = vselect(x1, vdup_scalar(0.0, dtypes.float32, mask=full), cond_mask=preg_t)
                s = vadd(x0, x1, mask=full)
                vstore_first(tmp_buf, tail_full, vreduce_sum(s, mask=full))
            for r in range(tail_ceil, fold_loops):
                off = r * VL
                if const_expr(is_16bit):
                    xu = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    x0 = vcast(xu, dtypes.float32, mask=full)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                else:
                    x0 = vload(x_buf, off)
                    x0 = vselect(x0, zero, cond_mask=update_mask(num_col - off, elem_bits=32)[0])
                x0 = vmul(x0, x0, mask=full)
                vstore_first(tmp_buf, r, vreduce_sum(x0, mask=full))
            vmem_bar(mode="vst_vld")
            if const_expr(nca <= VL * VL * DICHOTOMY_ADD_COEFF):
                preg_last = update_mask(last_num, elem_bits=32)[0]
                x0 = vload(tmp_buf, 0)
                total = vreduce_sum(x0, mask=preg_last)
            else:
                preg_last = update_mask(last_num - VL, elem_bits=32)[0]
                x0 = vload(tmp_buf, 0)
                x1 = vload(tmp_buf, VL)
                x1 = vselect(x1, vdup_scalar(0.0, dtypes.float32, mask=full), cond_mask=preg_last)
                s2 = vadd(x0, x1, mask=full)
                total = vreduce_sum(s2, mask=full)

            # Phase 2: Newton iteration for rstd = 1/sqrt(var + eps).
            var = vmuls(total, avg, mask=full)
            var = vadds(var, epsilon, mask=full)
            var = vmaxs(var, -99.99, mask=full)
            one = vdup_scalar(1.0, dtypes.float32, mask=full)
            r = vdiv(one, var, mask=full)
            y = vsqrt(r, mask=full)
            t = vmuls(var, -0.5, mask=full)
            t = vmul(t, y, mask=full)
            t1 = vadd(vdup_scalar(1.5, dtypes.float32, mask=full), vmul(t, y, mask=full), mask=full)
            rstd = vmul(y, t1, mask=full)
            t3 = vmuls(var, -1.0, mask=full)
            s = vadd(one, vmul(t3, r, mask=full), mask=full)
            t4 = vmuls(rstd, -1.0, mask=full)
            r = vadd(r, vmul(t4, rstd, mask=full), mask=full)
            s = vadd(s, vmul(var, r, mask=full), mask=full)
            s = vmul(s, rstd, mask=full)
            rstd = vadd(rstd, vmul(s, vdup_scalar(0.5, dtypes.float32, mask=full), mask=full), mask=full)
            cmp_inf = vcmp_gt_scalar(var, _F32_MAX * 0.999, mask=full)
            rstd = vselect(vdup_scalar(0.0, dtypes.float32, mask=full), rstd, cond_mask=cmp_inf)
            cmp_pos = vcmp_gt_scalar(var, 0.0, mask=full)
            rstd = vselect(rstd, vdup_scalar(_F32_MAX, dtypes.float32, mask=full), cond_mask=cmp_pos)
            vstore(rstd_ub, 0, rstd, full)
            rstd_brc = vdup_lane0(rstd, mask=full)

            # Phase 3: y = x * rstd * gamma.
            col_loops = math.ceil(nca / VL)
            for j in range(col_loops):
                preg = update_mask(num_col - j * VL, elem_bits=32)[0]
                off = j * VL
                if const_expr(is_16bit):
                    xu = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    x = vcast(xu, dtypes.float32, mask=preg)
                else:
                    x = vload(x_buf, off)
                    x = vselect(x, zero, cond_mask=preg)
                mul1 = vmul(x, rstd_brc, mask=preg)
                g = vload(gamma_fp32, off)
                g = vselect(g, zero, cond_mask=preg)
                yval = vmul(mul1, g, mask=preg)
                if const_expr(is_16bit):
                    vstore_pack(y_buf, off, vcast(yval, out_dtype, mask=preg), preg, pack_mode=PackMode.B32_TO_B16)
                else:
                    vstore(y_buf, off, yval, preg)

    @jit
    def _load_gamma(self, gm_gamma):
        mem_copy(self._gamma_fp32.produce(), gm_gamma)
        return self._gamma_fp32.consume()


class ColSplitKernel:
    """RMSNorm kernel that splits columns into UB-sized tiles."""

    def __init__(self, num_col, dtype=dtypes.bfloat16):
        self._num_col = int(num_col)
        self._dtype = dtype
        self._x_is_16bit = dtype in (dtypes.bfloat16, dtypes.float16)
        num_col_int = self._num_col
        elem_bytes = 2 if self._x_is_16bit else 4
        for cap in (COL_TILE_CAP_LARGE, COL_TILE_CAP):
            if num_col_int <= cap:
                self._col_tile = num_col_int
            else:
                tile = 1
                for d in range(cap, 0, -1):
                    if num_col_int % d == 0:
                        tile = d
                        break
                self._col_tile = tile
            self._num_tiles = self._num_col // self._col_tile
            self._num_seg = math.ceil(self._col_tile / VL)
            self._w = self._num_seg * VL
            w = self._w
            nt = self._num_tiles
            ub_need = (RETAINED_SIZE_1K + w * elem_bytes * 4 + w * elem_bytes + w * 4 + VL * 4 + math.ceil(nt / VL) * VL * 4)
            if ub_need <= UB_SIZE:
                break
        self._tile_squared_sum_width = math.ceil(self._num_tiles / VL) * VL
        buf_dtype = dtype if self._x_is_16bit else dtypes.float32
        self._gamma_fp32 = Channel(MemLoc.UB, shape=(1, self._w), dtype=dtypes.float32, depth=1)
        self._rstd_ch = Channel(MemLoc.UB, shape=(1, VL), dtype=dtypes.float32, depth=1)
        self._tile_squared_sum_buffer = Buffer(MemLoc.UB, (1, self._tile_squared_sum_width), dtypes.float32)
        self._x_db_ch = Channel(MemLoc.UB, shape=(1, self._w), dtype=buf_dtype, depth=2)
        self._x_ch = Channel(MemLoc.UB, shape=(1, self._w), dtype=buf_dtype, depth=2)
        self._y_ch = Channel(MemLoc.UB, shape=(1, self._w), dtype=buf_dtype, depth=1)

    @jit
    def _run_row(self, gm_x, gm_gamma, gm_y, row, epsilon):
        num_col = self._num_col
        avg = 1.0 / num_col
        ct = self._col_tile
        nt = self._num_tiles
        mem_copy(self._x_db_ch.produce(), tile_view(gm_x, (1, ct), (row, 0)))

        for t in dsl_range(0, nt):
            nxt = t + 1
            if nxt < nt:
                mem_copy(self._x_db_ch.produce(), tile_view(gm_x, (1, ct), (row, nxt)))
            self._compute_x_squared_sum(self._x_db_ch.consume(), self._tile_squared_sum_buffer, t)

        self._compute_rstd(self._tile_squared_sum_buffer, self._rstd_ch.produce(), avg, epsilon)

        for t in dsl_range(0, nt):
            gamma_view = self._load_gamma(gm_gamma, t)
            mem_copy(self._x_ch.produce(), tile_view(gm_x, (1, ct), (row, t)))
            self._compute_y(self._x_ch.consume(), gamma_view, self._y_ch.produce(), self._rstd_ch.consume())
            mem_copy(tile_view(gm_y, (1, ct), (row, t)), self._y_ch.consume())

    @jit
    def run_token(self, gm_x, gm_gamma, gm_y, token, epsilon):
        self._run_row(gm_x, gm_gamma, gm_y, token, epsilon)

    @jit
    def run_rows(self, gm_x, gm_gamma, gm_y, tokens, epsilon):
        bi = get_block_idx()
        bn = get_block_num()

        nr = tokens
        lcn = bn if bn < nr else nr
        rpc = (nr + lcn - 1) // lcn
        rs = bi * rpc
        re = rs + rpc
        if re > nr:
            re = nr

        if bi < lcn:
            for row in dsl_range(rs, re):
                self._run_row(gm_x, gm_gamma, gm_y, row, epsilon)

    @jit
    def _load_gamma(self, gm_gamma, t):
        ct = self._col_tile
        mem_copy(self._gamma_fp32.produce(), tile_view(gm_gamma, (ct,), (t,)))
        return self._gamma_fp32.consume()

    @jit
    def _compute_y(self, x_buf, gamma_fp32, y_buf, rstd_ub):
        with vf(mode="simd"):
            full = full_mask()
            zero = vdup_scalar(0.0, dtypes.float32, mask=full)
            rstd_brc = vload_brc(rstd_ub, 0)
            for seg in dsl_range(self._num_seg, unroll=2):
                mask, _ = update_mask(self._col_tile - seg * VL, elem_bits=32)
                off = seg * VL
                if const_expr(self._x_is_16bit):
                    xu = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    xf = vcast(xu, dtypes.float32, mask=mask)
                else:
                    xf = vload(x_buf, off)
                    xf = vselect(xf, zero, cond_mask=mask)
                gf = vload(gamma_fp32, off)
                gf = vselect(gf, zero, cond_mask=mask)
                yr = vmul(xf, rstd_brc, mask=mask)
                yval = vmul(yr, gf, mask=mask)
                if const_expr(self._x_is_16bit):
                    vstore_pack(y_buf, off, vcast(yval, self._dtype, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                else:
                    vstore(y_buf, off, yval, mask)

    @jit
    def _compute_x_squared_sum(self, x_buf, tile_squared_sum_buffer, t):
        with vf(mode="simd"):
            full = full_mask()
            zero = vdup_scalar(0.0, dtypes.float32, mask=full)
            ct = self._col_tile
            acc = vdup_scalar(0.0, dtypes.float32, mask=full)
            for seg in range(0, self._num_seg):
                mask, _ = update_mask(ct - seg * VL, elem_bits=32)
                off = seg * VL
                if const_expr(self._x_is_16bit):
                    xu = vload_unpack(x_buf, off, unpack_mode=UnpackMode.B16_TO_B32)
                    xf = vcast(xu, dtypes.float32, mask=mask)
                else:
                    xf = vload(x_buf, off)
                    xf = vselect(xf, zero, cond_mask=mask)
                xf = vmul(xf, xf, mask=mask)
                acc = vadd(acc, vreduce_sum(xf, mask=mask), mask=full)
            vstore_first(tile_squared_sum_buffer, t, acc)

    @jit
    def _compute_rstd(self, tile_squared_sum_buffer, rstd_ub, avg, epsilon):
        with vf(mode="simd"):
            full = full_mask()
            total = vdup_scalar(0.0, dtypes.float32, mask=full)
            num_tiles = self._num_tiles
            for i in range(math.ceil(num_tiles / VL)):
                pm, _ = update_mask(num_tiles, elem_bits=32)
                pv = vload(tile_squared_sum_buffer, i * VL)
                total = vadd(total, vreduce_sum(pv, mask=pm), mask=full)
            var = vmuls(total, avg, mask=full)
            var = vadds(var, epsilon, mask=full)
            var = vmaxs(var, -99.99, mask=full)
            one = vdup_scalar(1.0, dtypes.float32, mask=full)
            r = vdiv(one, var, mask=full)
            y = vsqrt(r, mask=full)
            t = vmuls(var, -0.5, mask=full)
            t = vmul(t, y, mask=full)
            t1 = vadd(vdup_scalar(1.5, dtypes.float32, mask=full), vmul(t, y, mask=full), mask=full)
            rstd = vmul(y, t1, mask=full)
            t3 = vmuls(var, -1.0, mask=full)
            s = vadd(one, vmul(t3, r, mask=full), mask=full)
            t4 = vmuls(rstd, -1.0, mask=full)
            r = vadd(r, vmul(t4, rstd, mask=full), mask=full)
            s = vadd(s, vmul(var, r, mask=full), mask=full)
            s = vmul(s, rstd, mask=full)
            rstd = vadd(rstd, vmul(s, vdup_scalar(0.5, dtypes.float32, mask=full), mask=full), mask=full)
            cmp_inf = vcmp_gt_scalar(var, _F32_MAX * 0.999, mask=full)
            rstd = vselect(vdup_scalar(0.0, dtypes.float32, mask=full), rstd, cond_mask=cmp_inf)
            cmp_pos = vcmp_gt_scalar(var, 0.0, mask=full)
            rstd = vselect(rstd, vdup_scalar(_F32_MAX, dtypes.float32, mask=full), cond_mask=cmp_pos)
            vstore(rstd_ub, 0, rstd, full)


class RmsNorm:
    """Public RMSNorm dispatcher."""

    def __init__(self, dtype=dtypes.bfloat16):
        self.dtype = dtype

    @staticmethod
    def _is_row_full_load(num_col, dtype=dtypes.float32):
        nca = math.ceil(num_col / VL) * VL
        is_16bit = dtype in (dtypes.bfloat16, dtypes.float16)
        elem_bytes = 2 if is_16bit else 4
        gamma_bytes = nca * (elem_bytes + FLOAT_BYTE_SIZE) if is_16bit else nca * FLOAT_BYTE_SIZE
        if nca > FULL_LOAD_R_MAX:
            return False
        for depth in (DOUBLE_BUFFER_NUM, 1):
            ub_factor = (
                (UB_SIZE - RETAINED_SIZE_1K - gamma_bytes)
                / (nca * elem_bytes * MULTI_FACTOR_2 * depth
                   + FLOAT_BYTE_SIZE * (depth + X_REDUCE_TMP_NUM)))
            if ub_factor >= 1:
                return True
        return False

    @jit
    def run_token(self, gm_x, gm_gamma, gm_y, token, epsilon):
        num_col = gm_x.shape[1]
        if const_expr(self._is_row_full_load(num_col, self.dtype)):
            op = RowFullLoadKernel(num_col, self.dtype)
        else:
            op = ColSplitKernel(num_col, self.dtype)
        op.run_token(gm_x, gm_gamma, gm_y, token, epsilon)

    @jit
    def run_rows(self, gm_x, gm_gamma, gm_y, tokens, epsilon):
        num_col = gm_x.shape[1]
        if const_expr(self._is_row_full_load(num_col, self.dtype)):
            op = RowFullLoadKernel(num_col, self.dtype)
        else:
            op = ColSplitKernel(num_col, self.dtype)
        op.run_rows(gm_x, gm_gamma, gm_y, tokens, epsilon)


# Fused RMSNorm + MX quantization
def _align(value, unit=32):
    """Round value up to a multiple of unit."""
    return (value + unit - 1) // unit * unit


def _validate_cols(cols):
    """Validate that cols is a positive multiple of 128."""
    if type(cols) is not int or cols <= 0 or cols % LANES_B16:
        raise ValueError('RMSNorm MX requires a positive K divisible by 128')


def _mx_bytes(cols):
    """UB bytes for the fused MX output and scratch carriers."""
    # Vector loads access a full 64-lane exponent register even for a tail.
    return (_align(cols) + _align(cols // MX_BLOCK) + _align(cols // MX_BLOCK, VL) * 4)


def _row_full_load_bytes(cols):
    """Mirror RowFullLoadKernel's depth choice, then include all MX buffers."""
    width = _align(cols, VL)
    fold_loops = math.ceil(_find_power_two(width) / VL)
    tmp_elems = max(_align(fold_loops, 8), VL)
    depth = 1
    for candidate in (2, 1):
        source_estimate = (RETAINED_SIZE_1K + width * 4 + width * 4 * candidate + 4 * (candidate + 1) + tmp_elems * 4)
        if source_estimate <= UB_SIZE:
            depth = candidate
            break
    # gamma, X/Y channels, rstd channel, reduction scratch, reduction register.
    return (RETAINED_SIZE_1K + width * 4 + 4 * width * depth + VL * 4 * depth + _align(tmp_elems * 4) + VL * 4 + _mx_bytes(cols))


class _MxOutput:
    """On-chip quantization and two final GM stores, shared by both paths."""

    def __init__(self, cols):
        self._mx_cols = cols
        self._groups = cols // MX_BLOCK
        self._q_ch = Channel(MemLoc.UB, (cols,), dtypes.float8_e4m3fn, depth=1)
        self._scale_ch = Channel(MemLoc.UB, (_align(self._groups),), dtypes.uint8, depth=1)
        self._amax = Buffer(MemLoc.UB, (_align(self._groups, VL),), dtypes.int32)

    @jit
    def store(self, normalized, gm_q, gm_scale, row, tile):
        q = self._q_ch.produce()
        scale = self._scale_ch.produce()
        mx_quantize_row(q, scale, self._amax, normalized, self._mx_cols)
        mem_copy(tile_slice(gm_q, (1, self._mx_cols), (row, tile)), self._q_ch.consume())
        # UB scale carrier is one byte per 32 values; reshape to [K/64, 2] keeps the E8M0 lanes adjacent.
        mem_copy(tile_slice(gm_scale, (1, self._groups // 2, 2), (row, tile, 0)), self._scale_ch.consume().view((1, self._groups // 2, 2)),)


class _RowFullLoadMxKernel(RowFullLoadKernel):
    """Full-row RMSNorm + MX quantization kernel."""

    def __init__(self, cols):
        super().__init__(cols, dtypes.bfloat16)
        self._mx = _MxOutput(cols)

    @jit
    def run_token_mx(self, gm_x, gm_gamma, gm_q, gm_scale, token, epsilon):
        gamma = self._load_gamma(gm_gamma)
        mem_copy(self._x_ch.produce(), tile_slice(gm_x, (1, self._num_col), (token, 0)))
        self._compute(gamma, 1.0 / self._num_col, epsilon)
        self._mx.store(self._y_ch.consume(), gm_q, gm_scale, token, 0)

    @jit
    def run_rows_mx(self, gm_x, gm_gamma, gm_q, gm_scale, tokens, epsilon):
        # Strided row ownership also covers zero rows and tokens > block count.
        if get_block_idx() < tokens:
            gamma = self._load_gamma(gm_gamma)
            for row in dsl_range(get_block_idx(), tokens, get_block_num()):
                mem_copy(self._x_ch.produce(), tile_slice(gm_x, (1, self._num_col), (row, 0)))
                self._compute(gamma, 1.0 / self._num_col, epsilon)
                self._mx.store(self._y_ch.consume(), gm_q, gm_scale, row, 0)


class _ColSplitMxKernel(ColSplitKernel):
    """Column-split RMSNorm + MX quantization kernel."""

    def __init__(self, cols):
        # ColSplitKernel may pick an MX-incompatible divisor; use a multiple-of-128 one.
        self._num_col = cols
        self._dtype = dtypes.bfloat16
        self._x_is_16bit = True
        for tile in range(min(cols, COL_TILE_CAP_LARGE), 0, -LANES_B16):
            if cols % tile:
                continue
            num_tiles = cols // tile
            partials = _align(num_tiles, VL)
            # Two X ping/pongs, BF16 Y, FP32 gamma, rstd, row partial sums.
            needed = (RETAINED_SIZE_1K + tile * 14 + VL * 4 + partials * 4 + _mx_bytes(tile))
            if needed <= UB_SIZE:
                break
        else:
            raise ValueError('RMSNorm MX column-split buffers exceed the UB budget')
        self._col_tile = tile
        self._num_tiles = num_tiles
        self._num_seg = tile // VL
        self._w = tile
        self._tile_squared_sum_width = partials
        self._gamma_fp32 = Channel(MemLoc.UB, (1, tile), dtypes.float32, depth=1)
        self._rstd_ch = Channel(MemLoc.UB, (1, VL), dtypes.float32, depth=1)
        self._tile_squared_sum_buffer = Buffer(MemLoc.UB, (1, partials), dtypes.float32)
        self._x_db_ch = Channel(MemLoc.UB, (1, tile), dtypes.bfloat16, depth=2)
        self._x_ch = Channel(MemLoc.UB, (1, tile), dtypes.bfloat16, depth=2)
        self._y_ch = Channel(MemLoc.UB, (1, tile), dtypes.bfloat16, depth=1)
        self._mx = _MxOutput(tile)

    @jit
    def run_token_mx(self, gm_x, gm_gamma, gm_q, gm_scale, token, epsilon):
        ct = self._col_tile
        mem_copy(self._x_db_ch.produce(), tile_slice(gm_x, (1, ct), (token, 0)))
        for tile in dsl_range(self._num_tiles):
            if tile + 1 < self._num_tiles:
                mem_copy(self._x_db_ch.produce(), tile_slice(gm_x, (1, ct), (token, tile + 1)))
            self._compute_x_squared_sum(self._x_db_ch.consume(), self._tile_squared_sum_buffer, tile)
        self._compute_rstd(self._tile_squared_sum_buffer, self._rstd_ch.produce(), 1.0 / self._num_col, epsilon)
        rstd = self._rstd_ch.consume()
        for tile in dsl_range(self._num_tiles):
            gamma = self._load_gamma(gm_gamma, tile)
            mem_copy(self._x_ch.produce(), tile_slice(gm_x, (1, ct), (token, tile)))
            self._compute_y(self._x_ch.consume(), gamma, self._y_ch.produce(), rstd)
            self._mx.store(self._y_ch.consume(), gm_q, gm_scale, token, tile)

    @jit
    def run_rows_mx(self, gm_x, gm_gamma, gm_q, gm_scale, tokens, epsilon):
        for row in dsl_range(get_block_idx(), tokens, get_block_num()):
            self.run_token_mx(gm_x, gm_gamma, gm_q, gm_scale, row, epsilon)


class RmsNormMxQuant:
    """Inline stage matching RmsNorm.run_rows / run_token ownership."""

    @staticmethod
    def _is_row_full_load(cols):
        _validate_cols(cols)
        return (cols <= FULL_LOAD_R_MAX and RmsNorm._is_row_full_load(cols, dtypes.bfloat16) and _row_full_load_bytes(cols) <= UB_SIZE)

    @jit
    def run_token(self, x, gamma, q, scale, token, epsilon):
        cols = x.shape[1]
        if const_expr(self._is_row_full_load(cols)):
            op = _RowFullLoadMxKernel(cols)
        else:
            op = _ColSplitMxKernel(cols)
        op.run_token_mx(x, gamma, q, scale, token, epsilon)

    @jit
    def run_rows(self, x, gamma, q, scale, tokens, epsilon):
        cols = x.shape[1]
        if const_expr(self._is_row_full_load(cols)):
            op = _RowFullLoadMxKernel(cols)
        else:
            op = _ColSplitMxKernel(cols)
        op.run_rows_mx(x, gamma, q, scale, tokens, epsilon)


@jit
def _situ_row(dst: Tensor, gate: Tensor, up: Tensor, cols: int, beta: float, linear_beta: float, high_precision: bool):
    """Compute SiTU in f32 registers and materialize its semantic bf16 row."""
    with vf(mode="simd"):
        for col in range_constexpr(0, cols, 64):
            mask, _ = rr.update_mask(cols - col, elem_bits=32)
            gate_f32 = rr.vcast(rr.vload_unpack(gate, col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
            up_f32 = rr.vcast(rr.vload_unpack(up, col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
            activated = situ(gate_f32, up_f32, beta, linear_beta, mask=mask, high_precision=high_precision)
            narrowed = rr.vcast(activated, dtypes.bfloat16, mask=mask)
            rr.vstore_pack(dst, col, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)


class SituMxWaveStage:
    """Production SiTU + MX quantization wave stage for MegaMoE."""

    def __init__(self, *, intermediate: int, beta: float, linear_beta: float, high_precision: bool = False):
        if intermediate % 256:
            raise ValueError("SituMxWaveStage requires intermediate % 256 == 0")
        if beta <= 0 or linear_beta <= 0:
            raise ValueError("SiTU beta and linear_beta must be positive")
        self.intermediate = intermediate
        self.beta = beta
        self.linear_beta = linear_beta
        self.high_precision = high_precision
        self.scale_groups = intermediate // MX_BLOCK

    @jit
    def stage_wave_quad_rows(self, gate_up_gm, q_gm, scale_gm, *, row, quad, valid_m):
        """Process gate256/up256 rows of one quad in 16-row UB chunks."""
        gate = Buffer(MemLoc.UB, (16, 256), dtypes.bfloat16)
        up = Buffer(MemLoc.UB, (16, 256), dtypes.bfloat16)
        q = Buffer(MemLoc.UB, (16, 256), dtypes.float8_e4m3fn)
        scale = Buffer(MemLoc.UB, (16, 32), dtypes.uint8)
        amax = Buffer(MemLoc.UB, (64,), dtypes.int32)
        col = quad * 256
        up_col = self.intermediate + col
        scales = scale_gm.view((-1, self.scale_groups))
        for m0 in dsl_range(0, valid_m, 16):
            chunk = min(16, valid_m - m0)
            mem_copy(reinterpret(gate, shape=(chunk, 256), stride=(256, 1)), gate_up_gm[row + m0:row + m0 + chunk, col:col + 256])
            mem_copy(reinterpret(up, shape=(chunk, 256), stride=(256, 1)), gate_up_gm[row + m0:row + m0 + chunk, up_col:up_col + 256])
            vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
            vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
            activated = gate.view((16 * 256,))
            _situ_rows(activated, activated, up.view((16 * 256,)), chunk, 256, self.beta, self.linear_beta, self.high_precision)
            mx_quantize_rows(q.view((16 * 256,)), scale.view((16 * 32,)), amax, activated, chunk, 256, 32)
            vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
            vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
            mem_copy(q_gm[row + m0:row + m0 + chunk, col:col + 256], reinterpret(q, shape=(chunk, 256), stride=(256, 1)))
            mem_copy(scales[row + m0:row + m0 + chunk, col // MX_BLOCK:col // MX_BLOCK + 8], reinterpret(scale, shape=(chunk, 8), stride=(32, 1)))


    @jit
    def stage_concat_rows(self, gate_up_gm, q_gm, scale_gm, *, row, tile, valid_m, tile_m: int):
        """One interleaved gate128/up128 FIX tile -> contiguous SiTU128."""
        joined = Buffer(MemLoc.UB, (tile_m, 256), dtypes.bfloat16)
        activated = Buffer(MemLoc.UB, (16, 128), dtypes.bfloat16)
        q = Buffer(MemLoc.UB, (16, 128), dtypes.float8_e4m3fn)
        scale = Buffer(MemLoc.UB, (16, 32), dtypes.uint8)
        amax = Buffer(MemLoc.UB, (64,), dtypes.int32)
        scales = scale_gm.view((-1, self.scale_groups))
        mem_copy(reinterpret(joined, shape=(valid_m, 256), stride=(256, 1)),
                 gate_up_gm[row:row + valid_m, tile * 256:tile * 256 + 256])
        vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
        for m0 in dsl_range(0, valid_m, 16):
            chunk = min(16, valid_m - m0)
            joined_chunk = tile_view(joined, (16, 256), (m0 // 16, 0))
            _situ_rows_concat(activated, joined_chunk, chunk, self.beta, self.linear_beta, self.high_precision)
            mx_quantize_rows(q.view((16 * 128,)), scale.view((16 * 32,)), amax, activated.view((16 * 128,)), chunk, 128, 32)
            vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
            vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
            mem_copy(q_gm[row + m0:row + m0 + chunk, tile * 128:tile * 128 + 128], reinterpret(q, shape=(chunk, 128), stride=(128, 1)))
            mem_copy(scales[row + m0:row + m0 + chunk, tile * 4:tile * 4 + 4], reinterpret(scale, shape=(chunk, 4), stride=(32, 1)))


@jit
def _situ_rows_concat(dst: Tensor, joined: Tensor, rows, beta: float, linear_beta: float, high_precision: bool):
    with vf(mode='simd'):
        for row in dsl_range(rows):
            for col in range_constexpr(0, 128, 64):
                mask, _ = rr.update_mask(64, elem_bits=32)
                gate = rr.vcast(rr.vload_unpack(joined, row * 256 + col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                up = rr.vcast(rr.vload_unpack(joined, row * 256 + 128 + col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                value = situ(gate, up, beta, linear_beta, mask=mask, high_precision=high_precision)
                narrowed = rr.vcast(value, dtypes.bfloat16, mask=mask)
                rr.vstore_pack(dst, row * 128 + col, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)


@jit
def _situ_rows(dst: Tensor, gate: Tensor, up: Tensor, rows, cols: int, beta: float, linear_beta: float, high_precision: bool):
    """One VF for all valid rows of the GMM1 output tile."""
    with vf(mode='simd'):
        for row in dsl_range(rows):
            for col in range_constexpr(0, cols, 64):
                (mask, _) = rr.update_mask(cols - col, elem_bits=32)
                gate_f32 = rr.vcast(rr.vload_unpack(gate, row * cols + col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                up_f32 = rr.vcast(rr.vload_unpack(up, row * cols + col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                activated = situ(gate_f32, up_f32, beta, linear_beta, mask=mask, high_precision=high_precision)
                narrowed = rr.vcast(activated, dtypes.bfloat16, mask=mask)
                rr.vstore_pack(dst, row * cols + col, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)


__all__ = [
    'reciprocal', 'rsqrt', 'sigmoid', 'tanh', 'situ', 'situ_gate', 'situ_up',
    'round_to_bf16', 'MX_BLOCK', 'CHUNK_B16', 'BLOCKS_PER_CHUNK', 'E4M3_EMAX',
    'E4M3_MAX', 'E8M0_NAN', 'block_amax_exponent', 'block_scale_bytes',
    'block_reciprocal_f32', 'mx_quantize_row', 'mx_quantize_rows',
    'ColSplitKernel', 'RmsNorm', 'RowFullLoadKernel', 'RmsNormMxQuant',
    'SituMxWaveStage', '_situ_rows',
]
