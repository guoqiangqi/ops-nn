# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Standalone M-tiled Prefill projections, causal Conv/SiLU and KDA preprocessing."""

import math
from functools import lru_cache

import cannbotdsl
import torch
from cannbotdsl import MemLoc, Tensor, aot, dtypes, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RegLayout,
    RoundingMode,
    UnpackMode,
    update_mask,
    vabs,
    vadd,
    vadds,
    vbitwise_and,
    vcast,
    vdiv,
    vdup,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmaxs,
    vmem_bar,
    vmadd,
    vmins,
    vmul,
    vmuls,
    vneg,
    vne,
    vreduce_max,
    vreduce_sum,
    vselect,
    vshr,
    vshl,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vreinterpret,
)
from cannbotdsl.ops.sync import (
    PIPE,
    cube_busy_wait,
    cube_sync_pipe,
    cube_sync_all,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

from .kda_prolog_metadata import (
    ABI_VERSION,
    DEFAULT_CHUNK_SIZE,
    HIDDEN_SIZE,
    HEAD_DIM,
    HEADER_ABI,
    HEADER_AUX_COUNT,
    HEADER_BATCH,
    HEADER_CORES,
    HEADER_CHUNK_SIZE,
    HEADER_HEADS,
    HEADER_MAGIC,
    HEADER_STATUS,
    HEADER_TOKENS,
    HEADER_WORDS,
    MAGIC,
    M_TILE,
    STATUS_OK,
    TASK_WORDS,
    device_core_count,
    kda_prolog_metadata,
)

VECTOR_ROWS = 128
N_TILE = 256
K_PANEL = 128
K_STEP = 64
VL = 64
HALO_ROWS = 3
# Fixpipe publishes the last aligned 16-row tile; Conv consumes its last three rows.
TAIL_ROWS = 16
# Use one 128-byte GM transfer per independently published head pair.
FLAG_STRIDE = 32
LOW_RANK = 128
L2_FIRST = 0
L2_LAST = 1
L2_KEEP = 2
L2_BYPASS = 4
compile_cache = getattr(aot, "compile_cache", lru_cache(maxsize=1))

# MXFP8 (A8W8) 动态量化常量。激活 X 逐 32 个 K 元素共享一个 E8M0 scale，
# QKV 权重在离线按同一契约量化，两者都用 MX 硬件矩阵乘。scale 指数取
# max(floor(log2(amax)) - 8, -127)，为 E4M3 尾数预留动态范围（headroom）。
MX_GROUP = 32
MX_PAIR = 2
E8M0_BIAS = 127
E4M3_MAX = 448.0
QUANT_EXP_HEADROOM = 8
FP32_EXP_SHIFT = 23
FP32_EXP_BIAS = 127
MX_FP8_TYPE = dtypes.float8_e4m3fn
MX_SCALE_TYPE = dtypes.float8_e8m0


class _MXQKVWeight:
    """MXFP8 QKV 权重 + 逐块 E8M0 scale，用于 A8W8 硬件矩阵乘路径。

    ``data`` 为连续 E4M3 [out, in]（out-major，out = 3*N*D，in = HIDDEN_SIZE）；
    ``scale`` 为连续 uint8 视图的 E8M0 指数，逻辑形状 [out, in // (MX_GROUP*MX_PAIR), MX_PAIR]。
    """

    def __init__(self, data, scale, x_fp8, x_scale, quant_flag):
        self.data = data
        self.scale = scale
        self.x_fp8 = x_fp8
        self.x_scale = x_scale
        self.quant_flag = quant_flag


@jit
def state_slot(pool, slot, stride0, length, width):
    # ``pool`` is a flat GM tensor; the conv pool may be paged (axis-0 non
    # contiguous) so each slot starts at ``slot * stride0`` elements. Within a
    # slot rows/columns are contiguous.
    begin = slot * stride0
    return pool.flatten()[begin:begin + length * width,].reshape((length, width))


@jit
def _quantize_x_payload(x, x_fp8, x_scale, rows, kc, x_off=0, s_off=0):
    """把 BF16 [rows, kc] 逐 32 元素组动态量化为 E4M3 载荷 + E8M0 scale。

    ``x`` 为连续 BF16（ND）；``x_fp8`` 为 float8_e4m3fn [rows, K_PANEL]（ND，写入
    ``x_off`` 起始的 ``kc`` 列）；``x_scale`` 为 float8_e8m0 [rows, K_PANEL//MX_GROUP]
    （写入 ``s_off`` 起始列）。scale 字节是 E8M0 指数
    (max(floor(log2(amax)) - 8, -127) + 127)。
    """
    x_stride = x_fp8.shape[1]
    s_stride = x_scale.shape[1]
    with vf(mode="simd"):
        group_mask, _ = update_mask(MX_GROUP, elem_bits=32)
        lane0, _ = update_mask(1, elem_bits=32)
        for row in range(rows):
            row_off = row * kc
            for group in range(kc // MX_GROUP):
                off = row_off + group * MX_GROUP
                raw = vload_unpack(x, off, unpack_mode=UnpackMode.B16_TO_B32)
                vals = vcast(raw, dtypes.float32, mask=group_mask)
                amax = vdup(vreduce_max(vabs(vals, mask=group_mask), mask=group_mask), mask=group_mask)
                ebits = vshr(vreinterpret(amax, dtypes.int32), FP32_EXP_SHIFT, mask=group_mask)
                shared_exp = vmaxs(vadds(ebits, -(FP32_EXP_BIAS + QUANT_EXP_HEADROOM), mask=group_mask),
                                   -E8M0_BIAS, mask=group_mask)
                field = vadds(vneg(shared_exp, mask=group_mask), FP32_EXP_BIAS, mask=group_mask)
                recip = vreinterpret(vshl(field, FP32_EXP_SHIFT, mask=group_mask), dtypes.float32)
                scaled = vmul(vals, recip, mask=group_mask)
                clamped = vmins(vmaxs(scaled, -E4M3_MAX, mask=group_mask), E4M3_MAX, mask=group_mask)
                fp8 = vcast(clamped, dtypes.float8_e4m3fn, mask=group_mask,
                            rounding=RoundingMode.RN, reg_layout=RegLayout.ZERO)
                vstore_pack(x_fp8, row * x_stride + x_off + group * MX_GROUP, fp8, group_mask,
                            pack_mode=PackMode.B32_TO_B8)
                scale_byte = vcast(vadds(shared_exp, E8M0_BIAS, mask=group_mask), dtypes.uint8,
                                   mask=lane0, reg_layout=RegLayout.ZERO)
                vstore_first(x_scale, row * s_stride + s_off + group, scale_byte)


class Projection:
    """Pipeline K panels and retain Fa for each row block in L1."""

    def __init__(self, qkv_l2=L2_KEEP, small_l2=L2_KEEP, hidden_l2=L2_FIRST, output_l2=L2_BYPASS, mx: bool = False, quant_only: bool = False):
        self.rows = M_TILE
        self.qkv_l2 = qkv_l2
        self.small_l2 = small_l2
        self.hidden_l2 = hidden_l2
        self.output_l2 = output_l2
        if quant_only:
            self.x_ub = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.rows, K_STEP)), depth=1)
            self.x_fp8_ub = RingBuffer(MemLoc.UB, dtypes.float8_e4m3fn, make_layout((self.rows, K_PANEL)), depth=1)
            self.x_scale_ub = RingBuffer(MemLoc.UB, dtypes.float8_e8m0, make_layout((self.rows, K_PANEL // MX_GROUP)), depth=1)
            self.flag_ub = Buffer(MemLoc.UB, dtypes.int32, make_layout((1,)))
            return
        self.a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.rows, K_PANEL)), depth=3 if not mx else 1)
        self.b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((N_TILE, K_PANEL)), depth=4 if not mx else 1)
        self.fa = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((M_TILE, LOW_RANK)), data_format="nz")
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.rows, K_STEP)), depth=2 if not mx else 1)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((N_TILE, K_STEP)), depth=2 if not mx else 1)
        self.c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows * N_TILE,)), depth=1, data_format="nd")
        if mx:
            self.a_fp8 = RingBuffer(MemLoc.L1, dtypes.float8_e4m3fn, make_layout((self.rows, K_PANEL)), depth=2)
            self.a_scale_full = RingBuffer(MemLoc.L1, dtypes.float8_e8m0, make_layout((HIDDEN_SIZE // MX_GROUP, self.rows)), depth=1)
            self.b_fp8 = RingBuffer(MemLoc.L1, dtypes.float8_e4m3fn, make_layout((N_TILE, K_PANEL)), depth=2)
            self.b_scale_full = RingBuffer(MemLoc.L1, dtypes.float8_e8m0, make_layout((HIDDEN_SIZE // MX_GROUP, N_TILE)), depth=1)
            self.l0a_mx = RingBuffer(MemLoc.L0A, dtypes.float8_e4m3fn, make_layout((self.rows, K_STEP)), depth=2)
            self.l0b_mx = RingBuffer(MemLoc.L0B, dtypes.float8_e4m3fn, make_layout((N_TILE, K_STEP)), depth=2)

    @jit
    def load_nz(self, weight, out_tile, k_tile, tile_rows: int, tile_k: int, l2_policy):
        # weight 为 [out, in] NZ：读 [tile_rows, tile_k]（N 块, K 块）进 L1 的 [N, K]。
        b = self.b.next_write().reinterpret(layout=make_layout((tile_rows, tile_k)), data_format="nz")
        mem_copy(b, tile_slice(weight, (tile_rows, tile_k), (out_tile, k_tile)),
            options=copy_options(l2_cache_ctl=l2_policy))
        return self.b.next_read().reinterpret(layout=make_layout((tile_rows, tile_k)), data_format="nz")

    @jit
    def accumulate(self, c, a, b, initialize, short: bool = False):
        # ``b`` 为 [N, K]，直接按 K 的 part 切进 L0B（[N, K_STEP]），无需转置。
        rows = 16 if const_expr(short) else self.rows
        for part in range(K_PANEL // K_STEP):
            left = self.l0a.next_write().reinterpret(layout=make_layout((rows, K_STEP)), data_format="nz")
            right = self.l0b.next_write().reinterpret(layout=make_layout((b.shape[0], K_STEP)), data_format="nz")
            mem_copy(left, tile_slice(a, (rows, K_STEP), (0, part)))
            mem_copy(right, tile_slice(b, (b.shape[0], K_STEP), (0, part)))
            matmul(c, left, right, init=initialize and part == 0)

    @jit
    def hidden(self, x, weight, token_start, valid_rows, column_start, column_count, short: bool = False):
        rows = 16 if const_expr(short) else self.rows
        c = self.c.next_write().reinterpret(layout=make_layout((rows, N_TILE)), data_format="nz")
        for panel in range(HIDDEN_SIZE // K_PANEL):
            a = self.a.next_write().reinterpret(layout=make_layout((rows, K_PANEL)), data_format="nz")
            mem_copy(a[0:valid_rows, 0:K_PANEL], x[token_start:token_start + valid_rows, panel * K_PANEL:(panel + 1) * K_PANEL],
                options=copy_options(l2_cache_ctl=self.hidden_l2))
            if column_start % N_TILE == 0 and column_count == N_TILE:
                b = self.load_nz(weight, column_start // N_TILE, panel, N_TILE, K_PANEL, self.qkv_l2)
                self.accumulate(c, a, b, panel == 0, short)
            else:
                for half in range_constexpr(2):
                    if half * HEAD_DIM < column_count:
                        b = self.load_nz(weight, column_start // HEAD_DIM + half, panel, HEAD_DIM, K_PANEL, self.qkv_l2)
                        self.accumulate(c[0:rows, half * HEAD_DIM:(half + 1) * HEAD_DIM], a, b, panel == 0, short)
        return self.c.next_read().reinterpret(layout=make_layout((rows, N_TILE)), data_format="nz")

    @jit
    def accumulate_mx(self, c, a, a_scale, b, b_scale, initialize, short: bool = False):
        # ``a`` 为 [rows, K] E4M3 激活，``a_scale`` 为 [K/32, rows] E8M0（进
        # L0A 时 permute 成 ScaleAND）；``b`` 为 [N, K] E4M3 权重，``b_scale``
        # 为 [K/32, N] E8M0（ScaleBDN）。
        rows = 16 if const_expr(short) else self.rows
        a_scale_m = a_scale.permute(1, 0)
        for part in range(K_PANEL // K_STEP):
            left = self.l0a_mx.next_write()
            right = self.l0b_mx.next_write().reinterpret(layout=make_layout((b.shape[0], K_STEP)), data_format="nz")
            mem_copy(left, tile_slice(a, (rows, K_STEP), (0, part)),
                     options=copy_options(mx_scale=tile_slice(a_scale_m, (rows, K_STEP // MX_GROUP), (0, part))))
            mem_copy(right, tile_slice(b, (b.shape[0], K_STEP), (0, part)),
                     options=copy_options(mx_scale=tile_slice(b_scale, (K_STEP // MX_GROUP, b.shape[0]), (part, 0))))
            matmul(c, left, right, init=initialize and part == 0, mx_mode=True)

    @jit
    def load_mx(self, weight, out_tile, k_tile, tile_rows, l2_policy):
        # 权重 [out, in] E4M3，out-major 直接进 L1（scale 由调用方一次性预读）。
        b = self.b_fp8.next_write()
        mem_copy(b[0:tile_rows, 0:K_PANEL], tile_slice(weight, (tile_rows, K_PANEL), (out_tile, k_tile)),
                 options=copy_options(l2_cache_ctl=l2_policy))
        return self.b_fp8.next_read()[0:tile_rows, 0:K_PANEL]

    @jit
    def load_mx_scale(self, scale_w, out_tile, tile_rows, k_scale_len, l2_policy):
        # 一次性读完整 K 的 weight scale [out, in/32] -> L1 [in/32, out]（permute 一次）。
        sb = self.b_scale_full.next_write()
        mem_copy(sb[0:k_scale_len, 0:tile_rows],
                 tile_slice(scale_w, (tile_rows, k_scale_len), (out_tile, 0)).permute(1, 0),
                 options=copy_options(l2_cache_ctl=l2_policy))
        return self.b_scale_full.next_read()

    @jit
    def quant_qkv_x(self, x, x_fp8_gm, x_scale_gm, quant_flag, tokens):
        # 阶段 1：逐 K panel 动态量化 X，写入 GM scratch。每个 AIV 只处理自己
        # 负责的 M_TILE 行块（get_subblock_id 拆分 Vector 子块，避免重复量化）。
        aiv = get_block_idx() * 2 + get_subblock_id()
        aiv_count = get_block_num() * 2
        token_blocks = (tokens + M_TILE - 1) // M_TILE
        for tb in range(aiv, token_blocks, aiv_count):
            token = tb * M_TILE
            valid = min(M_TILE, tokens - token)
            for panel in dsl_range(HIDDEN_SIZE // K_PANEL):
                self.quant_stage(x, x_fp8_gm, x_scale_gm, token, valid, panel)
            with vf(mode="simd"):
                mask, _ = update_mask(1, elem_bits=32)
                vstore(self.flag_ub, 0, vdups(1, dtypes.int32, mask=mask), mask)
                vmem_bar("vst_vld")
            mem_copy(quant_flag[tb:tb + 1,], self.flag_ub[0:1,])
            vec_sync_all()

    @jit
    def matmul_qkv_mx(self, x_fp8_gm, x_scale_gm, weight, scale_w, quant_flag, token_start, valid_rows, column_start, column_count, short: bool = False):
        # 阶段 2：读回 GM + 权重，逐 panel MX matmul 累加。scale 一次性预读 L1。
        rows = 16 if const_expr(short) else self.rows
        c = self.c.next_write().reinterpret(layout=make_layout((rows, N_TILE)), data_format="nz")
        cube_busy_wait(quant_flag[token_start // M_TILE], 1)
        # X scale 预读：完整 K 的 [in/32, M]，permute 一次，56 panel 复用。
        sa_full = self.a_scale_full.next_write()
        mem_copy(sa_full[0:HIDDEN_SIZE // MX_GROUP, 0:valid_rows],
                 x_scale_gm[token_start:token_start + valid_rows, 0:HIDDEN_SIZE // MX_GROUP].permute(1, 0),
                 options=copy_options(l2_cache_ctl=self.hidden_l2))
        sa_slot = self.a_scale_full.next_read()
        # weight scale 预读：完整 K 的 [in/32, N]，permute 一次，56 panel 复用。
        if column_start % N_TILE == 0 and column_count == N_TILE:
            sb_slot = self.load_mx_scale(scale_w, column_start // N_TILE, N_TILE, HIDDEN_SIZE // MX_GROUP, self.qkv_l2)
            for panel in range(HIDDEN_SIZE // K_PANEL):
                a = self.a_fp8.next_write()
                mem_copy(a[0:valid_rows, 0:K_PANEL],
                         x_fp8_gm[token_start:token_start + valid_rows, panel * K_PANEL:(panel + 1) * K_PANEL])
                as_ = tile_slice(sa_slot, (K_PANEL // MX_GROUP, rows), (panel, 0))
                b = self.load_mx(weight, column_start // N_TILE, panel, N_TILE, self.qkv_l2)
                bs = tile_slice(sb_slot, (K_PANEL // MX_GROUP, N_TILE), (panel, 0))
                self.accumulate_mx(c, a, as_, b, bs, panel == 0, short)
        else:
            sb_slot = self.b_scale_full.next_write()
            for half in range_constexpr(2):
                if half * HEAD_DIM < column_count:
                    mem_copy(sb_slot[0:HIDDEN_SIZE // MX_GROUP, half * HEAD_DIM:(half + 1) * HEAD_DIM],
                             tile_slice(scale_w, (HEAD_DIM, HIDDEN_SIZE // MX_GROUP), (column_start // HEAD_DIM + half, 0)).permute(1, 0),
                             options=copy_options(l2_cache_ctl=self.qkv_l2))
            sb_slot = self.b_scale_full.next_read()
            for panel in range(HIDDEN_SIZE // K_PANEL):
                a = self.a_fp8.next_write()
                mem_copy(a[0:valid_rows, 0:K_PANEL],
                         x_fp8_gm[token_start:token_start + valid_rows, panel * K_PANEL:(panel + 1) * K_PANEL])
                as_ = tile_slice(sa_slot, (K_PANEL // MX_GROUP, rows), (panel, 0))
                for half in range_constexpr(2):
                    if half * HEAD_DIM < column_count:
                        b = self.load_mx(weight, column_start // HEAD_DIM + half, panel, HEAD_DIM, self.qkv_l2)
                        bs = tile_slice(sb_slot, (K_PANEL // MX_GROUP, HEAD_DIM), (panel, half))
                        self.accumulate_mx(c[0:rows, half * HEAD_DIM:(half + 1) * HEAD_DIM], a, as_, b, bs, panel == 0, short)
        return self.c.next_read().reinterpret(layout=make_layout((rows, N_TILE)), data_format="nz")

    @jit
    def quant_stage(self, x, x_fp8_gm, x_scale_gm, token_start, valid_rows, panel):
        # 完整 K_PANEL：X 动态量化 -> GM scratch。
        k_gm = panel * K_PANEL
        s_gm = k_gm // MX_GROUP
        x_fp8_full = self.x_fp8_ub.next_write()
        x_scale_full = self.x_scale_ub.next_write()
        for ksub in range_constexpr(K_PANEL // K_STEP):
            k_off = ksub * K_STEP
            mem_copy(self.x_ub.next_write()[0:valid_rows, 0:K_STEP],
                     x[token_start:token_start + valid_rows, k_gm + k_off:k_gm + k_off + K_STEP],
                     options=copy_options(l2_cache_ctl=self.hidden_l2))
            x_ub = self.x_ub.next_read()
            _quantize_x_payload(x_ub, x_fp8_full, x_scale_full, valid_rows, K_STEP,
                                k_off, ksub * (K_STEP // MX_GROUP))
        x_fp8 = self.x_fp8_ub.next_read()
        x_scale = self.x_scale_ub.next_read()
        mem_copy(x_fp8_gm[token_start:token_start + valid_rows, k_gm:k_gm + K_PANEL], x_fp8[0:valid_rows, 0:K_PANEL])
        mem_copy(x_scale_gm[token_start:token_start + valid_rows, s_gm:s_gm + K_PANEL // MX_GROUP],
                 x_scale[0:valid_rows, 0:K_PANEL // MX_GROUP])

    @jit
    def auxiliary(self, x, fa_weight, beta_weight, token_start, valid_rows):
        c = self.c.next_write().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")
        for panel in range(HIDDEN_SIZE // K_PANEL):
            a = self.a.next_write()
            mem_copy(a[0:valid_rows, 0:K_PANEL], x[token_start:token_start + valid_rows, panel * K_PANEL:(panel + 1) * K_PANEL],
                options=copy_options(l2_cache_ctl=self.hidden_l2))
            heads = beta_weight.shape[0]
            columns = LOW_RANK + ((heads + 15) // 16) * 16
            b = self.b.next_write().reinterpret(layout=make_layout((columns, K_PANEL)), data_format="nz")
            mem_copy(b[0:LOW_RANK, 0:K_PANEL], tile_slice(fa_weight, (LOW_RANK, K_PANEL), (0, panel)),
                options=copy_options(l2_cache_ctl=self.small_l2))
            mem_copy(b[LOW_RANK:LOW_RANK + heads, 0:K_PANEL], tile_slice(beta_weight, (heads, K_PANEL), (0, panel)),
                options=copy_options(l2_cache_ctl=self.small_l2))
            b = self.b.next_read().reinterpret(layout=make_layout((columns, K_PANEL)), data_format="nz")
            self.accumulate(c[0:self.rows, 0:columns], a, b, panel == 0)
        return self.c.next_read().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")

    @jit
    def small_hidden(self, x, weight, token_start, valid_rows):
        width = weight.shape[0]
        columns = ((width + 15) // 16) * 16
        c = self.c.next_write().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")
        for panel in range(HIDDEN_SIZE // K_PANEL):
            a = self.a.next_write()
            mem_copy(a[0:valid_rows, 0:K_PANEL], x[token_start:token_start + valid_rows, panel * K_PANEL:(panel + 1) * K_PANEL],
                options=copy_options(l2_cache_ctl=self.hidden_l2))
            b = self.b.next_write().reinterpret(layout=make_layout((columns, K_PANEL)), data_format="nz")
            mem_copy(b[0:width, 0:K_PANEL], tile_slice(weight, (width, K_PANEL), (0, panel)),
                options=copy_options(l2_cache_ctl=self.small_l2))
            b = self.b.next_read().reinterpret(layout=make_layout((columns, K_PANEL)), data_format="nz")
            self.accumulate(c[0:self.rows, 0:columns], a, b, panel == 0)
        return self.c.next_read().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")

    @jit
    def accumulate_low_rank(self, c, b, fa):
        # ``b`` 为 [N, K]，直接按 K 的 part 切进 L0B，无需转置。
        for part in range(LOW_RANK // K_STEP):
            left = self.l0a.next_write()
            right = self.l0b.next_write().reinterpret(layout=make_layout((b.shape[0], K_STEP)), data_format="nz")
            mem_copy(left, tile_slice(fa, (self.rows, K_STEP), (0, part)))
            mem_copy(right, tile_slice(b, (b.shape[0], K_STEP), (0, part)))
            matmul(c, left, right, init=part == 0)

    @jit
    def resident_low_rank(self, fb_weight, first_head, head_count):
        c = self.c.next_write().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")
        if head_count == 2:
            b = self.load_nz(fb_weight, first_head // 2, 0, N_TILE, LOW_RANK, self.small_l2)
            self.accumulate_low_rank(c, b, self.fa)
        else:
            b = self.load_nz(fb_weight, first_head, 0, HEAD_DIM, LOW_RANK, self.small_l2)
            self.accumulate_low_rank(c[0:self.rows, 0:HEAD_DIM], b, self.fa)
        return self.c.next_read().reinterpret(layout=make_layout((self.rows, N_TILE)), data_format="nz")


class Vector:
    """Keep BF16 projection/Conv boundaries and FP32 norm/activation arithmetic."""

    def __init__(self, inplace=False, mx: bool = False):
        self.inplace = inplace
        self.raw = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((VECTOR_ROWS, HEAD_DIM)), depth=(3 if inplace else 2) - (1 if mx else 0))
        self.output = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((VECTOR_ROWS, HEAD_DIM)))
        if inplace:
            self.sink = Buffer(MemLoc.UB, dtypes.float32, make_layout((VL,)))
        else:
            self.gate = Buffer(MemLoc.UB, dtypes.float32, make_layout((VECTOR_ROWS, HEAD_DIM)))
        self.history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * HALO_ROWS, HEAD_DIM)))
        self.stage = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((TAIL_ROWS, HEAD_DIM)))
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((4, HEAD_DIM)))
        self.bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((HEAD_DIM,)))
        self.alpha = Buffer(MemLoc.UB, dtypes.float32, make_layout((1,)))
        self.flag_send = Buffer(MemLoc.UB, dtypes.int32, make_layout((FLAG_STRIDE,)))
        self.flag_read = Buffer(MemLoc.UB, dtypes.int32, make_layout((FLAG_STRIDE,)))

    @jit
    def consume_inactive(self, raw):
        # An inactive head still drains the Cube-to-UB buffer handoff.
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            if const_expr(self.inplace):
                vstore(self.sink, 0, vload(raw, 0), mask)
            else:
                vstore(self.gate, 0, vload(raw, 0), mask)
            vmem_bar("vst_vld")

    @jit
    def zero_history(self):
        with vf(mode="simd"):
            mask, _ = update_mask(HEAD_DIM, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=mask)
            for row in range(3 * HALO_ROWS):
                vstore(self.history, row * HEAD_DIM, zero, mask)
            vmem_bar("vst_vld")

    @jit
    def activate_gate(self, raw, valid_rows, lower_bound, chunk_size):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32, mask=mask)
            bound = vdups(lower_bound, dtypes.float32, mask=mask)
            for half in range(HEAD_DIM // VL):
                alpha = vload_broadcast(self.alpha, 0)
                negative_alpha = vmuls(vexp(alpha, mask=mask), -1.0, mask=mask)
                bias = vload(self.bias, half * VL)
                prefix = vdups(0.0, dtypes.float32, mask=mask)
                for row in dsl_range(0, valid_rows, 1, unroll=2):
                    if row % dtypes.int32(chunk_size) == 0:
                        prefix = vdups(0.0, dtypes.float32, mask=mask)
                    offset = row * HEAD_DIM + half * VL
                    bf16 = vcast(vload(raw, offset), dtypes.bfloat16, mask=mask)
                    value = vcast(bf16, dtypes.float32, mask=mask)
                    logit = vmul(negative_alpha, vadd(value, bias, mask=mask), mask=mask)
                    denominator = vadd(one, vexp(logit, mask=mask), mask=mask)
                    activated = vdiv(bound, denominator, mask=mask)
                    prefix = vadd(prefix, activated, mask=mask)
                    if const_expr(self.inplace):
                        vstore(raw, offset, prefix, mask)
                    else:
                        vstore(self.gate, offset, prefix, mask)
            vmem_bar("vst_vld")

    @jit
    def convolve(self, raw, valid_rows, group, normalize: bool):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for half in range(HEAD_DIM // VL):
                offset = half * VL
                hbase = group * HALO_ROWS * HEAD_DIM + offset
                x0 = vcast(vload_unpack(self.history, hbase, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                x1 = vcast(vload_unpack(self.history, hbase + HEAD_DIM, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                x2 = vcast(vload_unpack(self.history, hbase + 2 * HEAD_DIM, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w0 = vcast(vload_unpack(self.weight, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w1 = vcast(vload_unpack(self.weight, HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w2 = vcast(vload_unpack(self.weight, 2 * HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w3 = vcast(vload_unpack(self.weight, 3 * HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                for row in dsl_range(0, valid_rows, 1, unroll=2):
                    raw_value = vload(raw, row * HEAD_DIM + offset)
                    current_bf16 = vcast(raw_value, dtypes.bfloat16, mask=mask)
                    current = vcast(current_bf16, dtypes.float32, mask=mask)
                    value = vmul(x0, w0, mask=mask)
                    value = vmadd(x1, w1, value, mask=mask)
                    value = vmadd(x2, w2, value, mask=mask)
                    value = vmadd(current, w3, value, mask=mask)
                    denominator = vadds(vexp(vneg(value, mask=mask), mask=mask), 1.0, mask=mask)
                    activated = vdiv(value, denominator, mask=mask)
                    rounded = vcast(activated, dtypes.bfloat16, mask=mask)
                    vstore_pack(self.output, row * HEAD_DIM + offset, rounded, mask, pack_mode=PackMode.B32_TO_B16)
                    if row == valid_rows - 1:
                        vstore_pack(self.history, hbase, vcast(x1, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, hbase + HEAD_DIM, vcast(x2, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, hbase + 2 * HEAD_DIM, vcast(current, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = current
            vmem_bar("vst_vld")
        if const_expr(normalize):
            self.normalize(valid_rows)

    @jit
    def convolve_bf16(self, raw, valid_rows, group, normalize: bool):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for half in range(HEAD_DIM // VL):
                offset = half * VL
                hbase = group * HALO_ROWS * HEAD_DIM + offset
                x0 = vcast(vload_unpack(self.history, hbase, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                x1 = vcast(vload_unpack(self.history, hbase + HEAD_DIM, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                x2 = vcast(vload_unpack(self.history, hbase + 2 * HEAD_DIM, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w0 = vcast(vload_unpack(self.weight, offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w1 = vcast(vload_unpack(self.weight, HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w2 = vcast(vload_unpack(self.weight, 2 * HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                w3 = vcast(vload_unpack(self.weight, 3 * HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                for row in dsl_range(0, valid_rows, 1, unroll=2):
                    current_bf16 = vload_unpack(raw, row * HEAD_DIM + offset, unpack_mode=UnpackMode.B16_TO_B32)
                    current = vcast(current_bf16, dtypes.float32, mask=mask)
                    value = vmul(x0, w0, mask=mask)
                    value = vmadd(x1, w1, value, mask=mask)
                    value = vmadd(x2, w2, value, mask=mask)
                    value = vmadd(current, w3, value, mask=mask)
                    denominator = vadds(vexp(vneg(value, mask=mask), mask=mask), 1.0, mask=mask)
                    activated = vdiv(value, denominator, mask=mask)
                    rounded = vcast(activated, dtypes.bfloat16, mask=mask)
                    vstore_pack(self.output, row * HEAD_DIM + offset, rounded, mask, pack_mode=PackMode.B32_TO_B16)
                    if row == valid_rows - 1:
                        vstore_pack(self.history, hbase, vcast(x1, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, hbase + HEAD_DIM, vcast(x2, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                        vstore_pack(self.history, hbase + 2 * HEAD_DIM, vcast(current, dtypes.bfloat16, mask=mask), mask, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = current
            vmem_bar("vst_vld")
        if const_expr(normalize):
            self.normalize(valid_rows)

    @jit
    def normalize(self, valid_rows):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            lane0, _ = update_mask(1, elem_bits=32)
            one = vdups(1.0, dtypes.float32, mask=mask)
            for row in dsl_range(0, valid_rows, 1, unroll=2):
                first = vcast(vload_unpack(self.output, row * HEAD_DIM, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                second = vcast(vload_unpack(self.output, row * HEAD_DIM + VL, unpack_mode=UnpackMode.B16_TO_B32), dtypes.float32, mask=mask)
                total = vadd(vreduce_sum(vmul(first, first, mask=mask), mask=mask),
                             vreduce_sum(vmul(second, second, mask=mask), mask=mask), mask=lane0)
                root = vsqrt(vadds(total, 1e-6, mask=lane0), mask=lane0)
                inverse = vdiv(one, vdup(root, mask=mask), mask=mask)
                q0 = vcast(vmul(first, inverse, mask=mask), dtypes.bfloat16, mask=mask)
                q1 = vcast(vmul(second, inverse, mask=mask), dtypes.bfloat16, mask=mask)
                vstore_pack(self.output, row * HEAD_DIM, q0, mask, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.output, row * HEAD_DIM + VL, q1, mask, pack_mode=PackMode.B32_TO_B16)
            vmem_bar("vst_vld")

    @jit
    def prepare_raw_flag(self, raw, rows):
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            for row in dsl_range(0, rows, 1, unroll=2):
                for half in range(HEAD_DIM // VL):
                    offset = row * HEAD_DIM + half * VL
                    rounded = vcast(vload(raw, offset), dtypes.bfloat16, mask=mask)
                    vstore_pack(self.output, offset, rounded, mask, pack_mode=PackMode.B32_TO_B16)
            flag_mask, _ = update_mask(FLAG_STRIDE, elem_bits=32)
            ones = vdups(1, dtypes.int32, mask=flag_mask)
            vstore(self.flag_send, 0, ones, flag_mask)
            vmem_bar("vst_vld")

    @jit
    def wait_tail(self, flags, offset):
        ready = dtypes.int32(0)
        while ready != 1:
            mem_copy(self.flag_read, flags[offset:offset + FLAG_STRIDE,])
            vec_sync_all()
            ready = self.flag_read[0]


@jit
def initialize_history_flags(conv, history_gm, flags, metadata, cache_length, conv_stride0):
    zeros = Buffer(MemLoc.UB, dtypes.int32, make_layout((1024,)))
    history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((HALO_ROWS, HEAD_DIM)))
    subblock = get_subblock_id()
    heads = metadata[HEADER_HEADS]
    with vf(mode="simd"):
        mask, _ = update_mask(VL, elem_bits=32)
        zero = vdups(0, dtypes.int32, mask=mask)
        for part in range_constexpr(1024 // VL):
            vstore(zeros, part * VL, zero, mask)
        vmem_bar("vst_vld")
    lane = get_block_idx() * 2 + subblock
    for block in range(lane, (flags.shape[0] + 1023) // 1024, get_block_num() * 2):
        first = block * 1024
        count = min(1024, flags.shape[0] - first)
        mem_copy(flags[first:first + count,], zeros[0:count,])
    # The recipe's causal_conv1d_fn keeps the K-1 history rows at the FRONT of
    # each cache row (offset 0); the trailing rows are the speculative next_n
    # prefix of the FIFO window.
    history_start = 0
    hist_stride = HALO_ROWS * 3 * heads * HEAD_DIM
    for task in range(get_block_idx(), metadata[HEADER_AUX_COUNT], get_block_num()):
        record = HEADER_WORDS + task * TASK_WORDS
        if metadata[record + 3] == 0 and metadata[record + 7] == 1:
            batch = metadata[record]
            slot = metadata[record + 6]
            for channel_head in range(subblock, 3 * heads, 2):
                column = channel_head * HEAD_DIM
                mem_copy(history, state_slot(conv, slot, conv_stride0, cache_length, 3 * heads * HEAD_DIM)[history_start:history_start + HALO_ROWS, column:column + HEAD_DIM],
                    options=copy_options(l2_cache_ctl=L2_KEEP))
                mem_copy(state_slot(history_gm, batch, hist_stride, HALO_ROWS, 3 * heads * HEAD_DIM)[0:HALO_ROWS, column:column + HEAD_DIM], history,
                    options=copy_options(l2_cache_ctl=L2_KEEP))


@jit
def consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v,
                metadata, record, pair, group: int, cache_length, conv_stride0):
    # heads 从 metadata 读取（权重统一为 [out,in] 布局，qkv 在 MX/BF16 下都是 out-major）。
    heads = metadata[HEADER_HEADS]
    batch = metadata[record]
    base = metadata[record + 1]
    length = metadata[record + 2]
    tile = metadata[record + 3]
    slot = metadata[record + 6]
    token = base + tile * M_TILE
    valid = min(M_TILE, length - tile * M_TILE)
    head = pair * 2 + get_subblock_id()
    first_head = pair * 2
    head_count = min(2, heads - first_head)
    column = (group * heads + head) * HEAD_DIM
    vector.zero_history()
    tail_slot = base // M_TILE + batch + tile
    pairs = (heads + 1) // 2
    if head < heads:
        mem_copy(vector.weight, conv_weight[0:4, column:column + HEAD_DIM],
            options=copy_options(l2_cache_ctl=projection.small_l2))
    if const_expr(isinstance(qkv_weight, _MXQKVWeight)):
        result = projection.matmul_qkv_mx(qkv_weight.x_fp8, qkv_weight.x_scale, qkv_weight.data, qkv_weight.scale,
            qkv_weight.quant_flag, token, valid, (group * heads + first_head) * HEAD_DIM, head_count * HEAD_DIM)
    else:
        result = projection.hidden(x, qkv_weight, token, valid, (group * heads + first_head) * HEAD_DIM, head_count * HEAD_DIM)
    publish_column = (group * heads + first_head) * HEAD_DIM
    mem_copy(state_slot(tail, tail_slot, TAIL_ROWS * 3 * heads * HEAD_DIM, TAIL_ROWS, 3 * heads * HEAD_DIM)[0:TAIL_ROWS, publish_column:publish_column + head_count * HEAD_DIM],
        result[M_TILE - TAIL_ROWS:M_TILE, 0:head_count * HEAD_DIM],
        options=copy_options(l2_cache_ctl=L2_LAST))
    # Complete the raw tail before the paired AIV publishes its ready flag.
    if const_expr(vector.inplace):
        cube_sync_pipe(PIPE.FIXPIPE)
    else:
        cube_sync_all()
    # Publish before waiting for the preceding row block, so waits only depend on earlier tasks.
    ready = (tail_slot * 3 * pairs + group * pairs + pair) * FLAG_STRIDE
    for part in range_constexpr(2):
        if valid > part * VECTOR_ROWS:
            rows = min(VECTOR_ROWS, valid - part * VECTOR_ROWS)
            mem_copy(vector.raw.next_write(), result[part * VECTOR_ROWS:(part + 1) * VECTOR_ROWS, 0:N_TILE].partition(dim=1))
            raw = vector.raw.next_read()
            if part == 0:
                if head < heads:
                    vector.prepare_raw_flag(raw, rows)
                else:
                    vector.consume_inactive(raw)
                if get_subblock_id() == 0:
                    mem_copy(flags[ready:ready + FLAG_STRIDE,], vector.flag_send)
                    vec_sync_all()
                if head < heads:
                    if tile > 0:
                        previous = ((tail_slot - 1) * 3 * pairs + group * pairs + pair) * FLAG_STRIDE
                        vector.wait_tail(flags, previous)
                        mem_copy(vector.history[group * HALO_ROWS:(group + 1) * HALO_ROWS, 0:HEAD_DIM],
                            state_slot(tail, tail_slot - 1, TAIL_ROWS * 3 * heads * HEAD_DIM, TAIL_ROWS, 3 * heads * HEAD_DIM)[TAIL_ROWS - HALO_ROWS:TAIL_ROWS, column:column + HEAD_DIM],
                            options=copy_options(l2_cache_ctl=L2_LAST))
                    elif metadata[record + 7] == 1:
                        mem_copy(vector.history[group * HALO_ROWS:(group + 1) * HALO_ROWS, 0:HEAD_DIM],
                            state_slot(history_gm, batch, HALO_ROWS * 3 * heads * HEAD_DIM, HALO_ROWS, 3 * heads * HEAD_DIM)[0:HALO_ROWS, column:column + HEAD_DIM],
                            options=copy_options(l2_cache_ctl=L2_KEEP))
                    vector.convolve_bf16(vector.output, rows, group, group < 2)
            else:
                if head < heads:
                    vector.convolve(raw, rows, group, group < 2)
                else:
                    vector.consume_inactive(raw)
            if head < heads:
                first = token + part * VECTOR_ROWS
                if group == 0:
                    mem_copy(q[first:first + rows, head * HEAD_DIM:(head + 1) * HEAD_DIM], vector.output[0:rows, 0:HEAD_DIM],
                        options=copy_options(l2_cache_ctl=projection.output_l2))
                elif group == 1:
                    mem_copy(k[first:first + rows, head * HEAD_DIM:(head + 1) * HEAD_DIM], vector.output[0:rows, 0:HEAD_DIM],
                        options=copy_options(l2_cache_ctl=projection.output_l2))
                else:
                    mem_copy(v[first:first + rows, head * HEAD_DIM:(head + 1) * HEAD_DIM], vector.output[0:rows, 0:HEAD_DIM],
                        options=copy_options(l2_cache_ctl=projection.output_l2))
    if head < heads and tile * M_TILE + valid == length and slot > 0:
        # Conv cache layout: [history(K-1) | next_n], history lives in the first
        # HALO_ROWS rows (matching causal_conv1d_fn). Refresh as a sliding window
        # built from ``cat(history, x)[-cache_length:]``: the history shifts left,
        # then the tail of this sequence (last-tile result plus the preceding
        # tile's tail) fills the trailing rows.
        tail_len = min(length, cache_length)
        seq_start = cache_length - tail_len
        hist_keep = min(HALO_ROWS, seq_start)
        cur_n = min(valid, tail_len)
        prev_n = tail_len - cur_n
        slot_view = state_slot(conv, slot, conv_stride0, cache_length, 3 * heads * HEAD_DIM)
        if hist_keep > 0:
            if metadata[record + 7] == 1:
                mem_copy(vector.stage[0:hist_keep, 0:HEAD_DIM],
                    slot_view[HALO_ROWS - hist_keep:HALO_ROWS, column:column + HEAD_DIM],
                    options=copy_options(l2_cache_ctl=L2_KEEP))
                vec_sync_all()
                mem_copy(slot_view[seq_start - hist_keep:seq_start, column:column + HEAD_DIM],
                    vector.stage[0:hist_keep, 0:HEAD_DIM],
                    options=copy_options(l2_cache_ctl=L2_KEEP))
            else:
                with vf(mode="simd"):
                    zero_mask, _ = update_mask(HEAD_DIM, elem_bits=16)
                    zero = vdups(0.0, dtypes.bfloat16, mask=zero_mask)
                    for row in dsl_range(0, hist_keep, 1, unroll=2):
                        vstore(vector.stage, row * HEAD_DIM, zero, zero_mask)
                    vmem_bar("vst_vld")
                mem_copy(slot_view[seq_start - hist_keep:seq_start, column:column + HEAD_DIM],
                    vector.stage[0:hist_keep, 0:HEAD_DIM],
                    options=copy_options(l2_cache_ctl=L2_KEEP))
        if prev_n > 0:
            tail_view = state_slot(tail, tail_slot - 1, TAIL_ROWS * 3 * heads * HEAD_DIM, TAIL_ROWS, 3 * heads * HEAD_DIM)
            mem_copy(vector.stage[0:prev_n, 0:HEAD_DIM],
                tail_view[TAIL_ROWS - prev_n:TAIL_ROWS, column:column + HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_LAST))
            mem_copy(slot_view[seq_start:seq_start + prev_n, column:column + HEAD_DIM],
                vector.stage[0:prev_n, 0:HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_KEEP))
        if cur_n > 0 and seq_start > 0:
            tail_scrub = state_slot(tail, tail_slot, TAIL_ROWS * 3 * heads * HEAD_DIM, TAIL_ROWS, 3 * heads * HEAD_DIM)
            mem_copy(tail_scrub[0:TAIL_ROWS, publish_column:publish_column + head_count * HEAD_DIM],
                result[0:TAIL_ROWS, 0:head_count * HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_LAST))
            cube_sync_all()
            mem_copy(vector.stage[0:cur_n, 0:HEAD_DIM],
                tail_scrub[0:cur_n, column:column + HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_LAST))
            vec_sync_all()
            mem_copy(slot_view[seq_start + prev_n:cache_length, column:column + HEAD_DIM],
                vector.stage[0:cur_n, 0:HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_KEEP))
        elif cur_n > 0 and get_subblock_id() == 0:
            mem_copy(slot_view[seq_start + prev_n:cache_length, publish_column:publish_column + head_count * HEAD_DIM],
                result[valid - cur_n:valid, 0:head_count * HEAD_DIM],
                options=copy_options(l2_cache_ctl=L2_KEEP))


@jit
def consume_auxiliary(projection, vector, x, fa_weight, beta_weight, beta_gm, metadata, record):
    heads = beta_weight.shape[0]
    token = metadata[record + 1] + metadata[record + 3] * M_TILE
    valid = min(M_TILE, metadata[record + 2] - metadata[record + 3] * M_TILE)
    result = projection.auxiliary(x, fa_weight, beta_weight, token, valid)
    mem_copy(projection.fa, result[0:M_TILE, 0:LOW_RANK])
    mem_copy(vector.raw.next_write(), result[0:M_TILE, LOW_RANK:N_TILE].partition(dim=0))
    raw = vector.raw.next_read()
    local_valid = min(VECTOR_ROWS, max(0, valid - get_subblock_id() * VECTOR_ROWS))
    with vf(mode="simd"):
        mask, _ = update_mask(VL, elem_bits=32)
        one = vdups(1.0, dtypes.float32, mask=mask)
        for row in dsl_range(0, local_valid, 1, unroll=2):
            for half in range(HEAD_DIM // VL):
                offset = row * HEAD_DIM + half * VL
                rounded = vcast(vload(raw, offset), dtypes.bfloat16, mask=mask)
                value = vcast(rounded, dtypes.float32, mask=mask)
                denominator = vadd(one, vexp(vneg(value, mask=mask), mask=mask), mask=mask)
                vstore(vector.gate, offset, vdiv(one, denominator, mask=mask), mask)
        vmem_bar("vst_vld")
    if local_valid > 0:
        first = token + get_subblock_id() * VECTOR_ROWS
        mem_copy(beta_gm[first:first + local_valid, 0:heads], vector.gate[0:local_valid, 0:heads],
            options=copy_options(l2_cache_ctl=projection.output_l2))


@jit
def consume_auxiliary_t256(projection, vector, x, fa_weight, beta_weight, beta_gm, metadata, record):
    heads = beta_weight.shape[0]
    token = metadata[record + 1] + metadata[record + 3] * M_TILE
    valid = min(M_TILE, metadata[record + 2] - metadata[record + 3] * M_TILE)
    result = projection.auxiliary(x, fa_weight, beta_weight, token, valid)
    mem_copy(projection.fa, result[0:M_TILE, 0:LOW_RANK])
    mem_copy(vector.raw.next_write(), result[0:M_TILE, LOW_RANK:N_TILE].partition(dim=0))
    raw = vector.raw.next_read()
    local_valid = min(VECTOR_ROWS, max(0, valid - get_subblock_id() * VECTOR_ROWS))
    with vf(mode="simd"):
        full, _ = update_mask(VL, elem_bits=32)
        one = vdups(1.0, dtypes.float32, mask=full)
        for row in dsl_range(0, local_valid, 1, unroll=2):
            for half in range((heads + VL - 1) // VL):
                mask, _ = update_mask(min(VL, heads - half * VL), elem_bits=32)
                offset = row * HEAD_DIM + half * VL
                rounded = vcast(vload(raw, offset), dtypes.bfloat16, mask=mask)
                value = vcast(rounded, dtypes.float32, mask=mask)
                denominator = vadd(one, vexp(vneg(value, mask=mask), mask=mask), mask=mask)
                vstore(raw, offset, vdiv(one, denominator, mask=mask), mask)
        vmem_bar("vst_vld")
    if local_valid > 0:
        first = token + get_subblock_id() * VECTOR_ROWS
        mem_copy(beta_gm[first:first + local_valid, 0:heads], raw[0:local_valid, 0:heads],
            options=copy_options(l2_cache_ctl=projection.output_l2))


@jit
def consume_fa(projection, x, fa_weight, metadata, record):
    token = metadata[record + 1] + metadata[record + 3] * M_TILE
    valid = min(M_TILE, metadata[record + 2] - metadata[record + 3] * M_TILE)
    result = projection.small_hidden(x, fa_weight, token, valid)
    mem_copy(projection.fa, result[0:M_TILE, 0:LOW_RANK])


@jit
def consume_gate(projection, vector, fb_weight, g, A_log, dt_bias, metadata, record, pair, lower_bound, chunk_size):
    heads = A_log.shape[0]
    token = metadata[record + 1] + metadata[record + 3] * M_TILE
    valid = min(M_TILE, metadata[record + 2] - metadata[record + 3] * M_TILE)
    first_head = pair * 2
    head = first_head + get_subblock_id()
    if head < heads:
        mem_copy(vector.bias, dt_bias[head:head + 1, 0:HEAD_DIM].flatten(),
            options=copy_options(l2_cache_ctl=L2_KEEP))
        mem_copy(vector.alpha, A_log[head:head + 1,],
            options=copy_options(l2_cache_ctl=L2_KEEP))
    result = projection.resident_low_rank(fb_weight, first_head, min(2, heads - first_head))
    for part in range_constexpr(2):
        if valid > part * VECTOR_ROWS:
            rows = min(VECTOR_ROWS, valid - part * VECTOR_ROWS)
            mem_copy(vector.raw.next_write(), result[part * VECTOR_ROWS:(part + 1) * VECTOR_ROWS, 0:N_TILE].partition(dim=1))
            raw = vector.raw.next_read()
            if head < heads:
                vector.activate_gate(raw, rows, lower_bound, chunk_size)
                first = token + part * VECTOR_ROWS
                if const_expr(vector.inplace):
                    mem_copy(g[first:first + rows, head * HEAD_DIM:(head + 1) * HEAD_DIM], raw[0:rows, 0:HEAD_DIM],
                        options=copy_options(l2_cache_ctl=projection.output_l2))
                else:
                    mem_copy(g[first:first + rows, head * HEAD_DIM:(head + 1) * HEAD_DIM], vector.gate[0:rows, 0:HEAD_DIM],
                        options=copy_options(l2_cache_ctl=projection.output_l2))
            else:
                vector.consume_inactive(raw)


@jit
def run_legacy_row_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2):
    projection = Projection(qkv_l2, small_l2, hidden_l2, output_l2, mx=isinstance(qkv_weight, _MXQKVWeight))
    vector = Vector(mx=isinstance(qkv_weight, _MXQKVWeight))
    heads = A_log.shape[0]
    pairs = (heads + 1) // 2
    aux = metadata[HEADER_AUX_COUNT]
    cores = get_block_num()
    groups = min(pairs, max(3, (cores + aux - 1) // aux))
    # Rows that fill complete owner rounds keep the coarse, low-overhead task
    # (few Cube->AIV handoffs). Only a small row remainder is split into
    # per-(pair,QKV) tasks: a whole extra coarse round on a handful of cores is
    # what dragged B=3/5/6 down to 68-80% MFU. Splitting is worthwhile only
    # while the remainder still fits in ~two fine rounds; otherwise the fine
    # tasks' own handoff cost dominates and the coarse path is faster.
    leftover = aux - (aux // cores) * cores if aux > cores else 0
    # Many small head pairs tolerate a longer remainder; larger pair counts
    # amortise the coarse task so only one or two leftover rows pay off.
    threshold = 4 - (pairs // 48) * 2
    batchable = leftover <= threshold
    bulk = aux - leftover if batchable else aux
    for task in range(get_block_idx(), bulk * groups, cores):
        row = task // groups
        owner = task % groups
        record = HEADER_WORDS + row * TASK_WORDS
        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, owner, 0, cache_length, conv_stride0)
        if owner == 0:
            consume_auxiliary(projection, vector, x, fa_weight, beta_weight, beta, metadata, record)
            for pair in range(pairs):
                consume_gate(projection, vector, fb_weight, g, A_log, dt_bias, metadata, record, pair, lower_bound, chunk_size)
                index = pair + 1
                qkv_pair = index // 3 * groups
                if qkv_pair < pairs:
                    if index % 3 == 0:
                        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 0, cache_length, conv_stride0)
                    elif index % 3 == 1:
                        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 1, cache_length, conv_stride0)
                    else:
                        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 2, cache_length, conv_stride0)
            for index in range(pairs + 1, ((pairs + groups - 1) // groups) * 3):
                qkv_pair = index // 3 * groups
                if index % 3 == 0:
                    consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 0, cache_length, conv_stride0)
                elif index % 3 == 1:
                    consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 1, cache_length, conv_stride0)
                else:
                    consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, qkv_pair, 2, cache_length, conv_stride0)
        else:
            for pair in range(owner, pairs, groups):
                for group in range_constexpr(3):
                    if pair != owner or group != 0:
                        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, pair, group, cache_length, conv_stride0)
    per_row = pairs + 1
    remaining = aux - bulk
    for task in range(get_block_idx(), remaining * per_row, cores):
        row = bulk + task // per_row
        slot = task % per_row
        record = HEADER_WORDS + row * TASK_WORDS
        if slot == 0:
            consume_auxiliary(projection, vector, x, fa_weight, beta_weight, beta, metadata, record)
            for pair in range(pairs):
                consume_gate(projection, vector, fb_weight, g, A_log, dt_bias, metadata, record, pair, lower_bound, chunk_size)
        else:
            pair = slot - 1
            for group in range_constexpr(3):
                consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags,
                    q, k, v, metadata, record, pair, group, cache_length, conv_stride0)


@jit
def run_t256_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2):
    projection = Projection(qkv_l2, small_l2, hidden_l2, output_l2, mx=isinstance(qkv_weight, _MXQKVWeight))
    vector = Vector(inplace=True, mx=isinstance(qkv_weight, _MXQKVWeight))
    heads = A_log.shape[0]
    pairs = (heads + 1) // 2
    aux = (x.shape[0] + M_TILE - 1) // M_TILE
    cores = get_block_num()
    groups = min(pairs, max(1, (cores + aux - 1) // aux))
    # Rows that fill complete owner rounds keep the coarse, low-overhead task
    # (few Cube->AIV handoffs). Only a small row remainder is split into
    # per-(pair,QKV) tasks: a whole extra coarse round on a handful of cores is
    # what dragged B=3/5/6 down to 68-80% MFU. Splitting is worthwhile only
    # while the remainder still fits in ~two fine rounds; otherwise the fine
    # tasks' own handoff cost dominates and the coarse path is faster.
    leftover = aux - (aux // cores) * cores if aux > cores else 0
    # Many small head pairs tolerate a longer remainder; larger pair counts
    # amortise the coarse task so only one or two leftover rows pay off.
    threshold = 4 - (pairs // 48) * 2
    batchable = leftover <= threshold
    bulk = aux - leftover if batchable else aux
    for task in range(get_block_idx(), bulk * groups, cores):
        row = task // groups
        owner = task % groups
        record = HEADER_WORDS + row * TASK_WORDS
        consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags, q, k, v, metadata, record, owner, 0, cache_length, conv_stride0)
        # Each owner computes the small Fa projection locally. This avoids a
        # global intermediate while distributing decay work over all owners.
        if owner == 0:
            consume_auxiliary_t256(projection, vector, x, fa_weight, beta_weight, beta, metadata, record)
        else:
            consume_fa(projection, x, fa_weight, metadata, record)
        for pair in range(owner, pairs, groups):
            consume_gate(projection, vector, fb_weight, g, A_log, dt_bias, metadata, record, pair, lower_bound, chunk_size)
            for group in range_constexpr(3):
                if pair != owner or group != 0:
                    consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags,
                        q, k, v, metadata, record, pair, group, cache_length, conv_stride0)
    per_row = pairs + 1
    remaining = aux - bulk
    for task in range(get_block_idx(), remaining * per_row, cores):
        row = bulk + task // per_row
        slot = task % per_row
        record = HEADER_WORDS + row * TASK_WORDS
        if slot == 0:
            consume_auxiliary_t256(projection, vector, x, fa_weight, beta_weight, beta, metadata, record)
            for pair in range(pairs):
                consume_gate(projection, vector, fb_weight, g, A_log, dt_bias, metadata, record, pair, lower_bound, chunk_size)
        else:
            pair = slot - 1
            for group in range_constexpr(3):
                consume_qkv(projection, vector, x, qkv_weight, conv_weight, conv, history_gm, tail, flags,
                    q, k, v, metadata, record, pair, group, cache_length, conv_stride0)


@jit
def run_row_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2):
    # B1 has one sequence, so its records exactly cover the global T/256 grid.
    # Keep the established path for head counts and batch modes not profiled here.
    if const_expr(A_log.shape[0] == 12):
        if metadata[HEADER_BATCH] == 1:
            run_t256_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2)
        else:
            run_legacy_row_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2)
    else:
        run_legacy_row_pipeline(x, qkv_weight, fa_weight, fb_weight, beta_weight, conv_weight, conv, history_gm, tail, flags,
                     q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                     qkv_l2, small_l2, hidden_l2, output_l2)


@kernel(profile=cannbotdsl.ProfileSpec(name="kda_prolog", op_type="KDAProlog",
    inputs=("x", "qkv_weight", "qkv_scale", "fa_weight", "fb_weight", "beta_weight", "conv_weight", "A_log", "dt_bias", "metadata"),
    outputs=("q", "k", "v", "g", "beta"), inouts=("conv", "x_fp8", "x_scale", "quant_flag")))
class kda_prolog_kernel:
    def __call__(self, x: Tensor, qkv_weight: Tensor, qkv_scale: Tensor, x_fp8: Tensor, x_scale: Tensor, quant_flag: Tensor,
                 fa_weight: Tensor, fb_weight: Tensor, beta_weight: Tensor, conv_weight: Tensor, conv: Tensor,
                 A_log: Tensor, dt_bias: Tensor, metadata: Tensor, tail: Tensor, history: Tensor, flags: Tensor,
                 q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, lower_bound: float, chunk_size: int,
                 cache_length: int, conv_stride0: int, qkv_l2: dtypes.int32, small_l2: dtypes.int32, hidden_l2: dtypes.int32, output_l2: dtypes.int32):
        if (metadata[HEADER_MAGIC] == MAGIC and metadata[HEADER_ABI] == ABI_VERSION
            and metadata[HEADER_STATUS] == STATUS_OK and metadata[HEADER_CORES] == get_block_num()
            and metadata[HEADER_HEADS] == A_log.shape[0] and metadata[HEADER_TOKENS] == x.shape[0]
            and metadata[HEADER_CHUNK_SIZE] == chunk_size):
            initialize_history_flags(conv, history, flags, metadata, cache_length, conv_stride0)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if const_expr(qkv_scale.shape[0] > 1):
                qkv = _MXQKVWeight(qkv_weight, qkv_scale, x_fp8, x_scale, quant_flag)
                qproj = Projection(qkv_l2, small_l2, hidden_l2, output_l2, mx=True, quant_only=True)
                qproj.quant_qkv_x(x, x_fp8, x_scale, quant_flag, x.shape[0])
            else:
                qkv = qkv_weight
            run_row_pipeline(x, qkv, fa_weight, fb_weight, beta_weight, conv_weight, conv, history, tail, flags,
                q, k, v, g, beta, A_log, dt_bias, metadata, lower_bound, chunk_size, cache_length, conv_stride0,
                qkv_l2, small_l2, hidden_l2, output_l2)


class KDAProlog:
    @host
    def run(self, x: Tensor, qkv_weight: Tensor, qkv_scale: Tensor, x_fp8: Tensor, x_scale: Tensor, quant_flag: Tensor,
            fa_weight: Tensor, fb_weight: Tensor, beta_weight: Tensor, conv_weight: Tensor, conv: Tensor, A_log: Tensor,
            dt_bias: Tensor, metadata: Tensor, tail: Tensor, history: Tensor, flags: Tensor,
            q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, lower_bound: float, chunk_size: int,
            cache_length: int, conv_stride0: int, cores: int, qkv_l2: dtypes.int32, small_l2: dtypes.int32, hidden_l2: dtypes.int32, output_l2: dtypes.int32):
        op = kda_prolog_kernel()
        op[cores](x, qkv_weight, qkv_scale, x_fp8, x_scale, quant_flag, fa_weight, fb_weight, beta_weight, conv_weight, conv,
            A_log, dt_bias, metadata, tail, history, flags, q, k, v, g, beta, lower_bound, chunk_size,
            cache_length, conv_stride0, qkv_l2, small_l2, hidden_l2, output_l2)


@compile_cache
def _compile_kda_prolog(num_heads, mx=False):
    total = cannbotdsl.Dim("T")
    heads = num_heads
    conv_words = cannbotdsl.Dim("CONV_WORDS")
    history_words = cannbotdsl.Dim("HISTORY_WORDS")
    words = cannbotdsl.Dim("META")
    spec = cannbotdsl.TensorSpec
    low, fp32 = dtypes.bfloat16, dtypes.float32
    def nz(shape):
        return spec(shape, low, storage_format="nz")
    qkv = spec((total, heads * HEAD_DIM), low)
    if mx:
        qkv_weight_spec = spec((3 * heads * HEAD_DIM, HIDDEN_SIZE), dtypes.float8_e4m3fn)
        qkv_scale_spec = spec((3 * heads * HEAD_DIM, HIDDEN_SIZE // MX_GROUP), dtypes.float8_e8m0)
        x_fp8_spec = spec((total, HIDDEN_SIZE), dtypes.float8_e4m3fn)
        x_scale_spec = spec((total, HIDDEN_SIZE // MX_GROUP), dtypes.float8_e8m0)
        quant_flag_spec = spec((cannbotdsl.Dim("TBLK"),), dtypes.int32)
    else:
        qkv_weight_spec = nz((3 * heads * HEAD_DIM, HIDDEN_SIZE))
        qkv_scale_spec = spec((1,), dtypes.uint8)
        x_fp8_spec = spec((1,), dtypes.uint8)
        x_scale_spec = spec((1,), dtypes.uint8)
        quant_flag_spec = spec((1,), dtypes.int32)
    return cannbotdsl.compile(KDAProlog().run,
        spec((total, HIDDEN_SIZE), low), qkv_weight_spec, qkv_scale_spec, x_fp8_spec, x_scale_spec, quant_flag_spec,
        nz((LOW_RANK, HIDDEN_SIZE)), nz((heads * HEAD_DIM, LOW_RANK)), nz((heads, HIDDEN_SIZE)),
        spec((4, 3 * heads * HEAD_DIM), low), spec((conv_words,), low), spec((heads,), fp32),
        spec((heads, HEAD_DIM), fp32), spec((words,), dtypes.int32), spec((cannbotdsl.Dim("TAIL_WORDS"),), low),
        spec((history_words,), low), spec((cannbotdsl.Dim("FLAG_WORDS"),), dtypes.int32), qkv, qkv, qkv,
        spec((total, heads * HEAD_DIM), fp32), spec((total, heads), fp32),
        fp32, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64,
        dtypes.int32, dtypes.int32, dtypes.int32, dtypes.int32)


def l2_policies(device, heads):
    props = torch.npu.get_device_properties(device)
    l2 = int(getattr(props, "L2_cache_size", 0)) or (112 << 20)
    qkv = HIDDEN_SIZE * 3 * heads * HEAD_DIM * 2
    small = (HIDDEN_SIZE * LOW_RANK + LOW_RANK * heads * HEAD_DIM + HIDDEN_SIZE * heads) * 2
    if qkv + small <= l2 * 3 // 4:
        qkv_policy = L2_KEEP
    elif qkv + small <= l2:
        qkv_policy = L2_LAST
    else:
        qkv_policy = L2_FIRST
    return qkv_policy, L2_KEEP, L2_FIRST, L2_BYPASS


def _require_nz_weights(weights):
    from torch_npu import get_npu_format

    if any(int(get_npu_format(weight)) != 29 or weight.storage_offset() != 0 for weight in weights):
        raise ValueError("projection weights must be complete FRACTAL_NZ allocations")


def _run_kda_prolog(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    metadata: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    qkv_projection_weight_mxscale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized Q and K, V, gate prefixes, beta and cache.

    Hidden states are contiguous BF16 [B,S,7168] or packed [T,7168]. The
    four NZ projection weights have logical shapes [3*N*128,7168],
    [128,7168], [N*128,128] and [N,7168]. No ND conversion occurs here.
    Conv weights are BF16 [4,3*N*128]. Conv cache is [pool,L,3*N*128].
    A_log and dt_bias are FP32 [N] and [N,128]. Gate prefixes reset per
    sequence and chunk_size (32 by default, or 64). ChunkFlashKDA applies
    the query scale while preparing its query operands.

    When ``qkv_projection_weight_mxscale`` is provided, QKV uses the A8W8
    MXFP8 path: ``qkv_projection_weight`` is contiguous E4M3 [3*N*128,7168]
    (out-major) and the scale is contiguous E8M0 [3*N*128,7168/64,2]. The
    activation X is dynamically quantized in-kernel before an MX matmul.
    """
    if hidden_states.dim() not in (2, 3) or hidden_states.shape[-1] != HIDDEN_SIZE or hidden_states.numel() == 0:
        raise ValueError("hidden_states must be BSH or TH with H=7168")
    if type(chunk_size) is not int or chunk_size not in (32, 64):
        raise ValueError("chunk_size must be 32 or 64")
    hidden = hidden_states.shape[-1]
    heads = A_log.numel()
    device = hidden_states.device
    mx = qkv_projection_weight_mxscale is not None
    if heads < 2 or heads > HEAD_DIM:
        raise ValueError("KDA Prolog supports 2 through 128 heads")
    if mx:
        if (qkv_projection_weight.dtype != torch.float8_e4m3fn
                or tuple(qkv_projection_weight.shape) != (3 * heads * HEAD_DIM, hidden)
                or qkv_projection_weight.device != device or not qkv_projection_weight.is_contiguous()):
            raise ValueError("qkv_projection_weight must be contiguous E4M3 [3*N*128, 7168] on the input device")
        scale = qkv_projection_weight_mxscale
        if (scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or scale.numel() != 3 * heads * HEAD_DIM * (hidden // MX_GROUP)
                or scale.device != device or not scale.is_contiguous()):
            raise ValueError("qkv_projection_weight_mxscale must be contiguous E8M0 [3*N*128, 7168/64, 2] on the input device")
    low_inputs = [("hidden_states", hidden_states, hidden_states.shape),
        ("decay_projection_a_weight", decay_projection_a_weight, (LOW_RANK, hidden)),
        ("decay_projection_b_weight", decay_projection_b_weight, (heads * HEAD_DIM, LOW_RANK)),
        ("beta_projection_weight", beta_projection_weight, (heads, hidden)),
        ("conv1d_weight", conv1d_weight, (4, 3 * heads * HEAD_DIM))]
    if not mx:
        low_inputs.insert(1, ("qkv_projection_weight", qkv_projection_weight, (3 * heads * HEAD_DIM, hidden)))
    for name, tensor, shape in low_inputs:
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != tuple(shape) or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16 {tuple(shape)} on the input device")
    if conv_state.dim() != 3 or conv_state.shape[1] < HALO_ROWS or conv_state.shape[1] > TAIL_ROWS or conv_state.shape[2] != 3 * heads * HEAD_DIM:
        raise ValueError("conv_state must be [pool,L,3*N*128] with 3<=L<=16")
    if conv_state.layout != torch.strided or conv_state.dtype != torch.bfloat16 or conv_state.device != device:
        raise ValueError("conv_state must be a BF16 strided tensor on the input device")
    if conv_state.is_conj() or conv_state.is_neg():
        raise ValueError("conv_state must not be a conjugate or negated view")
    # Only axis 0 may be non-contiguous (a paged pool); the other axes must
    # stay dense and the slot blocks must not overlap.
    expected = 1
    for axis in range(conv_state.ndim - 1, 0, -1):
        if conv_state.stride(axis) != expected:
            raise ValueError(f"conv_state axis {axis} must be contiguous")
        expected *= conv_state.shape[axis]
    if conv_state.stride(0) < expected:
        raise ValueError("conv_state slot stride must not overlap blocks")
    for name, tensor, dtype, shape in (("A_log", A_log, torch.float32, (heads,)), ("dt_bias", dt_bias, torch.float32, (heads, HEAD_DIM)),
        ("metadata", metadata, torch.int32, metadata.shape)):
        if tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape) or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} has invalid dtype, shape, device, or strides")
    if metadata.dim() != 1 or metadata.numel() < HEADER_WORDS:
        raise ValueError("metadata must include the complete KDA Prolog header")
    if not math.isfinite(float(lower_bound)) or not -5.0 <= float(lower_bound) <= 0.0:
        raise ValueError("lower_bound must be finite and in [-5,0]")
    if device.type not in ("npu", "privateuseone"):
        raise ValueError("KDA Prolog requires NPU tensors")
    if mx:
        _require_nz_weights((decay_projection_a_weight, decay_projection_b_weight, beta_projection_weight))
    else:
        _require_nz_weights((qkv_projection_weight, decay_projection_a_weight,
            decay_projection_b_weight, beta_projection_weight))
    tokens = hidden_states.numel() // hidden
    if hidden_states.dim() == 2:
        if (cu_seqlens is None or cu_seqlens.dtype != torch.int32 or cu_seqlens.dim() != 1
            or cu_seqlens.numel() < 2 or not cu_seqlens.is_contiguous() or cu_seqlens.device != device):
            raise ValueError("packed TH requires contiguous int32 cu_seqlens [B+1] on the input device")
        batch = cu_seqlens.numel() - 1
    else:
        batch = hidden_states.shape[0]
    shape = (*hidden_states.shape[:-1], heads, HEAD_DIM)
    q, k, v = (torch.empty(shape, dtype=torch.bfloat16, device=device) for _ in range(3))
    g = torch.empty(shape, dtype=torch.float32, device=device)
    beta = torch.empty(shape[:-1], dtype=torch.float32, device=device)
    slots = (tokens + M_TILE - 1) // M_TILE + batch
    tail = torch.empty((slots * TAIL_ROWS * 3 * heads * HEAD_DIM,), dtype=torch.bfloat16, device=device)
    history = torch.empty((batch, HALO_ROWS, 3 * heads * HEAD_DIM), dtype=torch.bfloat16, device=device)
    flags = torch.empty((slots * 3 * ((heads + 1) // 2) * FLAG_STRIDE,), dtype=torch.int32, device=device)
    qkv_l2, small_l2, hidden_l2, output_l2 = l2_policies(device, heads)
    compiled = _compile_kda_prolog(heads, mx)
    conv_stride0 = conv_state.stride(0)
    conv_flat_size = (conv_state.shape[0] - 1) * conv_stride0 + conv_state.shape[1] * conv_state.shape[2]
    conv_flat = conv_state.as_strided((conv_flat_size,), (1,))
    if mx:
        wqkv = qkv_projection_weight
        scale_flat = (qkv_projection_weight_mxscale.view(torch.float8_e8m0fnu)
                      if qkv_projection_weight_mxscale.dtype == torch.uint8 else qkv_projection_weight_mxscale)
        qkv_scale = scale_flat.reshape(3 * heads * HEAD_DIM, hidden // MX_GROUP).contiguous()
        x_fp8 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
        x_scale = torch.empty((tokens, hidden // MX_GROUP), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        quant_flag = torch.zeros((tokens + M_TILE - 1) // M_TILE, dtype=torch.int32, device=device)
    else:
        wqkv = qkv_projection_weight
        qkv_scale = torch.zeros(1, dtype=torch.uint8, device=device)
        x_fp8 = torch.zeros(1, dtype=torch.uint8, device=device)
        x_scale = torch.zeros(1, dtype=torch.uint8, device=device)
        quant_flag = torch.zeros(1, dtype=torch.int32, device=device)
    compiled(hidden_states.view(tokens, hidden), wqkv, qkv_scale, x_fp8, x_scale, quant_flag, decay_projection_a_weight,
        decay_projection_b_weight, beta_projection_weight, conv1d_weight, conv_flat, A_log, dt_bias, metadata,
        tail, history.reshape(-1), flags, q.view(tokens, heads * HEAD_DIM), k.view(tokens, heads * HEAD_DIM), v.view(tokens, heads * HEAD_DIM),
        g.view(tokens, heads * HEAD_DIM), beta.view(tokens, heads), float(lower_bound), chunk_size,
        conv_state.shape[1], conv_stride0, device_core_count(hidden_states), qkv_l2, small_l2, hidden_l2, output_l2)
    return q, k, v, g, beta, conv_state


# Fixed prefill chunk for the gate prefix sum (interface no longer exposes it).
PREFILL_CHUNK_SIZE = 64


def kda_prolog(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    metadata: torch.Tensor,
    *,
    cache_indices: torch.Tensor | None = None,
    pad_slot_id: int | None = None,
    null_block_id: torch.Tensor | None = None,
    initial_state_mode: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    conv_prefix_hidden: torch.Tensor | None = None,
    qkv_projection_weight_mxscale: torch.Tensor | None = None,
    lower_bound: float = -5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the TND Prefill Prolog using the documented prepared-input contract.

    Required inputs follow the interface table order: the positional
    ``hidden_states``/``qkv_projection_weight``/``decay_projection_a_weight``/
    ``decay_projection_b_weight``/``beta_projection_weight``/``conv1d_weight``/
    ``conv_state``/``A_log``/``dt_bias``/``metadata``, then the optional
    keyword-only ``cache_indices``/``pad_slot_id``/``null_block_id``/
    ``initial_state_mode``/``cu_seqlens``/``conv_prefix_hidden``/
    ``qkv_projection_weight_mxscale``/``lower_bound``.

    H=7168, D=128. The four projection weights are complete BF16 NZ allocations
    with logical [out,in] shapes [3*N*D,H], [D,H], [N*D,D] and [N,H].
    ``conv1d_weight`` is Recipe-prepared BF16 [4,3*P].  ``conv_state`` is the
    [pool,L,3*P] cache; ``cache_indices`` selects its slots (slot zero is null).
    ``cu_seqlens`` marks TND packing.  ``initial_state_mode`` controls Conv
    history (0 fresh / 1 continuation), independent of the FP32 KDA recurrence.
    The gate prefix sum uses a fixed ``chunk_size=64`` per sequence.
    Return Q/K/V BF16, gate prefixes and beta FP32, plus the Conv cache.

    Passing ``qkv_projection_weight_mxscale`` switches QKV to the A8W8 MXFP8
    path: ``qkv_projection_weight`` is contiguous E4M3 [3*N*D, H] (out-major,
    transposed relative to the BF16 path) and the scale is contiguous
    uint8/E8M0 [3*N*D, H/64, 2]. The activation X is dynamically quantized
    in-kernel, then QKV runs as an MX matmul.

    Reserved ports (``conv_prefix_hidden``, ``pad_slot_id``, ``null_block_id``)
    and raw [3*P,1,4] Conv weights raise NotImplementedError.
    """
    if hidden_states.dim() not in (2, 3) or hidden_states.shape[-1] != HIDDEN_SIZE:
        raise ValueError("hidden_states must be BSH [B,S,H] or TH [T,H] with H=7168")
    if conv_prefix_hidden is not None:
        raise NotImplementedError("conv_prefix_hidden is reserved; prefix QKV projection is not implemented")
    if pad_slot_id is not None:
        raise NotImplementedError("pad_slot_id is reserved; padded request slots are not implemented")
    if null_block_id is not None:
        raise NotImplementedError("null_block_id is reserved; null-block skipping is not implemented")
    if conv1d_weight.dim() == 3:
        raise NotImplementedError("raw Conv weights [3*P,1,4] are reserved; use Recipe-prepared [4,3*P]")
    _validate_request_tensors(hidden_states, cache_indices, cu_seqlens, initial_state_mode)
    return _run_kda_prolog(hidden_states, qkv_projection_weight, decay_projection_a_weight,
        decay_projection_b_weight, beta_projection_weight, conv1d_weight, conv_state, A_log, dt_bias,
        lower_bound, metadata, cu_seqlens, chunk_size=PREFILL_CHUNK_SIZE,
        qkv_projection_weight_mxscale=qkv_projection_weight_mxscale)


def _validate_request_tensors(hidden_states, cache_indices, cu_seqlens, initial_state_mode):
    packed = hidden_states.dim() == 2
    if packed and (cu_seqlens is None or cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2):
        raise ValueError("packed TH [T,H] requires cu_seqlens [B+1]")
    batch = cu_seqlens.numel() - 1 if packed else hidden_states.shape[0]
    checks = [("cache_indices", cache_indices, (batch,)),
              ("initial_state_mode", initial_state_mode, (batch,))]
    if packed:
        checks.insert(0, ("cu_seqlens", cu_seqlens, (batch + 1,)))
    for name, tensor, shape in checks:
        if name == "initial_state_mode" and tensor is None:
            continue
        if (tensor is None or tensor.dtype != torch.int32 or tuple(tensor.shape) != shape
            or tensor.device != hidden_states.device or not tensor.is_contiguous()):
            raise ValueError(f"{name} must be contiguous int32 {shape} on the input device")


@aot.export("kda_prolog")
def export_kda_prolog():
    for heads in (6, 12, 24, 96):
        _compile_kda_prolog(heads)


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_kda_prolog", "DEF")
_GRAPH_LIBRARY.define(
    "kda_prolog(Tensor hidden_states, Tensor qkv_projection_weight, "
    "Tensor decay_projection_a_weight, Tensor decay_projection_b_weight, "
    "Tensor beta_projection_weight, Tensor conv1d_weight, Tensor(a!) conv_state, "
    "Tensor A_log, Tensor dt_bias, Tensor metadata, "
    "*, Tensor? cache_indices=None, int? pad_slot_id=None, Tensor? null_block_id=None, "
    "Tensor? initial_state_mode=None, Tensor? cu_seqlens=None, "
    "Tensor? conv_prefix_hidden=None, Tensor? qkv_projection_weight_mxscale=None, "
    "float lower_bound=-5.0) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor(a!))")


@torch.library.impl(_GRAPH_LIBRARY, "kda_prolog", "Meta")
def _prolog_meta(hidden_states, qkv_projection_weight, decay_projection_a_weight,
                 decay_projection_b_weight, beta_projection_weight, conv1d_weight, conv_state,
                 A_log, dt_bias, metadata, *,
                 cache_indices=None, pad_slot_id=None, null_block_id=None,
                 initial_state_mode=None, cu_seqlens=None, conv_prefix_hidden=None,
                 qkv_projection_weight_mxscale=None, lower_bound=-5.0):
    shape = (hidden_states.shape[0], A_log.numel(), HEAD_DIM)
    q, k, v = (torch.empty(shape, dtype=torch.bfloat16, device="meta") for _ in range(3))
    return q, k, v, torch.empty(shape, dtype=torch.float32, device="meta"), \
        torch.empty(shape[:-1], dtype=torch.float32, device="meta"), conv_state


@torch.library.impl(_GRAPH_LIBRARY, "kda_prolog", "PrivateUse1")
def _prolog_npu(*args, **kwargs):
    return kda_prolog(*args, **kwargs)
