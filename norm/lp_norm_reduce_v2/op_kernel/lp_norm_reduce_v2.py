# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: F821
# PyPTO DSL: `data_dtype` is injected by @pl.jit(datatype=...) and `Mode`/`Inner`
# are injected by the tiling_key schema; they are kernel-scope constants at
# compile time (same mechanism as add_example_pypto's inline `# noqa: F821`).

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField


# ================================================================
# Tiling data -- filled by op_host/lp_norm_reduce_v2_tiling.cpp.
# Field names/types/order are shared with the generated host header
# (LpNormReduceV2Tiling_tiling.h); do not reorder.
# ================================================================
@dataclass
class LpNormReduceV2Tiling:
    outer: int  # rows: product of axes before the contiguous reduce segment
    inner: int  # product of axes after the segment (t-loop length)
    r_total: int  # reduce-segment product (elements reduced per row)
    p_val: float  # runtime p for the PGen branch (others fold it at compile time)
    # ---- multi-segment extension (non-contiguous axes; MultiSeg key only) ----
    # Reduce axes are split into SINGLE-AXIS segments; the innermost one keeps
    # the column batch (r_total * inner contiguous), the others are r-loop
    # layers whose offsets are byte offsets folded into the addptr base
    # (shallow template: <=3; deep template: <=6, exhaustive for rank<=8).
    mid_total: int  # product of interleaved non-reduce axes (outer row loop)
    mid_d0: int  # mixed-radix sizes, least-significant digit FIRST (1 = absent)
    mid_d1: int
    mid_d2: int
    mid_d3: int
    mid_d4: int
    mid_d5: int
    mid_s0: int  # mid axis address strides, BYTES (addptr unit)
    mid_s1: int
    mid_s2: int
    mid_s3: int
    mid_s4: int
    mid_s5: int
    o_stride_b: int  # row stride for outer rows, BYTES (addptr base offset)
    o_stride_e: int  # row stride for outer rows, ELEMENTS (make_tensor stride)
    seg0_len: int  # outer single-axis segment lengths (0 = absent -> the layer
    seg0_stride: int  #   runs once with a zero offset; the stride is 0 as well)
    seg1_len: int
    seg1_stride: int
    seg2_len: int
    seg2_stride: int  # strides in BYTES
    seg3_len: int  # deep-template slots (shallow template ignores 3..5)
    seg3_stride: int
    seg4_len: int
    seg4_stride: int
    seg5_len: int
    seg5_stride: int


# ================================================================
# Tiling key
#   Mode: p-branch (P0/P1/P2/PInf/PNegInf/PGen, values 0..5)
#   Inner: 0 -> inner == 1 row-reduction path, 1 -> inner > 1 elementwise path
# Combined with the datatype specialisation (fp16/fp32/bf16) the build emits
# one kernel instance per (Mode, Inner, dtype).
# ================================================================
class LpNormReduceV2TilingKey:
    Mode = TilingKeyField(bits=3, values=[0, 1, 2, 3, 4, 5])
    Inner = TilingKeyField(bits=1, values=[0, 1])  # 0: inner==1 path1, 1: path2
    MultiSeg = TilingKeyField(bits=2, values=[0, 1, 2])  # 1: shallow, 2: deep


MODE_P0 = 0
MODE_P1 = 1
MODE_P2 = 2
MODE_PINF = 3
MODE_PNEGINF = 4
MODE_PGEN = 5

INNER_PATH1 = 0  # inner == 1
INNER_PATH2 = 1  # inner > 1
MULTISEG_OFF = 0  # single contiguous segment
MULTISEG_SHALLOW = (
    1  # <=3 outer segments / <=3 mid axes (legacy template, byte-identical)
)
MULTISEG_DEEP = 2  # up to 6 segments / 6 mid axes (exhaustive for rank<=8)

# Tile geometry. TR*4 (DN reduction tile) and fp16 [1,TR] row-major alias are
# both 32B-aligned at TR=16; W=128 keeps every fp32 slot at 8KB.
TILE_ROWS = 16
TILE_W = 128

# UB byte layout (worst case fp32: 16*128*4 = 8192 per data slot).
IN_BYTES = TILE_ROWS * TILE_W * 4
RED_BYTES = TILE_ROWS * 4
VA_IN0 = 0x0000
VA_IN1 = VA_IN0 + IN_BYTES
VA_F32_0 = VA_IN1 + IN_BYTES
VA_F32_1 = VA_F32_0 + IN_BYTES
VA_TERM_0 = VA_F32_1 + IN_BYTES
VA_TERM_1 = VA_TERM_0 + IN_BYTES
VA_TMP_0 = VA_TERM_1 + IN_BYTES
VA_TMP_1 = VA_TMP_0 + IN_BYTES
VA_RED_0 = VA_TMP_1 + IN_BYTES
VA_RED_1 = VA_RED_0 + RED_BYTES
VA_ACC = VA_RED_1 + RED_BYTES  # path1: [1,TR] RM fp32; path2: [TR,W] fp32
VA_ACC2 = VA_ACC + IN_BYTES  # path2 accumulator
VA_OUT = VA_ACC2 + IN_BYTES  # path1: [1,TR] out; path2: [TR,W] out
VA_MASK_0 = VA_OUT + RED_BYTES
VA_MASK_1 = VA_MASK_0 + IN_BYTES
VA_ONE = VA_MASK_1 + IN_BYTES  # all-ones fp32 [TR,W] (P0)
VA_ONE_I32 = VA_ONE + IN_BYTES  # int32 scratch for the deterministic ones
VA_BLK_ACC = VA_ONE_I32 + IN_BYTES  # path1 block accumulator ([1,TR] RM fp32)
VA_GRP_ACC = VA_BLK_ACC + RED_BYTES  # path1 group accumulator ([1,TR] RM fp32)
VA_SUP_ACC = VA_GRP_ACC + RED_BYTES  # path1 super accumulator ([1,TR] RM fp32)
# MultiSeg/path2 层级累加 tile（[TR,W] fp32；三分支互斥，地址共享）
VA_MS_BLK = VA_SUP_ACC + RED_BYTES
VA_MS_GRP = VA_MS_BLK + IN_BYTES
VA_MS_SUP = VA_MS_GRP + IN_BYTES


# path1 三级归约的块长参数（见 path 1 注释）：
#   L2 块内 ACC_BLOCK 线性 —— r_blocks<=8 时与纯线性版逐位一致；
#   L3 块间层级（组内线性 -> 组间 ACC_GRP -> 超块间 ACC_SUP）—— 长链从
#   S 量级挪到 S/64 量级，误差 sqrt(n_t)*u -> ~sqrt(3)*u（R=5e7 时
#   104u -> 1u）。n_t<=64（bpg=1）时层级退化为与扁平单链逐位一致。
ACC_BLOCK = 8
ACC_GRP = 8
ACC_SUP = 8


@pl.jit(
    auto_mutex=True,
    tiling_key=LpNormReduceV2TilingKey,
    datatype={"x": "data_dtype", "y": "data_dtype"},
)
def lp_norm_reduce_v2(
    x: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: LpNormReduceV2Tiling,
):
    outer = tiling.outer
    inner = tiling.inner
    r_total = tiling.r_total

    in_type = pl.TileType(
        shape=[TILE_ROWS, TILE_W],
        dtype=data_dtype,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    f32_type = pl.TileType(
        shape=[TILE_ROWS, TILE_W],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    red_type = pl.TileType(
        shape=[TILE_ROWS, 1],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        layout=pl.DN,
        valid_shape=[-1, -1],
    )
    rm_type = pl.TileType(
        shape=[1, TILE_ROWS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    out_type = pl.TileType(
        shape=[1, TILE_ROWS],
        dtype=data_dtype,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    mask_type = pl.TileType(
        shape=[TILE_ROWS, TILE_W],
        dtype=pl.DT_BOOL,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    i32_type = pl.TileType(
        shape=[TILE_ROWS, TILE_W],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )

    in_group = pl.make_tile_group(
        type=in_type, addrs=[VA_IN0, VA_IN1], mutex_ids=[0, 1]
    )
    f32_group = pl.make_tile_group(
        type=f32_type, addrs=[VA_F32_0, VA_F32_1], mutex_ids=[2, 3]
    )
    term_group = pl.make_tile_group(
        type=f32_type, addrs=[VA_TERM_0, VA_TERM_1], mutex_ids=[4, 5]
    )
    tmp_group = pl.make_tile_group(
        type=f32_type, addrs=[VA_TMP_0, VA_TMP_1], mutex_ids=[6, 7]
    )
    # DN slot written by the row reduction + its row-major alias at the same
    # addresses. The two groups rotate in lock-step (one next() per r-block
    # each), so slot i of both always names the same physical buffer.
    red_group = pl.make_tile_group(
        type=red_type, addrs=[VA_RED_0, VA_RED_1], mutex_ids=[8, 9]
    )
    redrm_group = pl.make_tile_group(
        type=rm_type, addrs=[VA_RED_0, VA_RED_1], mutex_ids=[8, 9]
    )
    mask_group = pl.make_tile_group(
        type=mask_type, addrs=[VA_MASK_0, VA_MASK_1], mutex_ids=[10, 11]
    )

    with pl.section_vector():
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        row_tiles = (outer + TILE_ROWS - 1) // TILE_ROWS
        r_blocks = (r_total + TILE_W - 1) // TILE_W
        t_blocks = (inner + TILE_W - 1) // TILE_W

        if MultiSeg == MULTISEG_SHALLOW:
            # ---------- multi-segment SHALLOW: <=3 segments / <=3 mid axes ----------
            # Legacy template: byte-identical to the 3-slot layout, so every
            # previously supported shape keeps its exact prior performance.
            # Fiber loops: reduce axes are split into single-axis segments. The
            # innermost segment keeps the [r_total, inner] column batch; every
            # other segment (<=3) is one r-loop layer whose byte offset folds
            # into the addptr base together with the outer-row and mixed-radix
            # mid offsets. Single pass over x, no workspace, no cross-core sync.
            acc_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ACC2], mutex_ids=[12]
            )
            blk_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_BLK], mutex_ids=[19]
            )
            grp_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_GRP], mutex_ids=[20]
            )
            sup_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_SUP], mutex_ids=[21]
            )
            out_ms_group = pl.make_tile_group(
                type=in_type, addrs=[VA_OUT], mutex_ids=[13]
            )
            y_ms = pl.make_tensor(
                y,
                [outer, tiling.mid_total, inner],
                [tiling.mid_total * inner, inner, 1],
                dtype=data_dtype,
            )
            one_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ONE], mutex_ids=[14]
            )
            one_i32_ms_group = pl.make_tile_group(
                type=i32_type, addrs=[VA_ONE_I32], mutex_ids=[15]
            )
            one_i32 = one_i32_ms_group.next()
            pl.set_validshape(one_i32, [TILE_ROWS, TILE_W])
            pl.mul(one_i32, one_i32, 0)
            pl.add(one_i32, one_i32, 1)
            one_slot = one_ms_group.next()
            pl.set_validshape(one_slot, [TILE_ROWS, TILE_W])
            pl.cast(one_slot, one_i32, mode=pl.RoundMode.CAST_NONE)

            ms_total = tiling.mid_total * row_tiles * t_blocks
            # 层级累加（与 path1 同构）：步骤(<=8)->blk ->(bpg)->grp ->(8)->sup
            # ->(8)->acc。外段组合 + r 内联 run 展平为 (u_seg, rc) 混合基索引
            # （除法/取模与 mid 维 m0..m4 同型）。长链从 S 量级挪到 S/64 量级，
            # 误差 sqrt(R)*u -> ~1u。
            seg0_n = pl.max(tiling.seg0_len, 1)
            seg1_n = pl.max(tiling.seg1_len, 1)
            seg2_n = pl.max(tiling.seg2_len, 1)
            seg_prod = seg0_n * seg1_n * seg2_n
            r_cb = (r_total + ACC_BLOCK - 1) // ACC_BLOCK
            # blk 总数：每 blk = 一个 (段组合, r 块) 单元（<=8 步），即 units
            n_t = seg_prod * r_cb
            bpg = (n_t + ACC_GRP * ACC_SUP - 1) // (ACC_GRP * ACC_SUP)
            total_groups = (n_t + bpg - 1) // bpg
            supers = (total_groups + ACC_GRP - 1) // ACC_GRP
            for task in pl.range(core_id, ms_total, num_cores):
                rem = task % (row_tiles * t_blocks)
                m = task // (row_tiles * t_blocks)
                row_tile = rem // t_blocks
                tb = rem % t_blocks
                row_off = row_tile * TILE_ROWS
                t_off = tb * TILE_W
                valid_rows = pl.min(TILE_ROWS, outer - row_off)
                valid_t = pl.min(TILE_W, inner - t_off)

                # mixed-radix m -> byte offset (least-significant digit first)
                m0 = m // tiling.mid_d0
                m1 = m0 // tiling.mid_d1
                m_off = (
                    (m % tiling.mid_d0) * tiling.mid_s0
                    + (m0 % tiling.mid_d1) * tiling.mid_s1
                    + (m1 % tiling.mid_d2) * tiling.mid_s2
                )

                acc = acc_ms_group.next()
                pl.set_validshape(acc, [valid_rows, valid_t])
                for j in pl.range(0, supers, 1):
                    groups_this_super = pl.min(ACC_GRP, total_groups - j * ACC_GRP)
                    for k in pl.range(0, groups_this_super, 1):
                        gid = j * ACC_GRP + k
                        blocks_this_group = pl.min(bpg, n_t - gid * bpg)
                        for lb in pl.range(0, blocks_this_group, 1):
                            ob = gid * bpg + lb
                            # 单元 = (u_seg 段组合, rc r 块)；unit 覆盖 <=8 步
                            u_seg = ob // r_cb
                            rc = ob % r_cb
                            d0 = u_seg % seg0_n
                            q1 = u_seg // seg0_n
                            d1 = q1 % seg1_n
                            d2 = q1 // seg1_n
                            base = (
                                m_off
                                + row_off * tiling.o_stride_b
                                + d0 * tiling.seg0_stride
                                + d1 * tiling.seg1_stride
                                + d2 * tiling.seg2_stride
                            )
                            x_ms = pl.make_tensor(
                                pl.addptr(x, base),
                                [outer - row_off, r_total * inner],
                                [tiling.o_stride_e, 1],
                                dtype=data_dtype,
                            )
                            steps_this_unit = pl.min(
                                ACC_BLOCK, r_total - rc * ACC_BLOCK
                            )
                            for rr in pl.range(0, steps_this_unit, 1):
                                r = rc * ACC_BLOCK + rr
                                in_slot = in_group.next()
                                f32_slot = f32_group.next()
                                term_slot = term_group.next()
                                mask_slot = mask_group.next()

                                pl.set_validshape(in_slot, [valid_rows, valid_t])
                                pl.load(
                                    in_slot,
                                    x_ms,
                                    [0, r * inner + t_off],
                                    order=[0, 1],
                                )

                                pl.set_validshape(f32_slot, [valid_rows, valid_t])
                                if data_dtype == pl.DT_FP32:
                                    pl.move(f32_slot, in_slot)
                                else:
                                    pl.cast(
                                        f32_slot,
                                        in_slot,
                                        mode=pl.RoundMode.CAST_NONE,
                                    )

                                pl.set_validshape(term_slot, [valid_rows, valid_t])
                                pl.set_validshape(mask_slot, [valid_rows, valid_t])

                                if Mode == MODE_P0:
                                    pl.ne(mask_slot, f32_slot, 0.0)
                                    pl.select(
                                        term_slot,
                                        mask_slot,
                                        one_slot,
                                        0.0,
                                        f32_slot,
                                    )
                                elif Mode == MODE_P1:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_P2:
                                    pl.abs(term_slot, f32_slot)
                                    pl.mul(term_slot, term_slot, term_slot)
                                elif Mode == MODE_PINF:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_PNEGINF:
                                    pl.abs(term_slot, f32_slot)
                                else:
                                    pl.abs(term_slot, f32_slot)
                                    pl.log(term_slot, term_slot)
                                    pl.mul(term_slot, term_slot, tiling.p_val)
                                    pl.exp(term_slot, term_slot)

                                blk = blk_ms_group.next()
                                pl.set_validshape(blk, [valid_rows, valid_t])
                                if rr == 0:
                                    pl.move(blk, term_slot)
                                else:
                                    if Mode == MODE_PINF:
                                        pl.maximum(blk, blk, term_slot)
                                    elif Mode == MODE_PNEGINF:
                                        pl.minimum(blk, blk, term_slot)
                                    else:
                                        pl.add(blk, blk, term_slot)

                            grp = grp_ms_group.next()
                            pl.set_validshape(grp, [valid_rows, valid_t])
                            if lb == 0:
                                pl.move(grp, blk_ms_group.current())
                            else:
                                if Mode == MODE_PINF:
                                    pl.maximum(grp, grp, blk_ms_group.current())
                                elif Mode == MODE_PNEGINF:
                                    pl.minimum(grp, grp, blk_ms_group.current())
                                else:
                                    pl.add(grp, grp, blk_ms_group.current())

                        sup = sup_ms_group.next()
                        pl.set_validshape(sup, [valid_rows, valid_t])
                        if k == 0:
                            pl.move(sup, grp_ms_group.current())
                        else:
                            if Mode == MODE_PINF:
                                pl.maximum(sup, sup, grp_ms_group.current())
                            elif Mode == MODE_PNEGINF:
                                pl.minimum(sup, sup, grp_ms_group.current())
                            else:
                                pl.add(sup, sup, grp_ms_group.current())

                    if j == 0:
                        pl.move(acc, sup_ms_group.current())
                    else:
                        if Mode == MODE_PINF:
                            pl.maximum(acc, acc, sup_ms_group.current())
                        elif Mode == MODE_PNEGINF:
                            pl.minimum(acc, acc, sup_ms_group.current())
                        else:
                            pl.add(acc, acc, sup_ms_group.current())

                if data_dtype == pl.DT_FP32:
                    pl.store(
                        y_ms, acc_ms_group.current(), [row_off, m, t_off], order=[0, 2]
                    )
                else:
                    out_slot = out_ms_group.next()
                    pl.set_validshape(out_slot, [valid_rows, valid_t])
                    pl.cast(
                        out_slot, acc_ms_group.current(), mode=pl.RoundMode.CAST_RINT
                    )
                    pl.store(y_ms, out_slot, [row_off, m, t_off], order=[0, 2])
        elif MultiSeg == MULTISEG_DEEP:
            # ---------- multi-segment DEEP: up to 6 segments / 6 mid axes ----------
            # 6 slots cover rank<=8 exhaustively (segs = #reduce-1 <= 6,
            # mid <= #non-reduce <= 6). Extra slots zero-trip in one iteration
            # each; only >3-slot shapes select this template.
            # Fiber loops: reduce axes are split into single-axis segments. The
            # innermost segment keeps the [r_total, inner] column batch; every
            # other segment (<=3) is one r-loop layer whose byte offset folds
            # into the addptr base together with the outer-row and mixed-radix
            # mid offsets. Single pass over x, no workspace, no cross-core sync.
            acc_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ACC2], mutex_ids=[12]
            )
            blk_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_BLK], mutex_ids=[19]
            )
            grp_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_GRP], mutex_ids=[20]
            )
            sup_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_SUP], mutex_ids=[21]
            )
            out_ms_group = pl.make_tile_group(
                type=in_type, addrs=[VA_OUT], mutex_ids=[13]
            )
            y_ms = pl.make_tensor(
                y,
                [outer, tiling.mid_total, inner],
                [tiling.mid_total * inner, inner, 1],
                dtype=data_dtype,
            )
            one_ms_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ONE], mutex_ids=[14]
            )
            one_i32_ms_group = pl.make_tile_group(
                type=i32_type, addrs=[VA_ONE_I32], mutex_ids=[15]
            )
            one_i32 = one_i32_ms_group.next()
            pl.set_validshape(one_i32, [TILE_ROWS, TILE_W])
            pl.mul(one_i32, one_i32, 0)
            pl.add(one_i32, one_i32, 1)
            one_slot = one_ms_group.next()
            pl.set_validshape(one_slot, [TILE_ROWS, TILE_W])
            pl.cast(one_slot, one_i32, mode=pl.RoundMode.CAST_NONE)

            ms_total = tiling.mid_total * row_tiles * t_blocks
            # 层级累加（与 path1/浅模板同构）：步骤(<=8)->blk ->(bpg)->grp
            # ->(8)->sup ->(8)->acc。外段组合 + r 内联 run 展平为 (u_seg, rc)
            # 混合基索引；6 槽位除法/取模与 mid 维 m0..m4 同型。
            seg0_n = pl.max(tiling.seg0_len, 1)
            seg1_n = pl.max(tiling.seg1_len, 1)
            seg2_n = pl.max(tiling.seg2_len, 1)
            seg3_n = pl.max(tiling.seg3_len, 1)
            seg4_n = pl.max(tiling.seg4_len, 1)
            seg5_n = pl.max(tiling.seg5_len, 1)
            seg_prod = seg0_n * seg1_n * seg2_n * seg3_n * seg4_n * seg5_n
            r_cb = (r_total + ACC_BLOCK - 1) // ACC_BLOCK
            # blk 总数：每 blk = 一个 (段组合, r 块) 单元（<=8 步），即 units
            n_t = seg_prod * r_cb
            bpg = (n_t + ACC_GRP * ACC_SUP - 1) // (ACC_GRP * ACC_SUP)
            total_groups = (n_t + bpg - 1) // bpg
            supers = (total_groups + ACC_GRP - 1) // ACC_GRP
            for task in pl.range(core_id, ms_total, num_cores):
                rem = task % (row_tiles * t_blocks)
                m = task // (row_tiles * t_blocks)
                row_tile = rem // t_blocks
                tb = rem % t_blocks
                row_off = row_tile * TILE_ROWS
                t_off = tb * TILE_W
                valid_rows = pl.min(TILE_ROWS, outer - row_off)
                valid_t = pl.min(TILE_W, inner - t_off)

                # mixed-radix m -> byte offset (least-significant digit first;
                # absent slots are dim=1/stride=0 and contribute nothing)
                m0 = m // tiling.mid_d0
                m1 = m0 // tiling.mid_d1
                m2 = m1 // tiling.mid_d2
                m3 = m2 // tiling.mid_d3
                m4 = m3 // tiling.mid_d4
                m_off = (
                    (m % tiling.mid_d0) * tiling.mid_s0
                    + (m0 % tiling.mid_d1) * tiling.mid_s1
                    + (m1 % tiling.mid_d2) * tiling.mid_s2
                    + (m2 % tiling.mid_d3) * tiling.mid_s3
                    + (m3 % tiling.mid_d4) * tiling.mid_s4
                    + (m4 % tiling.mid_d5) * tiling.mid_s5
                )

                acc = acc_ms_group.next()
                pl.set_validshape(acc, [valid_rows, valid_t])
                # absent outer segments run once with a zero offset (len=0 -> 1
                # iteration, stride 0), so the inner loops always execute
                for j in pl.range(0, supers, 1):
                    groups_this_super = pl.min(ACC_GRP, total_groups - j * ACC_GRP)
                    for k in pl.range(0, groups_this_super, 1):
                        gid = j * ACC_GRP + k
                        blocks_this_group = pl.min(bpg, n_t - gid * bpg)
                        for lb in pl.range(0, blocks_this_group, 1):
                            ob = gid * bpg + lb
                            # 单元 = (u_seg 段组合, rc r 块)；unit 覆盖 <=8 步
                            u_seg = ob // r_cb
                            rc = ob % r_cb
                            d0 = u_seg % seg0_n
                            q1 = u_seg // seg0_n
                            d1 = q1 % seg1_n
                            q2 = q1 // seg1_n
                            d2 = q2 % seg2_n
                            q3 = q2 // seg2_n
                            d3 = q3 % seg3_n
                            q4 = q3 // seg3_n
                            d4 = q4 % seg4_n
                            q5 = q4 // seg4_n
                            d5 = q5 % seg5_n
                            base = (
                                m_off
                                + row_off * tiling.o_stride_b
                                + d0 * tiling.seg0_stride
                                + d1 * tiling.seg1_stride
                                + d2 * tiling.seg2_stride
                                + d3 * tiling.seg3_stride
                                + d4 * tiling.seg4_stride
                                + d5 * tiling.seg5_stride
                            )
                            x_ms = pl.make_tensor(
                                pl.addptr(x, base),
                                [outer - row_off, r_total * inner],
                                [tiling.o_stride_e, 1],
                                dtype=data_dtype,
                            )
                            steps_this_unit = pl.min(
                                ACC_BLOCK, r_total - rc * ACC_BLOCK
                            )
                            for rr in pl.range(0, steps_this_unit, 1):
                                r = rc * ACC_BLOCK + rr
                                in_slot = in_group.next()
                                f32_slot = f32_group.next()
                                term_slot = term_group.next()
                                mask_slot = mask_group.next()

                                pl.set_validshape(in_slot, [valid_rows, valid_t])
                                pl.load(
                                    in_slot,
                                    x_ms,
                                    [0, r * inner + t_off],
                                    order=[0, 1],
                                )

                                pl.set_validshape(f32_slot, [valid_rows, valid_t])
                                if data_dtype == pl.DT_FP32:
                                    pl.move(f32_slot, in_slot)
                                else:
                                    pl.cast(
                                        f32_slot,
                                        in_slot,
                                        mode=pl.RoundMode.CAST_NONE,
                                    )

                                pl.set_validshape(term_slot, [valid_rows, valid_t])
                                pl.set_validshape(mask_slot, [valid_rows, valid_t])

                                if Mode == MODE_P0:
                                    pl.ne(mask_slot, f32_slot, 0.0)
                                    pl.select(
                                        term_slot,
                                        mask_slot,
                                        one_slot,
                                        0.0,
                                        f32_slot,
                                    )
                                elif Mode == MODE_P1:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_P2:
                                    pl.abs(term_slot, f32_slot)
                                    pl.mul(term_slot, term_slot, term_slot)
                                elif Mode == MODE_PINF:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_PNEGINF:
                                    pl.abs(term_slot, f32_slot)
                                else:
                                    pl.abs(term_slot, f32_slot)
                                    pl.log(term_slot, term_slot)
                                    pl.mul(term_slot, term_slot, tiling.p_val)
                                    pl.exp(term_slot, term_slot)

                                blk = blk_ms_group.next()
                                pl.set_validshape(blk, [valid_rows, valid_t])
                                if rr == 0:
                                    pl.move(blk, term_slot)
                                else:
                                    if Mode == MODE_PINF:
                                        pl.maximum(blk, blk, term_slot)
                                    elif Mode == MODE_PNEGINF:
                                        pl.minimum(blk, blk, term_slot)
                                    else:
                                        pl.add(blk, blk, term_slot)

                            grp = grp_ms_group.next()
                            pl.set_validshape(grp, [valid_rows, valid_t])
                            if lb == 0:
                                pl.move(grp, blk_ms_group.current())
                            else:
                                if Mode == MODE_PINF:
                                    pl.maximum(grp, grp, blk_ms_group.current())
                                elif Mode == MODE_PNEGINF:
                                    pl.minimum(grp, grp, blk_ms_group.current())
                                else:
                                    pl.add(grp, grp, blk_ms_group.current())

                        sup = sup_ms_group.next()
                        pl.set_validshape(sup, [valid_rows, valid_t])
                        if k == 0:
                            pl.move(sup, grp_ms_group.current())
                        else:
                            if Mode == MODE_PINF:
                                pl.maximum(sup, sup, grp_ms_group.current())
                            elif Mode == MODE_PNEGINF:
                                pl.minimum(sup, sup, grp_ms_group.current())
                            else:
                                pl.add(sup, sup, grp_ms_group.current())

                    if j == 0:
                        pl.move(acc, sup_ms_group.current())
                    else:
                        if Mode == MODE_PINF:
                            pl.maximum(acc, acc, sup_ms_group.current())
                        elif Mode == MODE_PNEGINF:
                            pl.minimum(acc, acc, sup_ms_group.current())
                        else:
                            pl.add(acc, acc, sup_ms_group.current())

                if data_dtype == pl.DT_FP32:
                    pl.store(
                        y_ms, acc_ms_group.current(), [row_off, m, t_off], order=[0, 2]
                    )
                else:
                    out_slot = out_ms_group.next()
                    pl.set_validshape(out_slot, [valid_rows, valid_t])
                    pl.cast(
                        out_slot, acc_ms_group.current(), mode=pl.RoundMode.CAST_RINT
                    )
                    pl.store(y_ms, out_slot, [row_off, m, t_off], order=[0, 2])
        elif Inner == INNER_PATH1:
            # ---------------- path 1: inner == 1 ----------------
            x_tensor = pl.make_tensor(
                x, [outer, r_total], [r_total, 1], dtype=data_dtype
            )
            y_tensor = pl.make_tensor(y, [1, outer], [outer, 1], dtype=data_dtype)
            acc_group = pl.make_tile_group(type=rm_type, addrs=[VA_ACC], mutex_ids=[12])
            blk_group = pl.make_tile_group(
                type=rm_type, addrs=[VA_BLK_ACC], mutex_ids=[16]
            )
            grp_group = pl.make_tile_group(
                type=rm_type, addrs=[VA_GRP_ACC], mutex_ids=[17]
            )
            sup_group = pl.make_tile_group(
                type=rm_type, addrs=[VA_SUP_ACC], mutex_ids=[18]
            )
            out_group = pl.make_tile_group(
                type=out_type, addrs=[VA_OUT], mutex_ids=[13]
            )

            # 四级归约的块数：n_t = ceil(r_blocks / ACC_BLOCK)
            n_t = (r_blocks + ACC_BLOCK - 1) // ACC_BLOCK
            # L3 层级划分：64 组（8 超块 × 8 组/超块），每组 bpg 块。
            # bounds 全部 ceil 推导，无零长循环；bpg=1（n_t<=64）时层级
            # 退化为扁平单链，与旧版逐位一致（存量用例 R<=65536 零行为变化）。
            bpg = (n_t + ACC_GRP * ACC_SUP - 1) // (ACC_GRP * ACC_SUP)
            total_groups = (n_t + bpg - 1) // bpg
            supers = (total_groups + ACC_GRP - 1) // ACC_GRP

            # All-ones tile for the P0 indicator, built once per launch. The
            # int32 intermediate is mandatory: int arithmetic has no NaN, so
            # stale UB content is annihilated by *0 deterministically; a fp32
            # self-*0 construction would propagate a NaN left over from an
            # earlier launch on the same core.
            one_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ONE], mutex_ids=[14]
            )
            one_i32_group = pl.make_tile_group(
                type=i32_type, addrs=[VA_ONE_I32], mutex_ids=[15]
            )
            one_i32 = one_i32_group.next()
            pl.set_validshape(one_i32, [TILE_ROWS, TILE_W])
            pl.mul(one_i32, one_i32, 0)
            pl.add(one_i32, one_i32, 1)
            one_slot = one_group.next()
            pl.set_validshape(one_slot, [TILE_ROWS, TILE_W])
            pl.cast(one_slot, one_i32, mode=pl.RoundMode.CAST_NONE)

            for row_tile in pl.range(core_id, row_tiles, num_cores):
                row_off = row_tile * TILE_ROWS
                valid_rows = pl.min(TILE_ROWS, outer - row_off)
                # 四级归约（精度设计）：
                #   L1 tile 内：[TR,128] 128 列 pl.sum 硬件树（不动）
                #   L2 块内：<=ACC_BLOCK 个 tile 部分和线性累加进 blk_acc
                #   L3a 组内：bpg 个块部分和线性累加进 grp_acc（长链，S/64 量级）
                #   L3b/L3c：组->超块(8) ->acc(8)，链长固定 8
                # 层级化把唯一随 R 增长的链从 S 量级挪到 S/64 量级：
                # 误差 sqrt(n_t)*u -> sqrt(8/3 + 8/24 + n_t/12288)*u，
                # R=5e7 时 104u -> 0.8u（pairwise 级）。确定性保持：固定
                # 层级序；PInf/PNegInf 经各层 max/min 合并语义不变。
                for j in pl.range(0, supers, 1):
                    groups_this_super = pl.min(ACC_GRP, total_groups - j * ACC_GRP)
                    for k in pl.range(0, groups_this_super, 1):
                        gid = j * ACC_GRP + k
                        blocks_this_group = pl.min(bpg, n_t - gid * bpg)
                        for lb in pl.range(0, blocks_this_group, 1):
                            ob = gid * bpg + lb
                            # 尾块自动截短（运行时 bound，避免块内条件跳过——
                            # tile 组 next() 必须无条件调用）
                            tiles_this_block = pl.min(
                                ACC_BLOCK, r_blocks - ob * ACC_BLOCK
                            )
                            for s in pl.range(0, tiles_this_block, 1):
                                rb = ob * ACC_BLOCK + s
                                col_off = rb * TILE_W
                                valid_cols = pl.min(TILE_W, r_total - col_off)

                                in_slot = in_group.next()
                                f32_slot = f32_group.next()
                                term_slot = term_group.next()
                                tmp_slot = tmp_group.next()
                                red_slot = red_group.next()
                                mask_slot = mask_group.next()

                                pl.set_validshape(in_slot, [valid_rows, valid_cols])
                                pl.load(
                                    in_slot, x_tensor, [row_off, col_off], order=[0, 1]
                                )

                                pl.set_validshape(f32_slot, [valid_rows, valid_cols])
                                if data_dtype == pl.DT_FP32:
                                    pl.move(f32_slot, in_slot)
                                else:
                                    pl.cast(
                                        f32_slot,
                                        in_slot,
                                        mode=pl.RoundMode.CAST_NONE,
                                    )

                                pl.set_validshape(term_slot, [valid_rows, valid_cols])
                                pl.set_validshape(tmp_slot, [valid_rows, valid_cols])
                                pl.set_validshape(mask_slot, [valid_rows, valid_cols])
                                pl.set_validshape(red_slot, [valid_rows, 1])

                                if Mode == MODE_P0:
                                    # count(x != 0): bool mask from ne, then select
                                    # the ones tile. ne into an fp32 tile writes
                                    # garbage (measured), and bool->fp32 cast has
                                    # no codegen path.
                                    pl.ne(mask_slot, f32_slot, 0.0)
                                    pl.select(
                                        term_slot,
                                        mask_slot,
                                        one_slot,
                                        0.0,
                                        tmp_slot,
                                    )
                                    pl.sum(red_slot, term_slot, tmp_slot, dim=0)
                                elif Mode == MODE_P1:
                                    pl.abs(term_slot, f32_slot)
                                    pl.sum(red_slot, term_slot, tmp_slot, dim=0)
                                elif Mode == MODE_P2:
                                    pl.abs(term_slot, f32_slot)
                                    pl.mul(term_slot, term_slot, term_slot)
                                    pl.sum(red_slot, term_slot, tmp_slot, dim=0)
                                elif Mode == MODE_PINF:
                                    pl.abs(term_slot, f32_slot)
                                    pl.maximum(red_slot, term_slot, tmp_slot, dim=0)
                                elif Mode == MODE_PNEGINF:
                                    pl.abs(term_slot, f32_slot)
                                    pl.minimum(red_slot, term_slot, tmp_slot, dim=0)
                                else:
                                    # PGen: |x|^p = exp(p * ln|x|), p from
                                    # TilingData.
                                    pl.abs(term_slot, f32_slot)
                                    pl.log(term_slot, term_slot)
                                    pl.mul(term_slot, term_slot, tiling.p_val)
                                    pl.exp(term_slot, term_slot)
                                    pl.sum(red_slot, term_slot, tmp_slot, dim=0)

                                red_rm = redrm_group.next()
                                pl.set_validshape(red_rm, [1, valid_rows])
                                blk_rm = blk_group.next()
                                pl.set_validshape(blk_rm, [1, valid_rows])
                                if s == 0:
                                    pl.move(blk_rm, red_rm)
                                else:
                                    if Mode == MODE_PINF:
                                        pl.maximum(blk_rm, blk_rm, red_rm)
                                    elif Mode == MODE_PNEGINF:
                                        pl.minimum(blk_rm, blk_rm, red_rm)
                                    else:
                                        pl.add(blk_rm, blk_rm, red_rm)

                            # L3a 组内累加（固定 lb 顺序，长链 @S/64 量级）
                            grp_rm = grp_group.next()
                            pl.set_validshape(grp_rm, [1, valid_rows])
                            if lb == 0:
                                pl.move(grp_rm, blk_group.current())
                            else:
                                if Mode == MODE_PINF:
                                    pl.maximum(grp_rm, grp_rm, blk_group.current())
                                elif Mode == MODE_PNEGINF:
                                    pl.minimum(grp_rm, grp_rm, blk_group.current())
                                else:
                                    pl.add(grp_rm, grp_rm, blk_group.current())

                        # L3b 超块内累加（固定 k 顺序，链长 8）
                        sup_rm = sup_group.next()
                        pl.set_validshape(sup_rm, [1, valid_rows])
                        if k == 0:
                            pl.move(sup_rm, grp_group.current())
                        else:
                            if Mode == MODE_PINF:
                                pl.maximum(sup_rm, sup_rm, grp_group.current())
                            elif Mode == MODE_PNEGINF:
                                pl.minimum(sup_rm, sup_rm, grp_group.current())
                            else:
                                pl.add(sup_rm, sup_rm, grp_group.current())

                    # L3c 超块间累加（固定 j 顺序，链长 8）
                    acc_rm = acc_group.next()
                    pl.set_validshape(acc_rm, [1, valid_rows])
                    if j == 0:
                        pl.move(acc_rm, sup_group.current())
                    else:
                        if Mode == MODE_PINF:
                            pl.maximum(acc_rm, acc_rm, sup_group.current())
                        elif Mode == MODE_PNEGINF:
                            pl.minimum(acc_rm, acc_rm, sup_group.current())
                        else:
                            pl.add(acc_rm, acc_rm, sup_group.current())

                if data_dtype == pl.DT_FP32:
                    pl.store(y_tensor, acc_group.current(), [0, row_off], order=[0, 1])
                else:
                    out_slot = out_group.next()
                    pl.set_validshape(out_slot, [1, valid_rows])
                    pl.cast(out_slot, acc_group.current(), mode=pl.RoundMode.CAST_RINT)
                    pl.store(y_tensor, out_slot, [0, row_off], order=[0, 1])
        else:
            # ---------------- path 2: inner > 1 ----------------
            x_tensor = pl.make_tensor(
                x, [outer, r_total * inner], [r_total * inner, 1], dtype=data_dtype
            )
            y_tensor = pl.make_tensor(y, [outer, inner], [inner, 1], dtype=data_dtype)
            acc2_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_ACC2], mutex_ids=[12]
            )
            blk2_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_BLK], mutex_ids=[19]
            )
            grp2_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_GRP], mutex_ids=[20]
            )
            sup2_group = pl.make_tile_group(
                type=f32_type, addrs=[VA_MS_SUP], mutex_ids=[21]
            )
            out2_group = pl.make_tile_group(
                type=in_type, addrs=[VA_OUT], mutex_ids=[13]
            )

            one_group2 = pl.make_tile_group(
                type=f32_type, addrs=[VA_ONE], mutex_ids=[14]
            )
            one_i32_group2 = pl.make_tile_group(
                type=i32_type, addrs=[VA_ONE_I32], mutex_ids=[15]
            )
            one_i32 = one_i32_group2.next()
            pl.set_validshape(one_i32, [TILE_ROWS, TILE_W])
            pl.mul(one_i32, one_i32, 0)
            pl.add(one_i32, one_i32, 1)
            one_slot = one_group2.next()
            pl.set_validshape(one_slot, [TILE_ROWS, TILE_W])
            pl.cast(one_slot, one_i32, mode=pl.RoundMode.CAST_NONE)

            total = row_tiles * t_blocks
            # 层级累加（与 path1/MultiSeg 同构）：r 步(<=8)->blk ->(bpg)->grp
            # ->(8)->sup ->(8)->acc。长链从 S 量级挪到 S/64 量级，
            # 误差 sqrt(r_total)*u -> ~1u。r_total<=8 时与线性版逐位一致。
            n_t = (r_total + ACC_BLOCK - 1) // ACC_BLOCK
            bpg = (n_t + ACC_GRP * ACC_SUP - 1) // (ACC_GRP * ACC_SUP)
            total_groups = (n_t + bpg - 1) // bpg
            supers = (total_groups + ACC_GRP - 1) // ACC_GRP
            for task in pl.range(core_id, total, num_cores):
                row_tile = task // t_blocks
                tb = task % t_blocks
                row_off = row_tile * TILE_ROWS
                t_off = tb * TILE_W
                valid_rows = pl.min(TILE_ROWS, outer - row_off)
                valid_t = pl.min(TILE_W, inner - t_off)

                acc = acc2_group.next()
                pl.set_validshape(acc, [valid_rows, valid_t])
                for j in pl.range(0, supers, 1):
                    groups_this_super = pl.min(ACC_GRP, total_groups - j * ACC_GRP)
                    for k in pl.range(0, groups_this_super, 1):
                        gid = j * ACC_GRP + k
                        blocks_this_group = pl.min(bpg, n_t - gid * bpg)
                        for lb in pl.range(0, blocks_this_group, 1):
                            ob = gid * bpg + lb
                            steps_this_block = pl.min(
                                ACC_BLOCK, r_total - ob * ACC_BLOCK
                            )
                            for rr in pl.range(0, steps_this_block, 1):
                                r = ob * ACC_BLOCK + rr
                                in_slot = in_group.next()
                                f32_slot = f32_group.next()
                                term_slot = term_group.next()
                                mask_slot = mask_group.next()

                                pl.set_validshape(in_slot, [valid_rows, valid_t])
                                pl.load(
                                    in_slot,
                                    x_tensor,
                                    [row_off, r * inner + t_off],
                                    order=[0, 1],
                                )

                                pl.set_validshape(f32_slot, [valid_rows, valid_t])
                                if data_dtype == pl.DT_FP32:
                                    pl.move(f32_slot, in_slot)
                                else:
                                    pl.cast(
                                        f32_slot,
                                        in_slot,
                                        mode=pl.RoundMode.CAST_NONE,
                                    )

                                pl.set_validshape(term_slot, [valid_rows, valid_t])
                                pl.set_validshape(mask_slot, [valid_rows, valid_t])

                                if Mode == MODE_P0:
                                    pl.ne(mask_slot, f32_slot, 0.0)
                                    pl.select(
                                        term_slot,
                                        mask_slot,
                                        one_slot,
                                        0.0,
                                        f32_slot,
                                    )
                                elif Mode == MODE_P1:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_P2:
                                    pl.abs(term_slot, f32_slot)
                                    pl.mul(term_slot, term_slot, term_slot)
                                elif Mode == MODE_PINF:
                                    pl.abs(term_slot, f32_slot)
                                elif Mode == MODE_PNEGINF:
                                    pl.abs(term_slot, f32_slot)
                                else:
                                    pl.abs(term_slot, f32_slot)
                                    pl.log(term_slot, term_slot)
                                    pl.mul(term_slot, term_slot, tiling.p_val)
                                    pl.exp(term_slot, term_slot)

                                blk = blk2_group.next()
                                pl.set_validshape(blk, [valid_rows, valid_t])
                                if rr == 0:
                                    pl.move(blk, term_slot)
                                else:
                                    if Mode == MODE_PINF:
                                        pl.maximum(blk, blk, term_slot)
                                    elif Mode == MODE_PNEGINF:
                                        pl.minimum(blk, blk, term_slot)
                                    else:
                                        pl.add(blk, blk, term_slot)

                            grp = grp2_group.next()
                            pl.set_validshape(grp, [valid_rows, valid_t])
                            if lb == 0:
                                pl.move(grp, blk2_group.current())
                            else:
                                if Mode == MODE_PINF:
                                    pl.maximum(grp, grp, blk2_group.current())
                                elif Mode == MODE_PNEGINF:
                                    pl.minimum(grp, grp, blk2_group.current())
                                else:
                                    pl.add(grp, grp, blk2_group.current())

                        sup = sup2_group.next()
                        pl.set_validshape(sup, [valid_rows, valid_t])
                        if k == 0:
                            pl.move(sup, grp2_group.current())
                        else:
                            if Mode == MODE_PINF:
                                pl.maximum(sup, sup, grp2_group.current())
                            elif Mode == MODE_PNEGINF:
                                pl.minimum(sup, sup, grp2_group.current())
                            else:
                                pl.add(sup, sup, grp2_group.current())

                    if j == 0:
                        pl.move(acc, sup2_group.current())
                    else:
                        if Mode == MODE_PINF:
                            pl.maximum(acc, acc, sup2_group.current())
                        elif Mode == MODE_PNEGINF:
                            pl.minimum(acc, acc, sup2_group.current())
                        else:
                            pl.add(acc, acc, sup2_group.current())

                if data_dtype == pl.DT_FP32:
                    pl.store(
                        y_tensor, acc2_group.current(), [row_off, t_off], order=[0, 1]
                    )
                else:
                    out_slot = out2_group.next()
                    pl.set_validshape(out_slot, [valid_rows, valid_t])
                    pl.cast(out_slot, acc2_group.current(), mode=pl.RoundMode.CAST_RINT)
                    pl.store(y_tensor, out_slot, [row_off, t_off], order=[0, 1])
