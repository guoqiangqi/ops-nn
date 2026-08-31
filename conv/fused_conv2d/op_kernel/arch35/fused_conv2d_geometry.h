/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d_geometry.h
 * \brief compile-time geometry of the fused conv1+conv2 operator -- INT8 / MC62 (5102)
 *
 * Every constant here is load-bearing and the set is jointly constrained; do
 * not change one in isolation. The host tiling in
 * op_host/op_tiling/fused_conv2d_tiling.cpp checks the incoming shape against
 * these values and refuses anything else, so a mismatch is a clean error at
 * tiling time rather than wrong numbers at run time.
 *
 * -------------------------------------------------------------------------
 * THE SHAPE
 * -------------------------------------------------------------------------
 *     x    [1, 32, 288, 112] int8
 *     w1   [64, 32, 3, 3]    int8, stride 1, pad 1
 *     mid  [1, 64, 288, 112] int8   <- never leaves the chip
 *     w2   [96, 64, 3, 3]    int8, stride 2, pad 1
 *     y    [1, 96, 144,  56] fp16   -> GM as [Ho2*Wo2, Cout2] = [8064, 96]
 *
 * WHAT CHANGED FROM THE PREVIOUS SHAPE, AND WHY IT MATTERS
 * The two convolutions swapped roles. It used to be conv1 stride 2 (288x112 ->
 * 144x56) then conv2 stride 1; now conv1 is stride 1 at full resolution and
 * conv2 does the downsample. Four consequences, all of them structural:
 *
 *   * conv1's M went 8,064 -> 32,256 while its K halved (Cin 64 -> 32, so
 *     K1 = 576 -> 288). Net: conv1 does 2x the MACs it used to, and it is now
 *     the dominant half of the operator rather than the cheap half.
 *   * the band's halo flipped ends. conv2's 3x3 window at stride 2 needs
 *     MID_ROWS = 2*HB + 1 = 37 conv1 rows per band instead of HB + 2 = 20, so
 *     'mid' is now the biggest L1 buffer (259 KB) -- but the recompute is
 *     SMALLER, not larger: 8 bands x 37 = 296 conv1 rows for 288 needed, 2.8%,
 *     down from 11.1%.
 *   * conv2 no longer fits one L0C. align16(M2)*COUT2 = 1008*96 = 96,768 int32
 *     = 387 KB against a 256 KB L0C, so CONV2_M_TILES is 3 and cannot be 1.
 *     The old FC2D_CONV2_MSPLIT switch is gone with it -- the split is forced.
 *   * Wo1 went 56 -> 112. 112 is a multiple of 16, so conv1's M sub-blocks may
 *     now have ANY row count; only conv2's (Wo2 = 56) still need even ones.
 *
 * -------------------------------------------------------------------------
 * WHY INT8
 * -------------------------------------------------------------------------
 * The 5102 (MC62CM12AA) cube has NO floating-point accumulator: mad() on
 * dav-510r2 exists only with an int32 L0C destination. So the pipeline is
 *
 *     x int8 -> conv1 -> int32 L0C -> (fixpipe VREQ8 requant)  -> int8 L1 'mid'
 *            -> conv2 -> int32 L0C -> (fixpipe VDEQF16 dequant)-> fp16 GM y
 *
 * On Ascend a C0 is always 32 BYTES, so C0 = 32 / sizeof(T) = 32 for int8.
 *
 * -------------------------------------------------------------------------
 * THE JOINT CONSTRAINTS. Do not change one constant in isolation.
 * -------------------------------------------------------------------------
 *
 * (1) K granularity. The int8 cube's [DtypeMKN] entry in MC62CM12AA.ini is
 *     DT_INT8 = 16, 32, 16, i.e. M0 = 16, K0 = 32, N0 = 16. Every TILE_K must
 *     therefore be a multiple of 32.
 *
 * (2) The fusion-point layout identity. conv1's fixpipe writes 'mid' as NZ:
 *         off(m, n) = (n / C0) * align16(dst_M) * C0 + m * C0 + (n % C0)
 *     conv2's img2col reads 'mid' as a flat NC1HWC0 image:
 *         off(c1, ih, iw, c0) = c1 * (Hi * Wi) * C0 + (ih * Wi + iw) * C0 + c0
 *     These are the same bytes iff align16(M1) == MID_ROWS * WO1. Wo1 = 112 is
 *     itself a multiple of 16, so the identity now holds for every MID_ROWS --
 *     it no longer constrains HB. If it were violated, channel strip 0 would be
 *     right and every later strip displaced: plausible-looking, wrong numbers.
 *
 * (3) The L0A/L0B ping-pong. fused_conv2d_impl.h indexes the L0A double buffer
 *     with a running counter that advances once per l0Free1.wait(), so buffer
 *     index == wait-counter parity BY CONSTRUCTION and no parity constraint on
 *     TILES1/TILES2 remains. Per chunk the counter now advances
 *     5*9 + 3*6 = 63 times -- odd, which is exactly the case the old
 *     l0a.get(tileIndex) form got wrong. Do not reintroduce it.
 *
 * (4) Two independent caps on an M sub-block, and they bind on opposite convs:
 *         L0A slot   align16(M_tile) * TILE_K  <= 32,768 bytes
 *         L0C        align16(M_tile) * COUT    <= 65,536 int32
 *     conv1 (Cout 64, K 288) is L0A-bound: TILE_K1 = 32 buys M_tile = 1008.
 *     conv2 (Cout 96, K 576) is L0C-bound at 682 rows-of-M, so its M_tile is
 *     6 output rows = 336 and TILE_K2 = 96 fills the L0A slot to 98%.
 *     Both choices minimise the mmad count for their conv:
 *         conv1  5 x 9 = 45 mmads  (floor M1*K1/32768 = 36.4)
 *         conv2  3 x 6 = 18 mmads  (floor M2*K2/32768 = 17.7)
 */

#ifndef FUSED_CONV2D_GEOMETRY_H
#define FUSED_CONV2D_GEOMETRY_H

// MC62 / 5102 only. Every size below is a 5102 on-chip capacity (L1 512 KB,
// L0A/L0B 64 KB, L0C 256 KB, BT 4 KB) and the dtype set is the 5102 cube's
// int8 -> int32 one. Compiled for another part these constants would still
// build and would be quietly wrong, so refuse instead.
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error "fused_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include <cstdint>

namespace FusedConv2d {

namespace geom_detail {
__aicore__ constexpr int Ceil16(int x)
{
    return (x + 15) / 16 * 16;
}
} // namespace geom_detail

// ---------------------------------------------------------------------------
// dtypes of the pipeline. Naming them here makes the dtype of every buffer
// checkable at the allocation site and a future dtype change one edit.
// ---------------------------------------------------------------------------
using FmT = int8_t;      // feature map in L1/L0A
using WtT = int8_t;      // weights in L1/L0B
using AccT = int32_t;    // L0C accumulator -- 5102 has no fp accumulator
using MidT = int8_t;     // the fused intermediate in L1
using BiasT = int32_t;   // bias, delivered through the BT (C2) table
using ScaleT = uint64_t; // packed per-channel requant / dequant table entry
// 最终输出是 fp16，和 baseline 的 conv1/conv2 同口径。conv2 的 fixpipe 因此走
// VDEQF16（int32 -> half 逐通道反量化）而不是 VREQ8。中间量 mid 仍是 int8 ——
// 那是融合省下 GM 往返的前提，而且换成 fp16 会让 conv2 的 mmad 从 int8 变 fp16、
// K fractal 32 掉到 16、mac 直接翻倍。
using OutT = half;

// ---------------------------------------------------------------------------
// C0 = 32 bytes / sizeof(elem) = 32 / 1 = 32 for an int8 feature map.
// ---------------------------------------------------------------------------
constexpr int C0 = 32;

// conv1: x[1, 32, 288, 112] int8, 3x3, stride 1, pad 1  ->  mid[1, 64, 288, 112]
constexpr int CI = 32;
constexpr int HI = 288;
constexpr int WI = 112;
// C1 = 1: the input is a SINGLE NC1HWC0 strip. That is why LoadFmRows' strip
// loop runs once and why a K tile may not cross a c1 seam -- there is none.
constexpr int C1 = CI / C0; // 1
constexpr int COUT1 = 64;
constexpr int STRIDE1 = 1;
constexpr int HO1 = 288; // (288 + 2*1 - 3) / 1 + 1 = 288
constexpr int WO1 = 112; // (112 + 2*1 - 3) / 1 + 1 = 112

// conv2: mid[1, 64, 288, 112] int8, 3x3, stride 2, pad 1  ->  y[1, 96, 144, 56]
constexpr int COUT2 = 96;
constexpr int STRIDE2 = 2;
constexpr int HO2 = 144; // (288 + 2*1 - 3) / 2 + 1 = 144
constexpr int WO2 = 56;  // (112 + 2*1 - 3) / 2 + 1 = 56

constexpr int KH = 3;
constexpr int KW = 3;
constexpr int PAD = 1;

constexpr int MID_C1 = COUT1 / C0; // 2

constexpr int K1 = C1 * KH * KW * C0;     // 288, ordered (c1, kh, kw, c0)
constexpr int K2 = MID_C1 * KH * KW * C0; // 576

// ---------------------------------------------------------------------------
// The band schedule.
//
// HB conv2 output rows per chunk. conv2 is stride 2, so its 3x3 window over a
// band of HB rows spans mid rows [2*o0 - 1, 2*o0 + 2*HB - 1] --
// MID_ROWS = 2*HB + 1 of them. conv1 is stride 1, so producing those needs one
// extra x row above and below: XROWS = MID_ROWS + 2.
//
// HB = 18 because NCHUNK must be 8: the 5102 has 8 fused cores and
// chunksPerCore = 1 is what lets the chunk-boundary PipeBarrier<PIPE_ALL>
// disappear entirely. 144 / 18 = 8 exactly.
//
// The seam arithmetic falls out unusually cleanly at stride 2. The window start
// is aRaw = 2*HB*chunk - 1, and aRaw + MID_ROWS = 2*HB*(chunk+1), which is
// <= HO1 for every chunk and EXACTLY HO1 for the last one. So the conv2 window
// never runs off the bottom: padBottom is identically 0, only chunk 0 clips
// (aRaw = -1 -> a = 0, padTop = 1), and conv2's img2col mStartPt is identically
// 0. Contrast the previous shape, where the last chunk carried both pads and
// mStartPt had to be nudged to stay 16-aligned.
//
// conv1's window is the one that clips at the bottom now: mid row a+MID_ROWS-1
// wants x row a+MID_ROWS, which on the last chunk is row 288 and does not
// exist. Hence padB1, computed per chunk in the impl.
// ---------------------------------------------------------------------------
constexpr int HB = 18;
constexpr int NCHUNK = HO2 / HB;                       // 8
constexpr int MID_ROWS = STRIDE2 * (HB - 1) + KH;      // 37
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + KH;   // 39

// 整块 mid 的 M —— 用于 L1 尺寸和 fixpipe 的 dstStride。Wo1 = 112 = 7*16，所以
// 它天然 16 对齐，MID_ROWS 是奇数也无所谓。
constexpr int M1 = MID_ROWS * WO1; // 4144

// ---------------------------------------------------------------------------
// conv1 的 M 子块。
//
// 上限来自 L0A：align16(M_tile) * TILE_K1 <= 32,768，TILE_K1 = 32 时
// M_tile <= 1024，即 9 行（9*112 = 1008）。L0C 同时要 align16(M)*64 <= 65,536，
// 也就是 M <= 1024 —— 两条线在这里正好重合。37 行因此至少要 5 块。
//
// 首块只有 4 行：conv1 一旦开工，剩下的 fm 就能在后台边算边灌，串行前缀从
// 整窗 136 KB 缩到 6 行 21 KB。子块数固定 5，所以 mmad 数（45）与怎么分无关，
// 首块做小是免费的。
// ---------------------------------------------------------------------------
constexpr int MID_TILE_ROWS_MAX = 9;
constexpr int CONV1_M_TILES = (MID_ROWS + MID_TILE_ROWS_MAX - 1) / MID_TILE_ROWS_MAX; // 5
constexpr int M1T_MAX = MID_TILE_ROWS_MAX * WO1;                                      // 1008

constexpr int CONV1_TILE_ROWS[CONV1_M_TILES] = {4, 9, 8, 8, 8};
constexpr int CONV1_TILE_ROW0[CONV1_M_TILES] = {0, 4, 13, 21, 29};
// 跑完第 ct 块所需的 x 窗口行数，按「中间 band」（padT1 = 0）算。
// 实际用的是 Min(xRows, CONV1_FM_ROWS[ct] - padT1)：chunk 0 有 padT1 = 1，少要
// 一行；最后一个 chunk 的第 39 行是 padBottom，不存在，被 xRows 截掉。
// 三种情况下这张表都严格递增，所以不会发出长度为 0 的 GM->L1。
constexpr int CONV1_FM_ROWS[CONV1_M_TILES] = {6, 15, 23, 31, 39};

// ---------------------------------------------------------------------------
// conv2 的 M 子块。
//
// 这次不是可选项：整条 band 的 L0C 要 align16(1008)*96 = 96,768 int32 = 387 KB，
// L0C 只有 256 KB。M_tile <= 65,536/96 = 682 个 M，Wo2 = 56 且 mStartPt 必须
// 16 对齐 -> 行数必须是偶数 -> 最多 12 行。取 6 行是为了配 TILE_K2 = 96：
// align16(336)*96 = 32,256，把 L0A 槽填到 98%，mmad 数落到 3*6 = 18，正好是
// M2*K2/32768 = 17.7 的下界。取 12 行只能配 TILE_K2 = 32，mmad 数翻到 36。
// ---------------------------------------------------------------------------
constexpr int M2 = HB * WO2; // 1008
constexpr int CONV2_M_TILES = 3;
constexpr int CONV2_TILE_ROWS[CONV2_M_TILES] = {6, 6, 6};
constexpr int CONV2_TILE_ROW0[CONV2_M_TILES] = {0, 6, 12};
constexpr int CONV2_TILE_ROWS_MAX = 6;
constexpr int M2T_MAX = CONV2_TILE_ROWS_MAX * WO2; // 336

// ---------------------------------------------------------------------------
// 每条 mmad 后的 PipeBarrier<PIPE_M>。真机实测去掉后 total 15.76 -> 14.84，
// 保留开关是因为它是个同步改动，CPU 仿真验不出来。
// ---------------------------------------------------------------------------
#ifndef FC2D_MBARRIER
#define FC2D_MBARRIER 0
#endif

// ---------------------------------------------------------------------------
// K tiling.
//
// C1 = 1，所以 CIN_BLOCKS 只能是 1：一个 strip 是不可分的。K1 = 288 = 9 个 C0
// fractal，TILE_K1 的合法取值只有 32 / 96 / 288。
//
// 选 32 而不是更大：img2col 的 load3d 条数 = M 子块数 x (K/32)，只由 M 子块数
// 决定；而 M 子块数 = ceil(M1 / (32768/TILE_K1))。TILE_K1 越小，一块能装的 M
// 越大，子块越少：
//     TILE_K1 = 32   M<=1024   5 块   45 条 mmad   45 条 load3d
//     TILE_K1 = 96   M<= 341  13 块   39 条 mmad  117 条 load3d
//     TILE_K1 = 288  M<= 113  37 块   37 条 mmad  333 条 load3d
// mmad 数差不多，MTE1 差 7 倍。取 32。
//
// TILE_K2 = 96 的理由在 CONV2_TILE_ROWS 那段：conv2 的 M 被 L0C 卡死在 336，
// 96 是把 L0A 槽填满、把 mmad 数压到下界的那一个。
// ---------------------------------------------------------------------------
constexpr int CIN_BLOCKS = 1;
constexpr int STRIPS_PER_BLOCK = C1 / CIN_BLOCKS; // 1
constexpr int KBLK = K1 / CIN_BLOCKS;             // 288
constexpr int TILE_K1 = 32;
constexpr int TILE_K2 = 96;
constexpr int TILES_PER_BLOCK = KBLK / TILE_K1; // 9
constexpr int TILES1 = K1 / TILE_K1;            // 9
constexpr int TILES2 = K2 / TILE_K2;            // 6

constexpr int PLANE_IN = HI * WI; // 32,256, one C1 plane of the NC1HWC0 input
// Highest conv1 output row a chunk may start staging from. With stride-2 conv2
// the last chunk lands exactly here, so this is an identity, not a clamp.
constexpr int A_LAST = HO1 - MID_ROWS; // 251

// ---------------------------------------------------------------------------
// 5102 on-chip capacities.
//
// L1 is the CPU simulation's 512 KB, not the part's 1 MB
// (kernel_utils_mode_cpu.h:283 caps 3510||5102 at 1024*512). Sizing to 512 KB
// keeps the UT and the board on the same geometry.
// ---------------------------------------------------------------------------
constexpr int L1_BYTES = 512 * 1024;
constexpr int L0A_BYTES = 64 * 1024;
constexpr int L0B_BYTES = 64 * 1024;
constexpr int L0C_BYTES = 256 * 1024;
constexpr int BT_BYTES = 4 * 1024;

constexpr int L0A_SLOT_BYTES = L0A_BYTES / 2; // 32,768, double buffered

constexpr int L0A1_BYTES = geom_detail::Ceil16(M1T_MAX) * TILE_K1 * (int)sizeof(FmT); // 1008*32 = 32,256
constexpr int L0A2_BYTES = geom_detail::Ceil16(M2T_MAX) * TILE_K2 * (int)sizeof(FmT); //  336*96 = 32,256

// 整套权重常驻 L0B：一个 band 里 conv1 阶段装 w1、conv2 阶段装 w2，各一次，
// 之后所有 mmad 按 k0 偏移去读。两套加起来 73,728 B 装不下 64 KB，所以是换，
// 不是并存。
constexpr int L0B1_BYTES = geom_detail::Ceil16(COUT1) * K1 * (int)sizeof(WtT); // 64*288 = 18,432
constexpr int L0B2_BYTES = geom_detail::Ceil16(COUT2) * K2 * (int)sizeof(WtT); // 96*576 = 55,296
constexpr int L0B_FULL_BYTES = L0B1_BYTES > L0B2_BYTES ? L0B1_BYTES : L0B2_BYTES; // 55,296

constexpr int L0A_SLOT_ELEMS = L0A_SLOT_BYTES / (int)sizeof(FmT); // 32,768
constexpr int L0B_FULL_ELEMS = L0B_FULL_BYTES / (int)sizeof(WtT); // 55,296

// 一块共享 L0C：conv1 的 M 子块用它的前缀，conv2 用它的前缀，两者在时间上互不
// 重叠，由 fixFree / fixReady 守。
constexpr int L0C1_ELEMS = geom_detail::Ceil16(M1T_MAX) * COUT1; // 1008*64 = 64,512 -> 258,048 B
constexpr int L0C2_ELEMS = geom_detail::Ceil16(M2T_MAX) * COUT2; //  336*96 = 32,256 -> 129,024 B
constexpr int L0C_SHARED_ELEMS = L0C2_ELEMS > L0C1_ELEMS ? L0C2_ELEMS : L0C1_ELEMS; // 64,512
constexpr int L0C_USED_BYTES = L0C_SHARED_ELEMS * (int)sizeof(AccT);                // 258,048

constexpr int BT_SLOT_ELEMS = 512;

// ---------------------------------------------------------------------------
// L1 residents, in ELEMENTS (int8 makes elements and bytes the same for four).
//   fm   136.5 KB      mid  259.0 KB
//   w1    18.0 KB      w2    54.0 KB
//   s1     0.5 KB      s2     0.75 KB
//   b1     0.25 KB     b2     0.375 KB
//   total 469.4 KB of 512 KB
// 'mid' is now the largest buffer by a wide margin -- that is the price of
// conv2's stride-2 halo (37 conv1 rows per 18 conv2 rows).
// ---------------------------------------------------------------------------
constexpr int FM_L1_ELEMS = XROWS * WI * CI; // 139,776 B
constexpr int MID_L1_ELEMS = M1 * COUT1;     // 265,216 B
constexpr int W1_L1_ELEMS = COUT1 * K1;      //  18,432 B
constexpr int W2_L1_ELEMS = COUT2 * K2;      //  55,296 B
constexpr int S1_L1_ELEMS = COUT1;           //     512 B (uint64 per channel)
constexpr int S2_L1_ELEMS = COUT2;           //     768 B
constexpr int B1_L1_ELEMS = COUT1;           //     256 B (int32)
constexpr int B2_L1_ELEMS = COUT2;           //     384 B

// ---------------------------------------------------------------------------
// 按 dtype 分成三块，块内用编译期偏移切。三块的顺序（int8 / uint64 / int32）
// 让 int8 段和重量化表都落在 512 B 边界上 —— fixpipe 的 L1 -> FB 取数要求。
// ---------------------------------------------------------------------------
constexpr int FM_L1_OFF = 0;
constexpr int MID_L1_OFF = FM_L1_OFF + FM_L1_ELEMS;
constexpr int W1_L1_OFF = MID_L1_OFF + MID_L1_ELEMS;
constexpr int W2_L1_OFF = W1_L1_OFF + W1_L1_ELEMS;
constexpr int L1_I8_ELEMS = W2_L1_OFF + W2_L1_ELEMS; // 478,720 B

constexpr int S1_L1_OFF = 0;
constexpr int S2_L1_OFF = S1_L1_OFF + S1_L1_ELEMS;
constexpr int L1_U64_ELEMS = S2_L1_OFF + S2_L1_ELEMS; // 160 elem = 1,280 B

constexpr int B1_L1_OFF = 0;
constexpr int B2_L1_OFF = B1_L1_OFF + B1_L1_ELEMS;
constexpr int L1_I32_ELEMS = B2_L1_OFF + B2_L1_ELEMS; // 160 elem = 640 B

// ---------------------------------------------------------------------------
// 编译期字节地址表。零次 TPipe::InitBuffer —— 每个缓冲直接用
// LocalTensor<T>(pos, byteAddr, elems) 构造。下面的 static_assert 兜住
// 「不重叠 / 不越界 / 对齐」。
// ---------------------------------------------------------------------------
constexpr int FM_L1_ADDR = 0;
constexpr int MID_L1_ADDR = FM_L1_ADDR + FM_L1_ELEMS * (int)sizeof(FmT);
constexpr int W1_L1_ADDR = MID_L1_ADDR + MID_L1_ELEMS * (int)sizeof(MidT);
constexpr int W2_L1_ADDR = W1_L1_ADDR + W1_L1_ELEMS * (int)sizeof(WtT);
constexpr int S1_L1_ADDR = W2_L1_ADDR + W2_L1_ELEMS * (int)sizeof(WtT);
constexpr int S2_L1_ADDR = S1_L1_ADDR + S1_L1_ELEMS * (int)sizeof(ScaleT);
constexpr int B1_L1_ADDR = S2_L1_ADDR + S2_L1_ELEMS * (int)sizeof(ScaleT);
constexpr int B2_L1_ADDR = B1_L1_ADDR + B1_L1_ELEMS * (int)sizeof(BiasT);
constexpr int L1_END_ADDR = B2_L1_ADDR + B2_L1_ELEMS * (int)sizeof(BiasT);

constexpr int L0A_S0_ADDR = 0; // L0A 两个槽
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;    // 整套权重常驻
constexpr int BT_S0_ADDR = 0;  // BT 两个槽（b1 / b2）
constexpr int BT_S1_ADDR = BT_S0_ADDR + BT_SLOT_ELEMS * (int)sizeof(BiasT);
constexpr int L0C_ADDR = 0;

// ---------------------------------------------------------------------------
// 写死事件 ID（FC2D_FIXED_EVID = 1）。
//
// 默认 0：真机上写死之后 CUBE 读 L0A 报多 bit ECC（retCode=0x26，
// errcode 8），因为 AscendC 框架自己也会 AllocEventID，写死的号可能和它撞。
// 表留在这里是因为它本身是自洽的（每个 HardEvent 一个独立的 8 个 ID 池，
// QUE_MAX_EVENT = 8），要再试需要先摸清框架占了哪些号。
// ---------------------------------------------------------------------------
#ifndef FC2D_FIXED_EVID
#define FC2D_FIXED_EVID 0
#endif

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1;
constexpr int EVID_L1READY0 = 0, EVID_L1READY0B = 1, EVID_L1READY1 = 2;
constexpr int EVID_L0FREE0 = 0, EVID_L0BFREE = 1, EVID_L0FREE1_A = 2, EVID_L0FREE1_B = 3;
constexpr int EVID_L0READY0 = 0, EVID_L0BREADY = 1, EVID_L0READY1_A = 2, EVID_L0READY1_B = 3;
constexpr int EVID_FIXFREE = 0, EVID_FIXREADY = 0;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;
constexpr int EVID_MAX_PER_KIND = 4;

constexpr int L1_USED_BYTES = FM_L1_ELEMS * (int)sizeof(FmT) + MID_L1_ELEMS * (int)sizeof(MidT) +
                              W1_L1_ELEMS * (int)sizeof(WtT) + W2_L1_ELEMS * (int)sizeof(WtT) +
                              S1_L1_ELEMS * (int)sizeof(ScaleT) + S2_L1_ELEMS * (int)sizeof(ScaleT) +
                              B1_L1_ELEMS * (int)sizeof(BiasT) + B2_L1_ELEMS * (int)sizeof(BiasT); // 480,640

// ---------------------------------------------------------------------------
// mac 拆半探针。0 = 正常；1 = conv1 跑两遍；2 = conv2 跑两遍。差值给出各自
// 在 mac / mte1 上的净占用，剩下的是两个卷积都不属于的「固定」开销。
// ---------------------------------------------------------------------------
#ifndef FC2D_PROBE
#define FC2D_PROBE 0
#endif
constexpr int REP1 = (FC2D_PROBE == 1) ? 2 : 1;
constexpr int REP2 = (FC2D_PROBE == 2) ? 2 : 1;

constexpr int MMAD_M0 = 16;
constexpr int MMAD_K0 = 32;
constexpr int MMAD_N0 = 16;

// conv1 的 fixpipe 写 mid 时的 dstStride，单位是元素。必须等于 conv2 img2col
// 眼里的 strip 间距 Hi*Wi*C0，否则 strip 0 对、后面的 strip 全部错位。
constexpr int MID_FIX_DST_STRIDE = geom_detail::Ceil16(M1) * C0; // 132,608 elements

// GM 侧的元素数，UT 用来对账。
constexpr int X_GM_ELEMS = C1 * HI * WI * C0; // 1,032,192 int8
constexpr int W1_GM_ELEMS = COUT1 * K1;       //    18,432 int8
constexpr int W2_GM_ELEMS = COUT2 * K2;       //    55,296 int8
constexpr int B1_GM_ELEMS = COUT1;            //        64 int32
constexpr int B2_GM_ELEMS = COUT2;            //        96 int32
constexpr int S1_GM_ELEMS = COUT1;            //        64 uint64
constexpr int S2_GM_ELEMS = COUT2;            //        96 uint64
constexpr int M_ROWS = HO2 * WO2;             //     8,064
constexpr int Y_GM_ELEMS = M_ROWS * COUT2;    //   774,144 half = 1,548,288 B

// ---------------------------------------------------------------------------
// 兜底检查。上面每一条推导都在这里有一条对应的 static_assert。
// ---------------------------------------------------------------------------
static_assert(C0 == 32 / (int)sizeof(FmT), "C0 must be 32 bytes' worth of feature-map elements");
static_assert(CI % C0 == 0, "Cin must be a whole number of C0s (no C0 padding path here)");
static_assert(COUT1 % C0 == 0, "the fused intermediate's Cin must be a whole number of C0s");

// ---- shape self-consistency ----
static_assert(HO1 == (HI + 2 * PAD - KH) / STRIDE1 + 1, "Ho1 disagrees with Hi/stride1/pad");
static_assert(WO1 == (WI + 2 * PAD - KW) / STRIDE1 + 1, "Wo1 disagrees with Wi/stride1/pad");
static_assert(HO2 == (HO1 + 2 * PAD - KH) / STRIDE2 + 1, "Ho2 disagrees with Ho1/stride2/pad");
static_assert(WO2 == (WO1 + 2 * PAD - KW) / STRIDE2 + 1, "Wo2 disagrees with Wo1/stride2/pad");

// ---- K tiling ----
static_assert(C1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide C1 -- with CI = 32 and C0 = 32, C1 is 1");
static_assert(K1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide K1");
static_assert(KBLK == STRIPS_PER_BLOCK * KH * KW * C0,
              "the K range of a cin block must be exactly its strips' K range");
static_assert(STRIPS_PER_BLOCK >= 1, "CIN_BLOCKS cannot exceed C1 -- a strip is indivisible");
static_assert(TILE_K1 % MMAD_K0 == 0, "TILE_K1 must be a multiple of the int8 cube K0 = 32");
static_assert(TILE_K2 % MMAD_K0 == 0, "TILE_K2 must be a multiple of the int8 cube K0 = 32");
static_assert(KBLK % TILE_K1 == 0, "TILE_K1 must tile a cin block exactly");
static_assert(K2 % TILE_K2 == 0, "TILE_K2 must tile K2 exactly");

// ---- M tiling ----
// Wo1 = 112 = 7*16, so rows * WO1 is 16-aligned for ANY row count. This is what
// frees conv1's sub-blocks from the even-rows rule the previous shape needed.
static_assert(WO1 % MMAD_M0 == 0, "Wo1 must be 16-aligned or conv1's M sub-blocks need even row counts");
static_assert(M1 % MMAD_M0 == 0, "M1 must be 16-aligned");
static_assert(M1T_MAX % MMAD_M0 == 0, "M1T_MAX 必须 16 对齐 —— img2col 的 mStartPt 和 mExtension 都要");
static_assert(CONV1_M_TILES * MID_TILE_ROWS_MAX >= MID_ROWS, "子块必须盖住整块 mid");
static_assert((CONV1_M_TILES - 1) * MID_TILE_ROWS_MAX < MID_ROWS, "子块数多了，会有空块");
static_assert(CONV1_M_TILES == 5, "下面三张排布表是按 5 个子块手写的");
static_assert(CONV1_TILE_ROWS[0] + CONV1_TILE_ROWS[1] + CONV1_TILE_ROWS[2] + CONV1_TILE_ROWS[3] +
                      CONV1_TILE_ROWS[4] ==
                  MID_ROWS,
              "conv1 的 M 子块必须正好盖住 MID_ROWS 行");
static_assert(CONV1_TILE_ROWS[0] <= MID_TILE_ROWS_MAX && CONV1_TILE_ROWS[1] <= MID_TILE_ROWS_MAX &&
                  CONV1_TILE_ROWS[2] <= MID_TILE_ROWS_MAX && CONV1_TILE_ROWS[3] <= MID_TILE_ROWS_MAX &&
                  CONV1_TILE_ROWS[4] <= MID_TILE_ROWS_MAX,
              "子块行数超过 M1T_MAX 所依据的上限，L0A / L0C 会装不下");
static_assert(CONV1_TILE_ROW0[0] == 0 && CONV1_TILE_ROW0[1] == CONV1_TILE_ROW0[0] + CONV1_TILE_ROWS[0] &&
                  CONV1_TILE_ROW0[2] == CONV1_TILE_ROW0[1] + CONV1_TILE_ROWS[1] &&
                  CONV1_TILE_ROW0[3] == CONV1_TILE_ROW0[2] + CONV1_TILE_ROWS[2] &&
                  CONV1_TILE_ROW0[4] == CONV1_TILE_ROW0[3] + CONV1_TILE_ROWS[3],
              "CONV1_TILE_ROW0 必须是 CONV1_TILE_ROWS 的前缀和");
// x 行数 = 该子块最后一行 mid 所需的行数（中间 band，padT1 = 0）:
//   need(R) = STRIDE1*(R-1) + KH  with R = ROW0 + ROWS  ==  R + 2 at stride 1.
static_assert(CONV1_FM_ROWS[0] == STRIDE1 * (CONV1_TILE_ROW0[0] + CONV1_TILE_ROWS[0] - 1) + KH &&
                  CONV1_FM_ROWS[1] == STRIDE1 * (CONV1_TILE_ROW0[1] + CONV1_TILE_ROWS[1] - 1) + KH &&
                  CONV1_FM_ROWS[2] == STRIDE1 * (CONV1_TILE_ROW0[2] + CONV1_TILE_ROWS[2] - 1) + KH &&
                  CONV1_FM_ROWS[3] == STRIDE1 * (CONV1_TILE_ROW0[3] + CONV1_TILE_ROWS[3] - 1) + KH &&
                  CONV1_FM_ROWS[4] == STRIDE1 * (CONV1_TILE_ROW0[4] + CONV1_TILE_ROWS[4] - 1) + KH,
              "CONV1_FM_ROWS 必须等于该子块最后一行 mid 所需要的 x 行数");
static_assert(CONV1_FM_ROWS[CONV1_M_TILES - 1] == XROWS, "最后一个子块必须用满整个 fm 窗口");
// 严格递增 —— 分段灌不能回退，也不能发出长度为 0 的 GM->L1。带上 -1（chunk 0
// 的 padT1）之后仍然严格递增，因为每一步至少 +2。
static_assert(CONV1_FM_ROWS[0] < CONV1_FM_ROWS[1] && CONV1_FM_ROWS[1] < CONV1_FM_ROWS[2] &&
                  CONV1_FM_ROWS[2] < CONV1_FM_ROWS[3] && CONV1_FM_ROWS[3] < CONV1_FM_ROWS[4],
              "分段灌是严格递增的");
static_assert(CONV1_FM_ROWS[0] >= 1 && CONV1_FM_ROWS[CONV1_M_TILES - 2] < XROWS,
              "首段非空，且最后一段之前必须还有行没灌");

static_assert(M2 % MMAD_M0 == 0, "M2 must be 16-aligned");
static_assert(CONV2_M_TILES == 3, "下面两张排布表是按 3 个子块手写的");
static_assert(CONV2_TILE_ROWS[0] + CONV2_TILE_ROWS[1] + CONV2_TILE_ROWS[2] == HB,
              "conv2 的 M 子块必须正好盖住 HB 行");
static_assert(CONV2_TILE_ROWS[0] % 2 == 0 && CONV2_TILE_ROWS[1] % 2 == 0 && CONV2_TILE_ROWS[2] % 2 == 0,
              "conv2 子块行数必须是偶数，否则 rows*56 不是 16 的倍数（mStartPt / mExtension 都要 16 对齐）");
static_assert(CONV2_TILE_ROW0[0] == 0 && CONV2_TILE_ROW0[1] == CONV2_TILE_ROWS[0] &&
                  CONV2_TILE_ROW0[2] == CONV2_TILE_ROWS[0] + CONV2_TILE_ROWS[1],
              "CONV2_TILE_ROW0 必须是 CONV2_TILE_ROWS 的前缀和");
static_assert(CONV2_TILE_ROWS[0] <= CONV2_TILE_ROWS_MAX && CONV2_TILE_ROWS[1] <= CONV2_TILE_ROWS_MAX &&
                  CONV2_TILE_ROWS[2] <= CONV2_TILE_ROWS_MAX,
              "conv2 子块行数超过 M2T_MAX 所依据的上限");

static_assert(HB % 2 == 0, "HB must be even so that HB*Wo2 is 16-aligned");
static_assert(HO2 % HB == 0, "HB must divide Ho2 so no chunk is ragged");
static_assert(COUT1 % MMAD_N0 == 0 && COUT2 % MMAD_N0 == 0, "Cout must be 16-aligned");
static_assert(COUT1 % 16 == 0, "the L0C->L1 NZ fixpipe requires nSize % 16 == 0");

// ---- the fusion point ----
static_assert(MID_FIX_DST_STRIDE == MID_ROWS * WO1 * C0,
              "L0C->L1 dstStride (align16(M1)*C0 elements) must equal conv2's Hi*Wi*C0, or channel "
              "strip 0 is correct and every later strip is displaced");
static_assert(MID_L1_ELEMS == MID_C1 * MID_ROWS * WO1 * C0,
              "the mid L1 buffer must be exactly MID_C1 NC1HWC0 strips");

// ---- on-chip capacities ----
static_assert(L0A1_BYTES <= L0A_SLOT_BYTES, "conv1 L0A tile does not fit a DBuff slot");
static_assert(L0A2_BYTES <= L0A_SLOT_BYTES, "conv2 L0A tile does not fit a DBuff slot");
static_assert(L0B_FULL_BYTES <= L0B_BYTES,
              "整套权重放不进 L0B —— 那就只能退回按 K tile 重装的老写法");
static_assert(L0A_SLOT_BYTES * 2 <= L0A_BYTES, "L0A DBuff exceeds the bank");
static_assert(L0C_USED_BYTES <= L0C_BYTES, "共享的 L0C 缓冲装不下最大的那个 M 子块");
static_assert(L0C1_ELEMS <= L0C_SHARED_ELEMS && L0C2_ELEMS <= L0C_SHARED_ELEMS,
              "两个卷积的子块都必须能放进共享 L0C 的前缀");
static_assert(BT_SLOT_ELEMS * 2 * (int)sizeof(BiasT) <= BT_BYTES, "BT DBuff exceeds the bias table");
static_assert(COUT1 <= BT_SLOT_ELEMS && COUT2 <= BT_SLOT_ELEMS, "bias row does not fit a BT slot");
static_assert(L1_USED_BYTES <= L1_BYTES, "L1 residents exceed the bank");

// ---- 手工管地址之后的兜底：不重叠、不越界、对齐 ----
static_assert(L1_END_ADDR == L1_USED_BYTES, "L1 地址表首尾相接，不能有洞也不能重叠");
static_assert(L1_END_ADDR <= L1_BYTES, "L1 地址表越界");
static_assert(FM_L1_ADDR < MID_L1_ADDR && MID_L1_ADDR < W1_L1_ADDR && W1_L1_ADDR < W2_L1_ADDR &&
                  W2_L1_ADDR < S1_L1_ADDR && S1_L1_ADDR < S2_L1_ADDR && S2_L1_ADDR < B1_L1_ADDR &&
                  B1_L1_ADDR < B2_L1_ADDR,
              "L1 地址必须严格递增");
static_assert(FM_L1_ADDR % 512 == 0 && MID_L1_ADDR % 512 == 0 && W1_L1_ADDR % 512 == 0 &&
                  W2_L1_ADDR % 512 == 0 && S1_L1_ADDR % 512 == 0 && S2_L1_ADDR % 512 == 0,
              "L1 上的 int8 段和重量化表都必须 512 对齐 —— fixpipe 的 L1->FB 取数要求");
static_assert(B1_L1_ADDR % 32 == 0 && B2_L1_ADDR % 32 == 0, "bias 地址必须 32 对齐");
static_assert(L0A_S1_ADDR + L0A_SLOT_BYTES <= L0A_BYTES, "L0A 两个槽越界");
static_assert(L0B_ADDR + L0B_FULL_BYTES <= L0B_BYTES, "L0B 越界");
static_assert(BT_S1_ADDR + BT_SLOT_ELEMS * (int)sizeof(BiasT) <= BT_BYTES, "BT 两个槽越界");
static_assert(L0C_ADDR + L0C_USED_BYTES <= L0C_BYTES, "L0C 越界");

static_assert(EVID_L1FREE0 != EVID_L1FREE1, "MTE1_MTE2 事件重号");
static_assert(EVID_L1READY0 != EVID_L1READY0B && EVID_L1READY0 != EVID_L1READY1 &&
                  EVID_L1READY0B != EVID_L1READY1,
              "MTE2_MTE1 事件重号");
static_assert(EVID_L0FREE0 != EVID_L0BFREE && EVID_L0FREE0 != EVID_L0FREE1_A &&
                  EVID_L0FREE0 != EVID_L0FREE1_B && EVID_L0BFREE != EVID_L0FREE1_A &&
                  EVID_L0BFREE != EVID_L0FREE1_B && EVID_L0FREE1_A != EVID_L0FREE1_B,
              "M_MTE1 事件重号");
static_assert(EVID_L0READY0 != EVID_L0BREADY && EVID_L0READY0 != EVID_L0READY1_A &&
                  EVID_L0READY0 != EVID_L0READY1_B && EVID_L0BREADY != EVID_L0READY1_A &&
                  EVID_L0BREADY != EVID_L0READY1_B && EVID_L0READY1_A != EVID_L0READY1_B,
              "MTE1_M 事件重号");
static_assert(EVID_L1FREE1 < EVID_MAX_PER_KIND && EVID_L1READY1 < EVID_MAX_PER_KIND &&
                  EVID_L0FREE1_B < EVID_MAX_PER_KIND && EVID_L0READY1_B < EVID_MAX_PER_KIND,
              "事件 ID 超出单类可用数");

static_assert(L1_I8_ELEMS * (int)sizeof(FmT) + L1_U64_ELEMS * (int)sizeof(ScaleT) +
                      L1_I32_ELEMS * (int)sizeof(BiasT) == L1_USED_BYTES,
              "分组之后的总字节数必须和逐个分配时一样");
static_assert(FM_L1_OFF % 512 == 0 && MID_L1_OFF % 512 == 0 && W1_L1_OFF % 512 == 0 &&
                      W2_L1_OFF % 512 == 0,
              "int8 段的每个偏移都必须 512 对齐");
static_assert(S1_L1_OFF * (int)sizeof(ScaleT) % 32 == 0 && S2_L1_OFF * (int)sizeof(ScaleT) % 32 == 0,
              "重量化表的偏移必须 32 对齐 —— fixpipe 的 L1->FB 取数按 32 B 块走");
static_assert(B1_L1_OFF * (int)sizeof(BiasT) % 32 == 0 && B2_L1_OFF * (int)sizeof(BiasT) % 32 == 0,
              "bias 的偏移必须 32 对齐");
static_assert(S1_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0 && S2_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0,
              "a requant table must be a whole number of 32 B DataCopy blocks");

// ---- the band schedule ----
static_assert(XROWS <= HI, "a chunk stages more input rows than the image has");
static_assert(MID_ROWS <= HO1, "a chunk stages more conv1 rows than conv1 produces");
static_assert(A_LAST >= 0 && A_LAST + MID_ROWS == HO1, "A_LAST must be the last legal window start");
// 最后一个 band 的窗口起点正好等于 A_LAST —— 所以 conv2 侧永远不需要下边界钳位，
// padB2 恒 0、mStartPt 恒 0。这条一旦不成立，impl 里那两个「恒定」就都错了。
static_assert(STRIDE2 * (HO2 - HB) - PAD == A_LAST,
              "conv2 的最后一个 band 必须正好贴着 conv1 输出的底边");
static_assert(NCHUNK * HB == HO2, "chunks must cover the output exactly");

} // namespace FusedConv2d

#endif // FUSED_CONV2D_GEOMETRY_H
