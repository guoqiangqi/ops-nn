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
 * \brief compile-time geometry of the fused conv1+conv2 operator -- MC62 (5102)
 *
 * Every constant here is load-bearing and the set is jointly constrained; do
 * not change one in isolation. The host tiling in
 * op_host/op_tiling/fused_conv2d_tiling.cpp checks the incoming shape against
 * these values and refuses anything else, so a mismatch is a clean error at
 * tiling time rather than wrong numbers at run time.
 *
 * -------------------------------------------------------------------------
 * THE OPERATOR
 * -------------------------------------------------------------------------
 *     x        [1, 32, 288, 112]  fp16   NCHW
 *     scale_x  [1]                fp32   q = round_half_even(x * scale_x)
 *     filter1  [9, 4, 16, 32]     int8   FRACTAL_Z of [64, 32, 3, 3]
 *     bias1    [64]               int32  seeded into L0C through the BT table
 *     scale1   [64]               uint64 VREQ8 per-channel requant table
 *     filter2  [18, 6, 16, 32]    int8   FRACTAL_Z of [96, 64, 3, 3]
 *     scale2   [96]               uint64 VDEQF16 per-channel dequant table
 *     bias2    [96]               int32  seeded into L0C through the BT table
 *     y        [1, 96, 144, 56]   fp16   NCHW
 *
 *     x --quant--> int8 --conv1 3x3 s1 p1--> int32 --requant+ReLU--> mid int8
 *       --conv2 3x3 s2 p1--> int32 --dequant--> fp16 --+bias2--> --ReLU--> y
 *
 * 两个 bias 都是 int32，都经 BT（C2）表在第一条 mmad 之前进 L0C，也就是加在
 * **累加器的量纲**上。于是两个卷积的收尾形状完全一样:
 *
 *     acc = bias + filter (*) in        int32，精确
 *     out = relu(quant(acc * scale))    fixpipe 随路做量化和 ReLU
 *
 * 结果是**输出侧一点向量都不用**:conv2 的 fixpipe 直接把 L0C 反量化成 fp16、
 * 顺带 ReLU、并按 CO2Layout::COLUMN_MAJOR 写成 [通道, 位置] —— 那就是 NCHW ——
 * 一步到 GM。两个卷积因此是纯 cube 的，唯一的向量工作是输入量化。
 *
 * -------------------------------------------------------------------------
 * WHY THIS IS ONE KERNEL AND NOT TWO
 * -------------------------------------------------------------------------
 * MC62CM12AA.ini says `cube_vector_combine=fuse` and kernel_macros.h puts 5102
 * under `ASCEND_IS_AICORE constexpr(true)`: cube and vector are the same core
 * running the same program, sharing L1/L0/UB. So the quantisation (vector), the
 * two convolutions (cube) and the bias+ReLU epilogue (vector) all live in one
 * kernel with no cross-core sync and no GM round trip. The paths that make it
 * work, all present in dav_m510:
 *
 *     copy_gm_to_ubuf      GM -> UB     the fp16 input
 *     copy_ubuf_to_cbuf    UB -> L1     the quantised int8 feature map
 *     copy_matrix_cc_to_ub L0C -> UB    conv2's dequantised fp16, via Fixpipe
 *                                       with FixpipeConfig::isToUB (5102 only)
 *     copy_ubuf_to_gm      UB -> GM     the final fp16
 *
 * -------------------------------------------------------------------------
 * THE TWO TRANSPOSES, AND WHY THEY ARE IN fp16
 * -------------------------------------------------------------------------
 * x is NCHW but img2col wants NC1HWC0; y is produced by the fixpipe as
 * [positions, channels] but must go out NCHW. Both are
 * AscendC's `Transpose` with TRANSPOSE_NCHW2NHWC / TRANSPOSE_NHWC2NCHW, which
 * dav_m510 implements for 16-bit and 8-bit element types.
 *
 * They are done in fp16, not int8, and that is a HARD constraint rather than a
 * preference: the implementation computes
 *     imageBlockNum = H * W * sizeof(T) / 32
 * as an integer, so H*W*sizeof(T) must be a multiple of 32. A segment of `r`
 * rows has H*W = r*112, and r*112*2/32 = r*7 is always whole for fp16 while
 * r*112/32 = r*3.5 is only whole for even r in int8. The conv1 M sub-blocks
 * below are {5,8,8,8,8}, whose staging segments are 6/7 and 8 rows -- 7 is odd,
 * so an int8 transpose would silently truncate that segment. Quantise AFTER the
 * transpose, not before.
 *
 * -------------------------------------------------------------------------
 * THE JOINT CONSTRAINTS. Do not change one constant in isolation.
 * -------------------------------------------------------------------------
 *
 * (1) K granularity. The int8 cube's [DtypeMKN] entry in MC62CM12AA.ini is
 *     DT_INT8 = 16, 32, 16, i.e. M0 = 16, K0 = 32, N0 = 16. Every TILE_K must
 *     be a multiple of 32.
 *
 * (2) The fusion-point layout identity. conv1's fixpipe writes 'mid' as NZ:
 *         off(m, n) = (n / C0) * align16(dst_M) * C0 + m * C0 + (n % C0)
 *     conv2's img2col reads 'mid' as a flat NC1HWC0 image:
 *         off(c1, ih, iw, c0) = c1 * (Hi * Wi) * C0 + (ih * Wi + iw) * C0 + c0
 *     These are the same bytes iff align16(M1) == MID_ROWS * WO1. Wo1 = 112 is
 *     itself a multiple of 16, so the identity holds for every MID_ROWS.
 *
 * (3) FRACTAL_Z is already the layout L0B wants. A conv weight in FRACTAL_Z is
 *         [Cin1*KH*KW][Cout1][16][C0]  ->  kf*align16(Cout)*C0 + cout*C0 + cin0
 *     and that is byte-for-byte the NZ block this kernel used to build with an
 *     ND2NZ copy from a [Cout, K] blob. So the weights are copied GM -> L1
 *     verbatim -- no format conversion anywhere.
 *
 * (4) Two independent caps on an M sub-block, binding on opposite convs:
 *         L0A slot   align16(M_tile) * TILE_K  <= 32,768 bytes
 *         L0C        align16(M_tile) * COUT    <= 65,536 int32
 *     conv1 (Cout 64, K 288) is L0A-bound; conv2 (Cout 96, K 576) is L0C-bound.
 *         conv1  5 x 9 = 45 mmads  (floor M1*K1/32768 = 36.4)
 *         conv2  3 x 6 = 18 mmads  (floor M2*K2/32768 = 17.7)
 *
 * (5) UB. 253,952 B total, and the two vector phases never overlap in time
 *     (the feature map is quantised during conv1; the epilogue runs after
 *     conv2), so they share one address range. See the UB table below.
 */

#ifndef FUSED_CONV2D_GEOMETRY_H
#define FUSED_CONV2D_GEOMETRY_H

// MC62 / 5102 only. Every size below is a 5102 on-chip capacity (L1 512 KB,
// L0A/L0B 64 KB, L0C 256 KB, UB 248 KB) and the dtype set is the 5102 cube's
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
// dtypes of the pipeline.
// ---------------------------------------------------------------------------
using XT = half;         // GM input, NCHW fp16 -- quantised on the way in
using QScaleT = float;   // the quantisation multiplier, one scalar
using FmT = int8_t;      // quantised feature map in L1/L0A
using WtT = int8_t;      // weights in L1/L0B (FRACTAL_Z, copied verbatim)
using AccT = int32_t;    // L0C accumulator -- 5102 has no fp accumulator
using MidT = int8_t;     // the fused intermediate in L1
using ScaleT = uint64_t; // packed per-channel requant / dequant table entry
using Bias1T = int32_t;  // conv1 bias -- into L0C through the BT (C2) table
using Bias2T = int32_t;  // conv2 bias -- likewise; both convs are pure cube
using OutT = half;       // GM output, NCHW fp16

// ---------------------------------------------------------------------------
// C0 = 32 bytes / sizeof(elem). The feature map reaching the cube is int8, so
// C0 = 32 and C1 = Cin/32 = 1: a single NC1HWC0 strip.
// ---------------------------------------------------------------------------
constexpr int C0 = 32;

// conv1: x[1, 32, 288, 112], 3x3, stride 1, pad 1  ->  mid[1, 64, 288, 112]
constexpr int CI = 32;
constexpr int HI = 288;
constexpr int WI = 112;
constexpr int C1 = CI / C0; // 1
constexpr int COUT1 = 64;
constexpr int STRIDE1 = 1;
constexpr int HO1 = 288;
constexpr int WO1 = 112;

// conv2: mid[1, 64, 288, 112], 3x3, stride 2, pad 1  ->  y[1, 96, 144, 56]
constexpr int COUT2 = 96;
constexpr int STRIDE2 = 2;
constexpr int HO2 = 144;
constexpr int WO2 = 56;

constexpr int KH = 3;
constexpr int KW = 3;
constexpr int PAD = 1;

constexpr int MID_C1 = COUT1 / C0; // 2

constexpr int K1 = C1 * KH * KW * C0;     // 288
constexpr int K2 = MID_C1 * KH * KW * C0; // 576

// ---------------------------------------------------------------------------
// The band schedule.
//
// HB conv2 output rows per chunk. conv2 is stride 2, so its 3x3 window over a
// band of HB rows spans MID_ROWS = 2*HB + 1 conv1 rows; conv1 is stride 1, so
// producing those needs one extra x row above and below: XROWS = MID_ROWS + 2.
//
// HB = 18 because NCHUNK must be 8: the 5102 has 8 cores and chunksPerCore = 1
// is what lets the chunk-boundary PipeBarrier<PIPE_ALL> disappear entirely.
//
// The seam arithmetic is clean at stride 2. The window start is
// aRaw = 2*HB*chunk - 1, and aRaw + MID_ROWS = 2*HB*(chunk+1) <= HO1 with
// equality on the last chunk. So conv2's window never runs off the bottom:
// padBottom is identically 0, only chunk 0 clips at the top, and conv2's
// img2col mStartPt is identically 0. conv1 is the one that clips at the
// bottom, so it carries a runtime padB1 and a runtime row count xRows.
// ---------------------------------------------------------------------------
constexpr int HB = 18;
constexpr int NCHUNK = HO2 / HB;                     // 8
constexpr int MID_ROWS = STRIDE2 * (HB - 1) + KH;    // 37
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + KH; // 39

// 整块 mid 的 M —— 用于 L1 尺寸和 fixpipe 的 dstStride。Wo1 = 112 = 7*16，所以
// 它天然 16 对齐，MID_ROWS 是奇数也无所谓。
constexpr int M1 = MID_ROWS * WO1; // 4144

// ---------------------------------------------------------------------------
// conv1 的 M 子块 —— {5, 8, 8, 8, 8}。
//
// 上限本来是 9 行（L0A: align16(M)*32 <= 32,768 给到 M <= 1024 = 9 行）。压到 8
// 行是被上面「转置必须在 fp16 上做」那条反推出来的:每段灌的 x 行数 = 相邻两个
// CONV1_FM_ROWS 之差,取 9 行子块会让某一段变成 9 行,UB 的 A 相位就要 161 KB,
// 加上转置的 tmp 装不下。8 行让 A 相位落到 143,360 B。
//
// 首块只有 5 行:conv1 一旦开工,剩下的 fm 就能在后台边算边灌,串行前缀从整窗
// 136 KB 缩到 7 行 25 KB。子块数固定 5,所以 mmad 数(45)与怎么分无关。
// ---------------------------------------------------------------------------
constexpr int MID_TILE_ROWS_MAX = 8;
constexpr int CONV1_M_TILES = 5;
constexpr int M1T_MAX = MID_TILE_ROWS_MAX * WO1; // 896

constexpr int CONV1_TILE_ROWS[CONV1_M_TILES] = {5, 8, 8, 8, 8};
constexpr int CONV1_TILE_ROW0[CONV1_M_TILES] = {0, 5, 13, 21, 29};
// 跑完第 ct 块所需的 x 窗口行数，按「中间 band」（padT1 = 0）算。
// 实际用的是 Min(xRows, CONV1_FM_ROWS[ct] - padT1)。三种 chunk 下每段的行数分别是
//   chunk 0  6 / 8 / 8 / 8 / 8
//   中间     7 / 8 / 8 / 8 / 8
//   最后一个 7 / 8 / 8 / 8 / 7
// 最大 8 行 —— UB 的 A 相位就是按这个 8 定的。
constexpr int CONV1_FM_ROWS[CONV1_M_TILES] = {7, 15, 23, 31, 39};
constexpr int FM_SEG_ROWS_MAX = 8;

// ---------------------------------------------------------------------------
// conv2 的 M 子块 —— 3 块 x 6 行。不是可选项:整条 band 的 L0C 要
// align16(1008)*96 = 96,768 个 int32 = 387 KB，L0C 只有 256 KB。
// M_tile <= 65,536/96 = 682 个 M，Wo2 = 56 且 mStartPt 要 16 对齐 -> 行数必须
// 是偶数 -> 最多 12 行。取 6 行是为了配 TILE_K2 = 96：align16(336)*96 = 32,256，
// 把 L0A 槽填到 98%，mmad 数落到 3*6 = 18，正好是 M2*K2/32768 = 17.7 的下界。
// ---------------------------------------------------------------------------
constexpr int M2 = HB * WO2; // 1008
constexpr int CONV2_M_TILES = 3;
constexpr int CONV2_TILE_ROWS[CONV2_M_TILES] = {6, 6, 6};
constexpr int CONV2_TILE_ROW0[CONV2_M_TILES] = {0, 6, 12};
constexpr int CONV2_TILE_ROWS_MAX = 6;
constexpr int M2T_MAX = CONV2_TILE_ROWS_MAX * WO2; // 336



// ---------------------------------------------------------------------------
// 每条 mmad 后的 PipeBarrier<PIPE_M>。真机实测去掉后更快，保留开关是因为它是个
// 同步改动，CPU 仿真验不出来。
// ---------------------------------------------------------------------------
#ifndef FC2D_MBARRIER
#define FC2D_MBARRIER 0
#endif

// ---------------------------------------------------------------------------
// K tiling。C1 = 1，所以 CIN_BLOCKS 只能是 1。K1 = 288 = 9 个 C0 fractal，
// TILE_K1 的合法取值只有 32 / 96 / 288；取 32 是因为 img2col 的 load3d 条数
// = M 子块数 x (K/32)，只由 M 子块数决定，而 TILE_K1 越小一块能装的 M 越大。
// TILE_K2 = 96 的理由见 CONV2_TILE_ROWS 那段。
// ---------------------------------------------------------------------------
constexpr int CIN_BLOCKS = 1;
constexpr int STRIPS_PER_BLOCK = C1 / CIN_BLOCKS; // 1
constexpr int KBLK = K1 / CIN_BLOCKS;             // 288
constexpr int TILE_K1 = 32;
constexpr int TILE_K2 = 96;
constexpr int TILES_PER_BLOCK = KBLK / TILE_K1; // 9
constexpr int TILES1 = K1 / TILE_K1;            // 9
constexpr int TILES2 = K2 / TILE_K2;            // 6

constexpr int PLANE_IN = HI * WI; // 32,256 —— NCHW 里一个通道平面
constexpr int A_LAST = HO1 - MID_ROWS; // 251

// ---------------------------------------------------------------------------
// 5102 on-chip capacities. L1 is the CPU simulation's 512 KB, not the part's
// 1 MB (kernel_utils_mode_cpu.h:283 caps 3510||5102 at 1024*512); sizing to
// 512 KB keeps the UT and the board on the same geometry.
// ---------------------------------------------------------------------------
constexpr int L1_BYTES = 512 * 1024;
constexpr int L0A_BYTES = 64 * 1024;
constexpr int L0B_BYTES = 64 * 1024;
constexpr int L0C_BYTES = 256 * 1024;
constexpr int BT_BYTES = 4 * 1024;
constexpr int UB_BYTES = 253952;

constexpr int L0A_SLOT_BYTES = L0A_BYTES / 2; // 32,768, double buffered

constexpr int L0A1_BYTES = geom_detail::Ceil16(M1T_MAX) * TILE_K1 * (int)sizeof(FmT); // 896*32 = 28,672
constexpr int L0A2_BYTES = geom_detail::Ceil16(M2T_MAX) * TILE_K2 * (int)sizeof(FmT); // 336*96 = 32,256

// 整套权重常驻 L0B：一个 band 里 conv1 阶段装 w1、conv2 阶段装 w2，各一次。
// 两套加起来 73,728 B 装不下 64 KB，所以是换，不是并存。
constexpr int L0B1_BYTES = geom_detail::Ceil16(COUT1) * K1 * (int)sizeof(WtT); // 64*288 = 18,432
constexpr int L0B2_BYTES = geom_detail::Ceil16(COUT2) * K2 * (int)sizeof(WtT); // 96*576 = 55,296
constexpr int L0B_FULL_BYTES = L0B1_BYTES > L0B2_BYTES ? L0B1_BYTES : L0B2_BYTES;

constexpr int L0A_SLOT_ELEMS = L0A_SLOT_BYTES / (int)sizeof(FmT); // 32,768
constexpr int L0B_FULL_ELEMS = L0B_FULL_BYTES / (int)sizeof(WtT); // 55,296

// 一块共享 L0C：conv1 的 M 子块用它的前缀，conv2 用它的前缀，两者在时间上互不
// 重叠，由 fixFree / fixReady 守。
constexpr int L0C1_ELEMS = geom_detail::Ceil16(M1T_MAX) * COUT1; // 896*64 = 57,344
constexpr int L0C2_ELEMS = geom_detail::Ceil16(M2T_MAX) * COUT2; // 336*96 = 32,256
constexpr int L0C_SHARED_ELEMS = L0C1_ELEMS > L0C2_ELEMS ? L0C1_ELEMS : L0C2_ELEMS;
constexpr int L0C_USED_BYTES = L0C_SHARED_ELEMS * (int)sizeof(AccT); // 229,376

// BT（C2）偏置表，两个槽:槽 0 是 bias1、槽 1 是 bias2。两个卷积各在自己第一条
// mmad 之前从对应的槽把 bias 灌进 L0C。
constexpr int BT_SLOT_ELEMS = 512;

// ---------------------------------------------------------------------------
// L1 residents. 只有 bias1 进 L1（再由 MTE1 送进 BT 表）；bias2 是 fp16，直接
// 进 UB，不经过 L1。
//   fm   136.5 KB      mid  259.0 KB
//   w1    18.0 KB      w2    54.0 KB
//   s1     0.5 KB      s2     0.75 KB      b1  0.25 KB
//   total 469.0 KB of 512 KB
// ---------------------------------------------------------------------------
constexpr int FM_L1_ELEMS = XROWS * WI * CI; // 139,776 B
constexpr int MID_L1_ELEMS = M1 * COUT1;     // 265,216 B
constexpr int W1_L1_ELEMS = COUT1 * K1;      //  18,432 B
constexpr int W2_L1_ELEMS = COUT2 * K2;      //  55,296 B
constexpr int S1_L1_ELEMS = COUT1;           //     512 B (uint64 per channel)
constexpr int S2_L1_ELEMS = COUT2;           //     768 B
constexpr int B1_L1_ELEMS = COUT1;           //     256 B (int32)
constexpr int B2_L1_ELEMS = COUT2;           //     384 B (int32)

constexpr int FM_L1_ADDR = 0;
constexpr int MID_L1_ADDR = FM_L1_ADDR + FM_L1_ELEMS * (int)sizeof(FmT);
constexpr int W1_L1_ADDR = MID_L1_ADDR + MID_L1_ELEMS * (int)sizeof(MidT);
constexpr int W2_L1_ADDR = W1_L1_ADDR + W1_L1_ELEMS * (int)sizeof(WtT);
constexpr int S1_L1_ADDR = W2_L1_ADDR + W2_L1_ELEMS * (int)sizeof(WtT);
constexpr int S2_L1_ADDR = S1_L1_ADDR + S1_L1_ELEMS * (int)sizeof(ScaleT);
constexpr int B1_L1_ADDR = S2_L1_ADDR + S2_L1_ELEMS * (int)sizeof(ScaleT);
constexpr int B2_L1_ADDR = B1_L1_ADDR + B1_L1_ELEMS * (int)sizeof(Bias1T);
constexpr int L1_END_ADDR = B2_L1_ADDR + B2_L1_ELEMS * (int)sizeof(Bias2T); // 480,640

constexpr int L0A_S0_ADDR = 0;
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;
constexpr int L0C_ADDR = 0;
constexpr int BT_S0_ADDR = 0;
constexpr int BT_S1_ADDR = BT_S0_ADDR + BT_SLOT_ELEMS * (int)sizeof(Bias1T);

// ---------------------------------------------------------------------------
// UB 地址表。输出侧完全不碰 UB 了（conv2 的 bias 走 BT、relu 走 fixpipe、NCHW
// 由 fixpipe 的 COLUMN_MAJOR 直接写出），所以这里只剩输入量化这一条链:
//
//   QSRC  fp16 [CI, 段像素数]   57,344   GM 直接灌进来的 NCHW 一段
//   QNHWC fp16 [段像素数, CI]   57,344   转置结果
//   QI8   int8 [段像素数, CI]   28,672   量化结果，直接搬进 L1
//
// 转置是手写的 16x16 vnchwconv（见 impl 里的 TransNchw2Nhwc），不需要
// sharedTmpBuffer；前两块各垫 512 B 见下面的说明。
// ---------------------------------------------------------------------------
constexpr int QSEG_POS = FM_SEG_ROWS_MAX * WI; // 896，一段最多几个像素位置
// 转置的两个缓冲各垫 1536 B。TransDataTo5HD 的入参检查要的不是「实际写了多少
// 数据」，而是**地址表里每一项**都要有完整的 repeat 跨度:
//     repeatTimes * RepStride * 32 + 32  字节，从那一项自己的基址算起
// 目的侧 = 56*32*32 + 32 = 57,376，而 dstList[15] 的基址已经偏了
// (15*CI + 16)*2 = 992 B，所以缓冲至少要 992 + 57,376 = 58,368 B。
// 源侧 srcList[31] 偏 31*896*2 = 55,552 B，要 55,552 + 56*1*32 + 32 = 57,376 B。
// 少一个字节都会报 "Failed to check dstNLocal size in TransDataTo5HD"。
constexpr int TRANS_PAD_BYTES = 1536;
constexpr int UB_QSRC_ADDR = 0;
constexpr int UB_QSRC_BYTES = CI * QSEG_POS * (int)sizeof(XT) + TRANS_PAD_BYTES; // 58,880
constexpr int UB_QNHWC_ADDR = UB_QSRC_ADDR + UB_QSRC_BYTES;
constexpr int UB_QNHWC_BYTES = QSEG_POS * CI * (int)sizeof(XT) + TRANS_PAD_BYTES; // 58,880
constexpr int UB_QI8_ADDR = UB_QNHWC_ADDR + UB_QNHWC_BYTES;
constexpr int UB_QI8_BYTES = QSEG_POS * CI * (int)sizeof(FmT); // 28,672
constexpr int UB_END_ADDR = UB_QI8_ADDR + UB_QI8_BYTES;        // 146,432
// 地址表里最靠后的那一项也要够 —— 见上面 TRANS_PAD_BYTES 的推导。
static_assert(UB_QNHWC_BYTES >= (16 - 1) * CI * (int)sizeof(XT) + 16 * (int)sizeof(XT) +
                                   (QSEG_POS / 16) * (16 * CI * (int)sizeof(XT)) + 32,
              "QNHWC 垫得不够 —— TransDataTo5HD 会拒绝 dstList 里靠后的那几项");
static_assert(UB_QSRC_BYTES >= (CI - 1) * QSEG_POS * (int)sizeof(XT) + (QSEG_POS / 16) * 32 + 32,
              "QSRC 垫得不够 —— TransDataTo5HD 会拒绝 srcList 里靠后的那几项");

// ---------------------------------------------------------------------------
// 写死事件 ID（FC2D_FIXED_EVID = 1）。默认 0：真机上写死之后 CUBE 读 L0A 报多
// bit ECC，因为 AscendC 框架自己也会 AllocEventID，写死的号可能和它撞。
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
                              B1_L1_ELEMS * (int)sizeof(Bias1T) + B2_L1_ELEMS * (int)sizeof(Bias2T); // 480,640

// ---------------------------------------------------------------------------
// mac 拆半探针。0 = 正常；1 = conv1 跑两遍；2 = conv2 跑两遍。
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
constexpr int MID_FIX_DST_STRIDE = geom_detail::Ceil16(M1) * C0; // 132,608

// GM 侧的元素数，UT 用来对账。x 和 y 都是 NCHW。
constexpr int X_GM_ELEMS = CI * HI * WI;             // 1,032,192 half
constexpr int W1_GM_ELEMS = COUT1 * K1;             //    18,432 int8 (FRACTAL_Z)
constexpr int W2_GM_ELEMS = COUT2 * K2;             //    55,296 int8 (FRACTAL_Z)
constexpr int S1_GM_ELEMS = COUT1;                  //        64 uint64
constexpr int S2_GM_ELEMS = COUT2;                  //        96 uint64
constexpr int B1_GM_ELEMS = COUT1;                  //        64 int32
constexpr int B2_GM_ELEMS = COUT2;                  //        96 half
constexpr int QSCALE_GM_ELEMS = 1;                  //         1 float
constexpr int Y_GM_ELEMS = COUT2 * HO2 * WO2;       //   774,144 half

// ---------------------------------------------------------------------------
// 兜底检查。
// ---------------------------------------------------------------------------
static_assert(C0 == 32 / (int)sizeof(FmT), "C0 must be 32 bytes' worth of feature-map elements");
static_assert(CI % C0 == 0, "Cin must be a whole number of C0s");
static_assert(C1 == 1, "the quantised feature map must be a single NC1HWC0 strip -- LoadFmRows assumes it");
static_assert(COUT1 % C0 == 0, "the fused intermediate's Cin must be a whole number of C0s");

// ---- shape self-consistency ----
static_assert(HO1 == (HI + 2 * PAD - KH) / STRIDE1 + 1, "Ho1 disagrees with Hi/stride1/pad");
static_assert(WO1 == (WI + 2 * PAD - KW) / STRIDE1 + 1, "Wo1 disagrees with Wi/stride1/pad");
static_assert(HO2 == (HO1 + 2 * PAD - KH) / STRIDE2 + 1, "Ho2 disagrees with Ho1/stride2/pad");
static_assert(WO2 == (WO1 + 2 * PAD - KW) / STRIDE2 + 1, "Wo2 disagrees with Wo1/stride2/pad");

// ---- K tiling ----
static_assert(C1 % CIN_BLOCKS == 0 && K1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide C1 and K1");
static_assert(KBLK == STRIPS_PER_BLOCK * KH * KW * C0, "a cin block's K range must be its strips' K range");
static_assert(TILE_K1 % MMAD_K0 == 0 && TILE_K2 % MMAD_K0 == 0, "TILE_K must be a multiple of the int8 cube K0 = 32");
static_assert(KBLK % TILE_K1 == 0 && K2 % TILE_K2 == 0, "TILE_K must tile K exactly");

// ---- M tiling ----
// Wo1 = 112 = 7*16, so rows * WO1 is 16-aligned for ANY row count.
static_assert(WO1 % MMAD_M0 == 0, "Wo1 must be 16-aligned or conv1's M sub-blocks need even row counts");
static_assert(M1 % MMAD_M0 == 0 && M1T_MAX % MMAD_M0 == 0, "conv1's M must be 16-aligned");
static_assert(CONV1_M_TILES == 5, "下面三张排布表是按 5 个子块手写的");
static_assert(CONV1_TILE_ROWS[0] + CONV1_TILE_ROWS[1] + CONV1_TILE_ROWS[2] + CONV1_TILE_ROWS[3] +
                      CONV1_TILE_ROWS[4] == MID_ROWS,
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
static_assert(CONV1_FM_ROWS[0] == STRIDE1 * (CONV1_TILE_ROW0[0] + CONV1_TILE_ROWS[0] - 1) + KH &&
                  CONV1_FM_ROWS[1] == STRIDE1 * (CONV1_TILE_ROW0[1] + CONV1_TILE_ROWS[1] - 1) + KH &&
                  CONV1_FM_ROWS[2] == STRIDE1 * (CONV1_TILE_ROW0[2] + CONV1_TILE_ROWS[2] - 1) + KH &&
                  CONV1_FM_ROWS[3] == STRIDE1 * (CONV1_TILE_ROW0[3] + CONV1_TILE_ROWS[3] - 1) + KH &&
                  CONV1_FM_ROWS[4] == STRIDE1 * (CONV1_TILE_ROW0[4] + CONV1_TILE_ROWS[4] - 1) + KH,
              "CONV1_FM_ROWS 必须等于该子块最后一行 mid 所需要的 x 行数");
static_assert(CONV1_FM_ROWS[CONV1_M_TILES - 1] == XROWS, "最后一个子块必须用满整个 fm 窗口");
static_assert(CONV1_FM_ROWS[0] < CONV1_FM_ROWS[1] && CONV1_FM_ROWS[1] < CONV1_FM_ROWS[2] &&
                  CONV1_FM_ROWS[2] < CONV1_FM_ROWS[3] && CONV1_FM_ROWS[3] < CONV1_FM_ROWS[4],
              "分段灌是严格递增的");
static_assert(CONV1_FM_ROWS[0] - 1 >= 1 && CONV1_FM_ROWS[CONV1_M_TILES - 2] < XROWS - 1,
              "首段非空（连 chunk 0 的 padT1 一起算），且最后一段之前必须还有行没灌");
// 每一段的行数(含 chunk 0 少一行、最后一个 chunk 被 xRows 截断两种情形)都不能
// 超过 FM_SEG_ROWS_MAX —— UB 的 A 相位就是按它定的。
static_assert(CONV1_FM_ROWS[0] <= FM_SEG_ROWS_MAX && CONV1_FM_ROWS[1] - CONV1_FM_ROWS[0] <= FM_SEG_ROWS_MAX &&
                  CONV1_FM_ROWS[2] - CONV1_FM_ROWS[1] <= FM_SEG_ROWS_MAX &&
                  CONV1_FM_ROWS[3] - CONV1_FM_ROWS[2] <= FM_SEG_ROWS_MAX &&
                  CONV1_FM_ROWS[4] - CONV1_FM_ROWS[3] <= FM_SEG_ROWS_MAX,
              "有一段超过 FM_SEG_ROWS_MAX 行，UB 的 QSRC/QNHWC 会装不下");
// Transpose 的整除性：H*W*sizeof(T) 必须是 32 的倍数，实现里拿它当整数用。
static_assert(WI * (int)sizeof(XT) % 32 == 0,
              "转置按行整除:Wi*sizeof(fp16) 必须是 32 的倍数，否则任意行数的段都会被截");

static_assert(M2 % MMAD_M0 == 0, "M2 must be 16-aligned");
static_assert(CONV2_M_TILES == 3, "下面两张排布表是按 3 个子块手写的");
static_assert(CONV2_TILE_ROWS[0] + CONV2_TILE_ROWS[1] + CONV2_TILE_ROWS[2] == HB,
              "conv2 的 M 子块必须正好盖住 HB 行");
static_assert(CONV2_TILE_ROWS[0] % 2 == 0 && CONV2_TILE_ROWS[1] % 2 == 0 && CONV2_TILE_ROWS[2] % 2 == 0,
              "conv2 子块行数必须是偶数，否则 rows*56 不是 16 的倍数");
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
static_assert(MID_L1_ELEMS == MID_C1 * MID_ROWS * WO1 * C0, "the mid L1 buffer must be exactly MID_C1 NC1HWC0 strips");

// ---- on-chip capacities ----
static_assert(L0A1_BYTES <= L0A_SLOT_BYTES && L0A2_BYTES <= L0A_SLOT_BYTES, "an L0A tile does not fit a DBuff slot");
static_assert(L0A_SLOT_BYTES * 2 <= L0A_BYTES, "L0A DBuff exceeds the bank");
static_assert(L0B_FULL_BYTES <= L0B_BYTES, "整套权重放不进 L0B");
static_assert(L0C_USED_BYTES <= L0C_BYTES, "共享的 L0C 缓冲装不下最大的那个 M 子块");
static_assert(L0C1_ELEMS <= L0C_SHARED_ELEMS && L0C2_ELEMS <= L0C_SHARED_ELEMS,
              "两个卷积的子块都必须能放进共享 L0C 的前缀");
static_assert(L1_USED_BYTES <= L1_BYTES, "L1 residents exceed the bank");
static_assert(UB_END_ADDR <= UB_BYTES, "UB 装不下 —— 先看 A 相位的段行数和转置 tmp");
static_assert(COUT1 <= BT_SLOT_ELEMS, "bias1 放不进一个 BT 槽");
static_assert(BT_S1_ADDR + BT_SLOT_ELEMS * (int)sizeof(Bias1T) <= BT_BYTES, "BT 两个槽越界");
static_assert(COUT2 <= BT_SLOT_ELEMS, "bias2 放不进一个 BT 槽");

// ---- 手工管地址之后的兜底：不重叠、不越界、对齐 ----
static_assert(L1_END_ADDR == L1_USED_BYTES, "L1 地址表首尾相接，不能有洞也不能重叠");
static_assert(FM_L1_ADDR < MID_L1_ADDR && MID_L1_ADDR < W1_L1_ADDR && W1_L1_ADDR < W2_L1_ADDR &&
                  W2_L1_ADDR < S1_L1_ADDR && S1_L1_ADDR < S2_L1_ADDR && S2_L1_ADDR < B1_L1_ADDR &&
                  B1_L1_ADDR < B2_L1_ADDR,
              "L1 地址必须严格递增");
static_assert(B1_L1_ADDR % 32 == 0 && B2_L1_ADDR % 32 == 0, "bias 地址必须 32 对齐");
static_assert(FM_L1_ADDR % 512 == 0 && MID_L1_ADDR % 512 == 0 && W1_L1_ADDR % 512 == 0 && W2_L1_ADDR % 512 == 0 &&
                  S1_L1_ADDR % 512 == 0 && S2_L1_ADDR % 512 == 0,
              "L1 上的 int8 段和量化表都必须 512 对齐 —— fixpipe 的 L1->FB 取数要求");
static_assert(S1_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0 && S2_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0,
              "a requant table must be a whole number of 32 B DataCopy blocks");
static_assert(L0A_S1_ADDR + L0A_SLOT_BYTES <= L0A_BYTES, "L0A 两个槽越界");
static_assert(L0B_ADDR + L0B_FULL_BYTES <= L0B_BYTES, "L0B 越界");
static_assert(L0C_ADDR + L0C_USED_BYTES <= L0C_BYTES, "L0C 越界");
static_assert(UB_QSRC_ADDR % 512 == 0 && UB_QNHWC_ADDR % 512 == 0 && UB_QI8_ADDR % 512 == 0 &&
                  UB_END_ADDR % 512 == 0,
              "UB 的每个段都 512 对齐");

static_assert(EVID_L1FREE0 != EVID_L1FREE1, "MTE1_MTE2 事件重号");
static_assert(EVID_L1READY0 != EVID_L1READY0B && EVID_L1READY0 != EVID_L1READY1 && EVID_L1READY0B != EVID_L1READY1,
              "MTE2_MTE1 事件重号");
static_assert(EVID_L0BFREE != EVID_L0FREE1_A && EVID_L0BFREE != EVID_L0FREE1_B && EVID_L0FREE1_A != EVID_L0FREE1_B,
              "M_MTE1 事件重号");
static_assert(EVID_L0BREADY != EVID_L0READY1_A && EVID_L0BREADY != EVID_L0READY1_B &&
                  EVID_L0READY1_A != EVID_L0READY1_B,
              "MTE1_M 事件重号");
static_assert(EVID_L1FREE1 < EVID_MAX_PER_KIND && EVID_L1READY1 < EVID_MAX_PER_KIND &&
                  EVID_L0FREE1_B < EVID_MAX_PER_KIND && EVID_L0READY1_B < EVID_MAX_PER_KIND,
              "事件 ID 超出单类可用数");

// ---- the band schedule ----
static_assert(XROWS <= HI, "a chunk stages more input rows than the image has");
static_assert(MID_ROWS <= HO1, "a chunk stages more conv1 rows than conv1 produces");
static_assert(A_LAST >= 0 && A_LAST + MID_ROWS == HO1, "A_LAST must be the last legal window start");
// 最后一个 band 的窗口起点正好等于 A_LAST —— 所以 conv2 侧永远不需要下边界钳位，
// padB2 恒 0、mStartPt 恒 0。
static_assert(STRIDE2 * (HO2 - HB) - PAD == A_LAST, "conv2 的最后一个 band 必须正好贴着 conv1 输出的底边");
static_assert(NCHUNK * HB == HO2, "chunks must cover the output exactly");

} // namespace FusedConv2d

#endif // FUSED_CONV2D_GEOMETRY_H
