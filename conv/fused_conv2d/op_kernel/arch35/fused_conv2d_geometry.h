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
 * WHY INT8 -- what this file used to be, and what changed
 * -------------------------------------------------------------------------
 * This operator was fp16 in / fp32 accumulate / fp16 out. The 5102 (MC62CM12AA)
 * cube has NO floating-point accumulator: mad() on dav-510r2 exists only with an
 * int32 L0C destination. So the pipeline became
 *
 *     x int8 -> conv1 -> int32 L0C -> (fixpipe VREQ8 requant) -> int8 L1 'mid'
 *            -> conv2 -> int32 L0C -> (fixpipe VREQ8 requant) -> int8 GM y
 *
 * The single structural change is C0: on Ascend a C0 is always 32 BYTES, so
 * C0 = 32 / sizeof(T) goes 16 -> 32 when the feature map goes fp16 -> int8.
 * Almost everything else below is either unchanged or downstream of that.
 * Constants that changed carry their old value and the reason.
 *
 * -------------------------------------------------------------------------
 * THE JOINT CONSTRAINTS. Do not change one constant in isolation.
 * -------------------------------------------------------------------------
 *
 * (1) K granularity. The int8 cube's [DtypeMKN] entry in MC62CM12AA.ini is
 *     DT_INT8 = 16, 32, 16, i.e. M0 = 16, K0 = 32, N0 = 16. Every TILE_K must
 *     therefore be a multiple of 32. The fp16 kernel's TILE_K2 = 48 is a
 *     multiple of 16 but NOT of 32 and is illegal here -- this is the one
 *     constant that int8 forces us to re-derive rather than merely re-check.
 *
 * (2) The fusion-point layout identity. conv1's fixpipe writes 'mid' as NZ:
 *         off(m, n) = (n / C0) * align16(dst_M) * C0 + m * C0 + (n % C0)
 *     conv2's img2col reads 'mid' as a flat NC1HWC0 image:
 *         off(c1, ih, iw, c0) = c1 * (Hi * Wi) * C0 + (ih * Wi + iw) * C0 + c0
 *     These are the same bytes iff align16(M1) == MID_ROWS * WO1. Both sides
 *     carry the same C0, so the identity is dtype-independent -- it just needs
 *     M1 = MID_ROWS * WO1 to be 16-aligned, which is why HB must stay even.
 *     (Wo = 56 = 8*7, so 56*HB is a multiple of 16 exactly when HB is even.)
 *     If this is violated, channel strip 0 is right and every later strip is
 *     displaced: plausible-looking, entirely wrong numbers.
 *
 * (3) The L0A/L0B ping-pong. The fp16 kernel indexed the L0A/L0B double buffer
 *     with the K-tile index (l0a.get(g) in conv1, l0a.get(t) in conv2) while
 *     the DEvent guarding it alternates on its own internal counter. That only
 *     stays in step across chunks when TILES1 + TILES2 is even -- true by luck
 *     for 18 + 12 = 30, false for the int8 18 + 9 = 27. fused_conv2d_impl.h now
 *     indexes the buffer with a running counter that advances once per
 *     l0Free1.wait(), so buffer index == wait counter parity BY CONSTRUCTION and
 *     no parity constraint on TILES1/TILES2 remains. See the comment on
 *     `l0Slot` there. Do not reintroduce l0a.get(tileIndex).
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
// dtypes of the pipeline. Additive: the fp16 header had no aliases and the impl
// spelled `half` / `float` inline. Naming them here makes the dtype of every
// buffer checkable at the allocation site and a future dtype change one edit.
// ---------------------------------------------------------------------------
using FmT = int8_t;     // feature map in L1/L0A                     (was half)
using WtT = int8_t;     // weights in L1/L0B                         (was half)
using AccT = int32_t;   // L0C accumulator -- 5102 has no fp accumulator (was float)
using MidT = int8_t;    // the fused intermediate in L1              (was half)
using BiasT = int32_t;  // bias, delivered through the BT (C2) table (was float)
using ScaleT = uint64_t; // packed per-channel requant table entry    (new)
// CHANGED int8_t -> half：最终输出改成 fp16，和 baseline 的 conv1/conv2 同口径。
// conv2 的 fixpipe 因此从 VREQ8（int32 -> 8bit 重量化）换成 VDEQF16（int32 -> half
// 逐通道反量化）。中间量 mid 仍是 int8 —— 那是融合省下 GM 往返的前提，而且换成
// fp16 会让 conv2 的 mmad 从 int8 变 fp16、K fractal 32 掉到 16、mac 直接翻倍。
using OutT = half;      // GM output, dequantised to fp16             (was int8_t)

// ---------------------------------------------------------------------------
// C0 -- CHANGED 16 -> 32.
//   C0 = 32 bytes / sizeof(elem) = 32 / 1 = 32.
// This is the only first-principles change; everything else below either
// follows from it or is unchanged.
// ---------------------------------------------------------------------------
constexpr int C0 = 32;

// conv1: x[1, 64, 288, 112] int8, 3x3, stride 2, pad 1  ->  [1, 64, 144, 56]
constexpr int CI = 64;     // unchanged
constexpr int HI = 288;    // unchanged
constexpr int WI = 112;    // unchanged
// C1 -- CHANGED 4 -> 2.  C1 = CI / C0 = 64 / 32 = 2. This is the trap that
// ripples; see STRIPS_PER_BLOCK.
constexpr int C1 = CI / C0;
constexpr int COUT1 = 64;  // unchanged
constexpr int STRIDE1 = 2; // unchanged
constexpr int HO1 = 144;   // unchanged: (288 + 2*1 - 3) / 2 + 1 = 144
constexpr int WO1 = 56;    // unchanged: (112 + 2*1 - 3) / 2 + 1 = 56

// conv2: mid[1, 64, 144, 56] int8, 3x3, stride 1, pad 1  ->  y[1, 64, 144, 56]
constexpr int COUT2 = 64;  // unchanged
constexpr int STRIDE2 = 1; // unchanged (was implicit in the fp16 header)
constexpr int HO2 = 144;   // unchanged
constexpr int WO2 = 56;    // unchanged

// Additive: the fp16 impl hard-coded the literals 3, 3, 1 at every call site.
constexpr int KH = 3;
constexpr int KW = 3;
constexpr int PAD = 1;

// mid's own C1 -- additive, but load-bearing for constraint (2): conv2's L1
// feature map has MID_C1 = COUT1 / C0 = 2 strips (was 4).
constexpr int MID_C1 = COUT1 / C0;

// K1 / K2 -- value UNCHANGED at 576, but for a different reason.
//   fp16: C1 * kh * kw * C0 = 4 * 3 * 3 * 16 = 576
//   int8: C1 * kh * kw * C0 = 2 * 3 * 3 * 32 = 576
// K counts *elements*, and C1 * C0 == Cin either way, so K = Cin * kh * kw is
// dtype-invariant. What changes is the K-ORDER granularity: the (c1, kh, kw, c0)
// walk now has 2 outer strips of 288 instead of 4 of 144, so an fp16-era weight
// blob is NOT reinterpretable as an int8 one.
constexpr int K1 = C1 * KH * KW * C0;     // 576, ordered (c1, kh, kw, c0)
constexpr int K2 = MID_C1 * KH * KW * C0; // 576

// ---------------------------------------------------------------------------
// Band schedule -- ALL UNCHANGED. HB drives everything: it fixes how many conv1
// rows must be resident (MID_ROWS = HB + 2, the 3x3 halo) and hence how many
// input rows must be staged (XROWS). HB is bounded by L0C, and L0C holds int32
// here where it held fp32 before -- 4 bytes either way, so the bound is
// identical:
//   (align16(M1) + align16(M2)) * COUT * 4 <= 262144
//   ((HB+2)*56 + HB*56) * 64 * 4 = 14336 * (2*HB + 2) <= 262144  =>  HB <= 8
// HB must be even (constraint 2) and should divide HO2 = 144, so HB in {6, 8};
// HB = 6 gives 24 chunks = 3 per core at blockDim 8, exactly covered.
// (int8 frees a lot of L1 -- 220 KB used of 512 instead of 439 KB -- but L1 was
// never the binding constraint for HB, L0C was, so the extra room buys nothing.)
// ---------------------------------------------------------------------------
constexpr int HB = 18;                              // CHANGED 6 -> 18：一核一个 band
constexpr int NCHUNK = HO2 / HB;                    // 8  (was 24)
constexpr int MID_ROWS = HB + 2;                    // 20 (was 8)  —— halo 仍是 +2，但只付 8 次
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + 3; // 41 (was 17)

constexpr int M1 = MID_ROWS * WO1; // 1120。整块 mid 的 M —— 只用于 L1 尺寸和 fixpipe 的 dstStride，
                                   // conv1 的 mmad 用的是下面的子块 M。16 对齐。

// ---------------------------------------------------------------------------
// conv1 的 M 子块。
//
// conv1 的输出行彼此独立：mid 的第 m 行只依赖 x 的 [2m-1, 2m+1]，和 mid 的其它行
// 无关。所以把 conv1 的产出沿 M 切开、分几次 mmad 出来，块与块之间**不需要任何
// 重算** —— 它们精确拼出连续的 mid。这就是"halo 按核付而不是按 band 付"的地基：
// conv1 分块产出，conv2 只在一整段连续 mid 的两端各付一行 halo。
//
// 每个子块自己从 L0C 偏移 0 起算（各带一次 bias 初始化），只有 fixpipe 的**目标**
// 带偏移，落进 mid 的对应行区间。dstStride 按整块 mid 的 M1 算，所以拼出来的 NZ
// 和一次整块写完全一致。AscendC 的 Fixpipe 走 dst.GetPhyAddr()，偏移是认的
// （kernel_operator_fixpipe_intf_impl.h:114）；设计文档里"切片被忽略、整块清零"
// 那条说的是 easyasc 仿真器，不是这条路径。实测 mismatches = 0。
//
// 子块高度的上限由 L0A 定：Ceil16(M1T) * TILE_K1 <= 32,768，TILE_K1 = 64 时
// M1T <= 512，即 <= 9.1 行；子块行数还必须是偶数（否则 rows*56 不是 16 的倍数）。
// 于是上限取 8 行。MID_ROWS = 20 不是 8 的倍数，所以**末块允许短**：20 = 8 + 8 + 4。
// 均匀切成 5 个 4 行的块也合法，但那样每块只用掉 L0A 的 44%，反而更慢。
// ---------------------------------------------------------------------------
constexpr int MID_TILE_ROWS_MAX = 8;
constexpr int CONV1_M_TILES = (MID_ROWS + MID_TILE_ROWS_MAX - 1) / MID_TILE_ROWS_MAX; // 3
constexpr int M1T_MAX = MID_TILE_ROWS_MAX * WO1;                                      // 448，16 对齐

// ---------------------------------------------------------------------------
// conv1 的 M 子块排布 —— CHANGED 8/8/4 -> 4/8/8。
//
// 首块故意做小。探针（FC2D_PROBE）测出 43% 的核内时间既不属于 conv1 也不属于
// conv2，其中 mte2 有 98% 是固定的：`l1Ready1.wait()` 卡在所有计算前面，要等整个
// 294 KB 的 fm 落 L1，而 chunksPerCore = 1 意味着没有别的 band 的计算能盖住它。
//
// 但 conv1 的第一个子块并不需要整块 fm。子块覆盖 mid 行 [r0, r0+n) 时，最后一行
// mid 读 x 的 2(r0+n-1) .. 2(r0+n-1)+2 行，所以只需要 2(r0+n-1)+3 行 fm：
//
//     首块 8 行 -> 需要 17 行 fm（41 行的 41%）
//     首块 4 行 -> 需要  9 行 fm（41 行的 22%）   <- 选这个
//
// 子块总数和 mmad 条数都不变（3 x TILES1 = 27），M1T_MAX 仍是 8 行，所以 L0A /
// L0C 的静态尺寸一个都不动 —— 只有首块用掉的 L0A 少一半，那部分本来就是空的。
// 行数必须是偶数，否则 rows * WO1 不是 16 的倍数。
// ---------------------------------------------------------------------------
constexpr int CONV1_TILE_ROWS[CONV1_M_TILES] = {4, 8, 8};
// 每个子块在 mid 里的起始行（CONV1_TILE_ROWS 的前缀和）。
constexpr int CONV1_TILE_ROW0[CONV1_M_TILES] = {0, 4, 12};
// 跑完第 ct 个子块所需要的 fm 行数 = 2 * (row0 + rows - 1) + 3。
constexpr int CONV1_FM_ROWS[CONV1_M_TILES] = {9, 25, 41};

// ---------------------------------------------------------------------------
// conv2 的 M 分块 —— 默认关。
//
// 打开后 conv2 的 M 从「一次 18 行」变成「8 行 + 10 行」，前半块算完就能开始往 GM
// 写，盖住收尾那 0.9 us 的 fixpipe。代价是每条 mmad 的 M 深度从 63 个 M fractal
// 降到 28/35 个，而 v1 -> v2 的实测说明**喂饱 cube 的是 M 深度**（M 从 336 涨到
// 1008 时 mac 效率从 7.70 升到 8.71 M/us）。所以这一项有回归风险，单独开关、单独
// 测，不要和 fm 分段灌混在一起看。
//
// 8 和 10 都是偶数，rows * WO2 = 448 / 560，都 16 对齐。
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 每条 mmad 后面那次 PipeBarrier<PIPE_M> —— 默认保留（= 现状）。
//
// 它是从最初的 fp16 版本（33e54ea4）继承下来的，没有留下任何理由。逐条核过它可能
// 守的依赖，每一条都已经有事件在守：
//
//   连续 mmad 累加进同一块 L0C  -> cube 硬件原生支持，K 循环的标准写法不加 barrier
//   L0A 槽回收                  -> l0Free1 (PIPE_M -> PIPE_MTE1)
//   mmad 完 -> fixpipe 读 L0C   -> fixReady (PIPE_M -> PIPE_FIX)
//   fixpipe 完 -> MMAD_BIAS 覆盖 -> fixFree  (PIPE_FIX -> PIPE_M)
//   conv1 完 -> L0B 换 w2       -> l0bFree  (PIPE_M -> PIPE_MTE1)
//
// 账：45 条 mmad，实测超出 baseline 1.50 us，摊下来每条 43 cycle —— 一次 cube 流水
// 排空的量级。而且它还挡住了 mmad i 与 img2col i+1 的重叠。
//
// 真机实测（5102，2026-08-29）：去掉后精度不变，mac 9.046 -> 8.211（省 0.835 us =
// 每条 mmad 23.8 cycle），total 15.76 -> 14.84。cube 效率从慢 15.0% 变成慢 4.4%，
// 上面那张依赖表成立。默认因此翻成 0。开关保留：少一条 barrier 是竞态，真机跑对
// 一次不等于永远对，如果哪天出现间歇性错数，第一件事就是把它翻回 1。
//
// CPU 仿真对这个开关永远是盲的 —— 功能模型不建模流水时序，barrier 有没有它都算
// 出同样的数。UT 的 mismatches=0 在这里是必然，不是证据。
// ---------------------------------------------------------------------------
#ifndef FC2D_MBARRIER
#define FC2D_MBARRIER 0
#endif

#ifndef FC2D_CONV2_MSPLIT
#define FC2D_CONV2_MSPLIT 0
#endif
constexpr int M2 = HB * WO2;       // 1008 (was 336)。conv2 一次做完整条 band。16 对齐。
constexpr int CONV2_M_TILES = FC2D_CONV2_MSPLIT ? 2 : 1;
constexpr int CONV2_TILE_ROWS[2] = {FC2D_CONV2_MSPLIT ? 8 : HB, FC2D_CONV2_MSPLIT ? 10 : 0};
constexpr int CONV2_TILE_ROW0[2] = {0, 8};
constexpr int CONV2_TILE_ROWS_MAX = FC2D_CONV2_MSPLIT ? 10 : HB;
constexpr int M2T_MAX = CONV2_TILE_ROWS_MAX * WO2;  // 560 或 1008，都 16 对齐

// ---------------------------------------------------------------------------
// Cin blocking -- CHANGED 2 -> 1, i.e. the split is REMOVED. Both NC1HWC0
// strips of the feature-map band are staged before any K tile runs.
//
// Why it went away. The split existed so that conv1's K could be walked in
// halves with only half the input channels resident, the intent being that the
// GM->L1 fill of block 1 would overlap the MTE1+MMAD of block 0. It never did:
// blocks 0 and 1 share ONE SEvent pair (l1Free1 / l1Ready1) in
// fused_conv2d_impl.h, so block 1's DMA waits for block 0's whole tile loop and
// block 0's compute waits for block 0's DMA. Two blocks, strictly serial --
// the same bytes as one block, plus an extra sync round trip.
//
// What removing it buys. With CIN_BLOCKS = 2, KBLK = 288 and the only legal
// TILE_K1 is 32 (see below), which forces TILES1 = 18. With CIN_BLOCKS = 1,
// KBLK = K1 = 576 and TILE_K1 = 64 becomes legal, halving conv1's inner loop to
// TILES1 = 9. That halves the per-tile scalar address arithmetic, the L0B
// reloads and the mmad issues -- measured on 5102 hardware, `scalar` was the
// single largest line item in the fused kernel's profile (5.219 us of 22.73,
// against 0.980 us for the two convolutions run separately).
//
// What it costs. Nothing in bytes: the same 121,856 B of feature map crosses
// GM->L1 either way, and it was already fully exposed. The one thing given up
// is the PLACE to put a real 2-deep AL1 ping-pong later. If that is ever
// implemented, it should NOT come back as a K-axis split -- it should be a
// second `fm` buffer with its own event pair, which is what actually overlaps
// and which L1 has room for (220.5 KB used of 512 KB).
//
// STRIPS_PER_BLOCK is now 2, so the s-loop in fused_conv2d_impl.h issues both
// 1904 x 32 Nd2Nz calls back to back. `strip = blk * STRIPS_PER_BLOCK + s`
// degenerates to `strip = s`, landing at fm[0] and fm[60,928]; the buffer is
// XROWS*WI*CI = 121,856 elements, an exact fit for the two.
//
// The identity KBLK == STRIPS_PER_BLOCK * KH * KW * C0 still holds
// (2 * 3 * 3 * 32 = 576) and is static_assert'ed below. What no longer holds is
// "block blk touches exactly the strip it just staged" -- with one block that
// statement is vacuous, and a K tile is now free to straddle the c1 seam at
// K = 288. That is safe, and for the same reason conv2's TILE_K2 tiles have
// always been allowed to straddle it: L12L0A_IMG2COL issues one load3d per C0
// fractal, each with its own kStartPt, and the hardware derives the strip from
// kStartPt against the whole `fm` tensor. Both strips are resident before the
// first tile runs, which is precisely what the removal of the split guarantees.
// ---------------------------------------------------------------------------
constexpr int CIN_BLOCKS = 1;
constexpr int STRIPS_PER_BLOCK = C1 / CIN_BLOCKS; // 2  (was 1 at CIN_BLOCKS=2)
constexpr int KBLK = K1 / CIN_BLOCKS;             // 576 (was 288)

// ---------------------------------------------------------------------------
// TILE_K1 -- CHANGED 32 -> 64, unlocked by CIN_BLOCKS going 2 -> 1.
//
// Legal values must (a) be a multiple of K0 = 32, (b) divide KBLK, and (c) fit
// the 32,768 B L0A slot as align16(M1) * TILE_K1 = 448 * TILE_K1.
//
// At the old KBLK = 288 the divisors that are multiples of 32 were {32, 96,
// 288}, and 448*96 = 43,008 already overflows the slot -- 32 was the only
// option, which is why the previous revision called it "forced" rather than
// chosen. At KBLK = 576 the candidates become {32, 64, 96, 192, 288, 576}
// intersected with TILE_K1 <= 32768/448 = 73:
//     TILE_K1 = 32 -> TILES1 = 18, L0A 448*32 = 14,336 B
//     TILE_K1 = 64 -> TILES1 =  9, L0A 448*64 = 28,672 B   <- chosen
// 64 halves conv1's inner-loop trip count. The mmad arithmetic is IDENTICAL:
// the accumulator is int32 and exact (576 * 127 * 127 = 9.29e6 << 2^31), so
// regrouping the K sum cannot change a single output bit. That is what makes
// this change verifiable against the golden without a device.
//
// What halves and what does not:
//   * L0B loads (L0NZ2NZ):        18 -> 9   per chunk
//   * mmad issues + PipeBarrier:  18 -> 9   per chunk
//   * l0Free1/l0Ready1 round trips: 18 -> 9 per chunk
//   * img2col load3d calls:       18 -> 18  UNCHANGED. L12L0A_IMG2COL issues
//     one load3d per C0 fractal, so a 64-wide tile issues two where a 32-wide
//     tile issued one. Same MTE1 bytes, same instruction count on the A side.
// So this is a scalar / issue-rate optimisation, not a bandwidth one -- which
// is what the hardware profile asked for.
//
// Tile 4 spans K = [256, 320) and crosses the c1 seam at 288. Safe: see the
// Cin-blocking comment above.
// ---------------------------------------------------------------------------
constexpr int TILE_K1 = 64;

// ---------------------------------------------------------------------------
// TILE_K2 -- CHANGED 48 -> 64.
//
// 48 is ILLEGAL for int8: 48 % K0(32) != 0. Legal candidates are the multiples
// of 32 that divide K2 = 576 and fit L0A (M2 * TILE_K2 <= 32,768 => <= 97):
//     TILE_K2 = 32 -> TILES2 = 18, L0A 336*32 = 10,752 B
//     TILE_K2 = 64 -> TILES2 =  9, L0A 336*64 = 21,504 B   <- chosen
//     TILE_K2 = 96 -> TILES2 =  6, L0A 336*96 = 32,256 B
// CHANGED 96 -> 32 —— 被 M2 逼的，不是选的。conv2 现在一次做整条 band 的
// M2 = 1008 行，L0A 的约束 Ceil16(M2) * TILE_K2 <= 32,768 给出 TILE_K2 <= 32.5，
// 所以只剩 32。TILES2 从 6 变 18，但 conv2 的 M 块数从 24（每 band 一块）变成 8，
// 乘起来 8 x 18 = 144，和改之前的 24 x 6 = 144 一样 —— L0A 是定值，内层次数守恒。
// 这个方案换来的不是内层次数，是 conv1 的算术量（-17%）、x 的读取量（-20%）
// 和 band 级开销（24 -> 8）。
//
// 历史注记：96 was already listed as legal and fitting above; 64 was
// picked for slot headroom, but headroom is not what this kernel is short of.
// 96 takes TILES2 from 9 to 6, which is another 33% off conv2's inner-loop
// scalar work, L0B reloads and mmad issues, for 512 B of remaining slack in the
// 32,768 B L0A slot. As with TILE_K1, the int32 accumulator makes the result
// bit-identical, so the change is verifiable against the golden.
// (The old note read: "64 halves the L0 reload count versus 32 while leaving
// 11 KB of slot headroom." That headroom is now spent, deliberately.)
//
// One thing 64 does that 48 did not: 288 (the c1 stride in K-order) is not a
// multiple of 64, so tile t = 4 spans K = [256, 320) and CROSSES the c1
// boundary at 288. That is harmless here because L12L0A_IMG2COL issues one
// load3d per C0 fractal with its own kStartPt (32 then 288 for that tile), and
// the matching L0B columns are contiguous in the NZ weight buffer either way --
// the mmad only sums over K, it does not care where the c1 seam falls.
//
// The other thing 64 does is make TILES1 + TILES2 = 27 ODD. On the fp16 kernel
// that would have desynchronised the L0A/L0B ping-pong from chunk 1 onwards;
// see constraint (3) in the file header for why it no longer can.
// ---------------------------------------------------------------------------
constexpr int TILE_K2 = 32;

constexpr int TILES_PER_BLOCK = KBLK / TILE_K1; // 9  (576/64; was 288/32, same value)
constexpr int TILES1 = K1 / TILE_K1;            // 9   (was 18: 576/32)
constexpr int TILES2 = K2 / TILE_K2;            // 18  (576/32；曾是 6，被 M2 逼回来的)

// PLANE_IN -- value unchanged at 32,256. It is a ROW count in the
// [C1*HI*WI, C0] GM layout, not a byte count, so it does not scale with C0.
// The impl multiplies it by C0 at the use site: x[(WI*b + strip*PLANE_IN)*C0].
// That expression is now 32x the strip index, not 16x -- correct, because the
// GM buffer is 2 strips of 32 wide, not 4 of 16.
constexpr int PLANE_IN = HI * WI; // 32256, one C1 plane of the NC1HWC0 input

// Highest conv1 output row a chunk may start staging from: beyond this the
// window would run past the bottom of the conv1 image. Unchanged -- purely a
// row bound on the conv1 image.
constexpr int A_LAST = HO1 - MID_ROWS; // 136

// ---------------------------------------------------------------------------
// Buffer sizing -- additive. These were magic numbers in the fp16 impl
// (`l0a.Init(128 * 128)` etc.); naming them lets the static_asserts below
// actually check what the kernel allocates.
//
// CPU-model caps, shared 3510||5102 branch of kernel_utils_mode_cpu.h:
//   L1 512 KB, L0A 64 KB, L0B 64 KB, L0C 256 KB, BT 4 KB, UB 256 KB.
// ---------------------------------------------------------------------------
constexpr int L1_BYTES = 512 * 1024;
constexpr int L0A_BYTES = 64 * 1024;
constexpr int L0B_BYTES = 64 * 1024;
constexpr int L0C_BYTES = 256 * 1024;
constexpr int BT_BYTES = 4 * 1024;

// L0A/L0B are DBuff (two slots each), so a slot is half the bank.
constexpr int L0A_SLOT_BYTES = L0A_BYTES / 2; // 32,768
// L0A 仍是 DBuff（两个槽）；L0B 不再是。

// L0A holds align16(M) * TILE_K elements of 1 byte (img2col writes
// nChunk = TILE_K/C0 fractals of align16(mExt)*C0).
constexpr int L0A1_BYTES = geom_detail::Ceil16(M1T_MAX) * TILE_K1 * (int)sizeof(FmT); // 448*64 = 28,672
constexpr int L0A2_BYTES = geom_detail::Ceil16(M2T_MAX) * TILE_K2 * (int)sizeof(FmT); // 1008*32 = 32,256
// L0B holds align16(Cout) * TILE_K elements of 1 byte.
// ---------------------------------------------------------------------------
// L0B 现在常驻整套权重，不再按 K tile 重装 -- CHANGED.
//
// int8 下一套 filter 是 Ceil16(Cout) * K = 64 * 576 = 36,864 B。真芯片的 L0B 是
// 65,536 B（platform_config: l0_b_size = 65536），单缓冲装得下一整套；开深度 2 的
// ping-pong 之后槽只有 32,768 B，装不下，所以以前**每个 K tile 都要重装一次**：
//     conv1 3 个 M 子块 x 9 个 K tile + conv2 18 个 K tile = 45 次 / band
//     改后 conv1 1 次 + conv2 1 次                        =  2 次 / band
// 每张图 360 次变 16 次。搬运的字节数一分没少，少掉的是 344 条 load2d 指令、
// 它们的地址运算和配套的事件往返 —— 5102 实测里 scalar 是单项最大回退
// （+2.887 us，占总时间 21%），这一刀正是冲它去的。
//
// 能这么做是"按核分 band"那次改动白送的：以前 conv1 / conv2 在每个 band 里交替，
// 两套权重 73,728 B 塞不进 65,536 B 的 L0B；现在两者是前后两个阶段，同一时刻只
// 需要一套。
//
// 不给 L0B 做 ping-pong 的代价是权重装载不能和 mmad 重叠 —— 但一个 band 只发生
// 两次，可以忽略。L0A 仍然是 DBuff，因为 fmap tile 每个 K tile 都在变。
// ---------------------------------------------------------------------------
constexpr int L0B1_BYTES = geom_detail::Ceil16(COUT1) * K1 * (int)sizeof(WtT); // 64*576 = 36,864（整套 w1）
constexpr int L0B2_BYTES = geom_detail::Ceil16(COUT2) * K2 * (int)sizeof(WtT); // 64*576 = 36,864（整套 w2）
// 两个阶段共用同一块，按大的那套分配。
constexpr int L0B_FULL_BYTES = L0B1_BYTES > L0B2_BYTES ? L0B1_BYTES : L0B2_BYTES;
// Slot sizes to pass to DBuff::Init (in ELEMENTS, which for int8 == bytes).
// The fp16 kernel passed 128*128 = 16,384 half = 32,768 B; the same 32,768 B
// slot is 32,768 int8 elements.
constexpr int L0A_SLOT_ELEMS = L0A_SLOT_BYTES / (int)sizeof(FmT); // 32,768
constexpr int L0B_FULL_ELEMS = L0B_FULL_BYTES / (int)sizeof(WtT); // 36,864

// L0C: two live tiles, int32. Unchanged from fp16 because fp32 and int32 are
// both 4 bytes -- this is why the whole band schedule survives untouched.
constexpr int L0C1_ELEMS = geom_detail::Ceil16(M1T_MAX) * COUT1; // 28,672 -> 114,688 B（最大的一个 M 子块）
constexpr int L0C2_ELEMS = geom_detail::Ceil16(M2T_MAX) * COUT2; // 64,512 -> 258,048 B

// L0C 现在是**一块共享缓冲**，不是两块。conv1 的子块和 conv2 前后脚用同一块地址：
// 28,672 + 64,512 = 93,184 个 int32 = 364 KB 装不下 256 KB 的 L0C，但两者在时间上
// 互不重叠 —— conv1 的最后一个子块 fixpipe 出去之后 conv2 才开始写。按大的那个
// （conv2）分配，conv1 用它的前缀。这也是 conv1 和 conv2 拆成两个阶段之后白拿的
// 好处：以前两个累加器必须并存，把 HB 卡在 8 以内。
constexpr int L0C_SHARED_ELEMS = L0C2_ELEMS > L0C1_ELEMS ? L0C2_ELEMS : L0C1_ELEMS;
constexpr int L0C_USED_BYTES = L0C_SHARED_ELEMS * (int)sizeof(AccT); // 258,048

// BT: DBuff of 512 int32 -> 2,048 B per slot, 4,096 B total. Exactly the cap.
// Unchanged from fp16 (512 float). Only COUT entries of each slot are used.
constexpr int BT_SLOT_ELEMS = 512;

// ---------------------------------------------------------------------------
// L1 residents, in ELEMENTS (== bytes for the int8 ones). Allocation order in
// fused_conv2d_impl.h is fm, mid, w1, w2, s1, s2, b1, b2 -- the two uint64
// scale tables sit on a 512 B boundary that way (121856+28672+36864+36864 =
// 224,256, and 224,256 % 512 == 0), which keeps the fixpipe's L1->FB fetch of
// the deq table comfortably aligned.
// ---------------------------------------------------------------------------
constexpr int FM_L1_ELEMS = XROWS * WI * CI; // 121,856 B  (was 243,712 as fp16)
constexpr int MID_L1_ELEMS = M1 * COUT1;     //  28,672 B  (was  57,344)
constexpr int W1_L1_ELEMS = COUT1 * K1;      //  36,864 B  (was  73,728)
constexpr int W2_L1_ELEMS = COUT2 * K2;      //  36,864 B  (was  73,728)
constexpr int S1_L1_ELEMS = COUT1;           //     512 B  (new: uint64 per channel)
constexpr int S2_L1_ELEMS = COUT2;           //     512 B  (new)
constexpr int B1_L1_ELEMS = COUT1;           //     256 B  (int32, same as fp32)
constexpr int B2_L1_ELEMS = COUT2;           //     256 B
// ---------------------------------------------------------------------------
// L1 上的编译期偏移 —— 参考 conv2d_v2 的做法（conv2d_v2_c04_impl.h:161 一次
// InitBuffer 开 aL1SpaceSize + bL1SpaceSize 一整块，再按偏移切）。
//
// 改之前每个逻辑缓冲各调一次 TPipe::InitBuffer，L1 上就是 8 次；加上 L0A/BT 的
// DBuff 各 2 次、L0B、L0C，一共 14 次运行时分配。改之后按 dtype 分三组，每组一次
// InitBuffer，组内用下面这些 constexpr 偏移切开 —— LocalTensor 的 operator[] 是
// 纯指针运算，编译期就折叠掉了。
//
// 对齐：三个 int8 段的尺寸都是 512 的整数倍（293,888 / 71,680 / 36,864），所以每
// 个偏移天然 512 对齐，重量化表的 L1->FB 取数不受影响。下面有 static_assert 兜底。
// ---------------------------------------------------------------------------
constexpr int FM_L1_OFF = 0;
constexpr int MID_L1_OFF = FM_L1_OFF + FM_L1_ELEMS;
constexpr int W1_L1_OFF = MID_L1_OFF + MID_L1_ELEMS;
constexpr int W2_L1_OFF = W1_L1_OFF + W1_L1_ELEMS;
constexpr int L1_I8_ELEMS = W2_L1_OFF + W2_L1_ELEMS;   // 439,296 B

constexpr int S1_L1_OFF = 0;
constexpr int S2_L1_OFF = S1_L1_OFF + S1_L1_ELEMS;
constexpr int L1_U64_ELEMS = S2_L1_OFF + S2_L1_ELEMS;  // 128 elem = 1,024 B

constexpr int B1_L1_OFF = 0;
constexpr int B2_L1_OFF = B1_L1_OFF + B1_L1_ELEMS;
constexpr int L1_I32_ELEMS = B2_L1_OFF + B2_L1_ELEMS;  // 128 elem = 512 B

// ---------------------------------------------------------------------------
// 各缓冲在自己那块 bank 里的**字节地址** —— 直接构造 LocalTensor 用。
//
// 从这一版起不再走 TPipe::InitBuffer：kernel_tensor.h:189 的
// LocalTensor<T>(TPosition, byteAddr, elems) 直接构出描述符，运行时零开销。
// 产线的 conv2d_v2 就是这么干的。代价是地址归我们管，所以下面有整套
// static_assert 兜「不重叠、不越界、对齐」—— 比运行时分配器查得更早。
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

constexpr int L0A_S0_ADDR = 0;                       // L0A 两个槽
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;                          // 整套权重常驻
constexpr int BT_S0_ADDR = 0;                        // BT 两个槽（b1 / b2）
constexpr int BT_S1_ADDR = BT_S0_ADDR + BT_SLOT_ELEMS * (int)sizeof(BiasT);
constexpr int L0C_ADDR = 0;

// ---------------------------------------------------------------------------
// 硬件事件 ID 分配表 —— 不再调 AllocEventID，ID 在这里写死。
//
// **同一类硬件事件里不得重号，这是这个改动的全部正确性依据。** 跨类无所谓：
// M_MTE1 的 0 号和 MTE1_M 的 0 号是两个不同的硬件 flag。
//
//   MTE1_MTE2 : l1Free0=0   l1Free1=1
//   MTE2_MTE1 : l1Ready0=0  l1Ready0b=1  l1Ready1=2
//   M_MTE1    : l0Free0=0   l0bFree=1    l0Free1={2,3}
//   MTE1_M    : l0Ready0=0  l0bReady=1   l0Ready1={2,3}
//   FIX_M     : fixFree=0
//   M_FIX     : fixReady=0
//   MTE1_FIX  : midFree=0
//   FIX_MTE1  : midReady=0
//
// 单类最多用到 4 个（M_MTE1 / MTE1_M 的 0..3）。改之前 AllocEventID 在 M_MTE1
// 上一度分出过 5 个且能跑，所以 4 个是安全的。
// ---------------------------------------------------------------------------
// !! 默认关 !! 真机 2026-08-29 实测：写死 ID 之后 core 5 报
//    errcode(8) "A multi-bit ECC error occurs when CUBE reads L0A"，retCode=0x26。
//    那是 cube 读了没被写过的 L0A —— L0A 的乒乓握手失效。
//
// 上面那张表本身是自洽的：事件 ID 池按 HardEvent 分（kernel_tpipe_impl.h:453
// eventPool_ + EventToIndex(evt)），5102 的 QUE_MAX_EVENT = 8，我们同类最多用到
// 4 个且无重号。
//
// 漏掉的是另一件事：**AscendC 框架自己也会 AllocEventID**（Fixpipe 的内部实现、
// 框架前后缀等）。AllocEventID 会避开它们，写死就没有这层保护了。库只对 M_MTE1
// 写死 0/1（conv2d_small_kernel_parallelism.h:340），我把它推广到 8 类事件是没有
// 依据的 —— 尤其 fixFree/fixReady/midFree/midReady 全占 0 号，而 Fixpipe 内部很可
// 能就用 FIX 相关事件。
//
// 打开之前必须先在真机上确认框架没占用这些 ID。CPU 仿真对此永远是盲的：功能模型
// 不按 flag 阻塞，握手失效照样算出正确结果 —— 和当初 l0Free1 死锁是同一类盲区。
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
                              B1_L1_ELEMS * (int)sizeof(BiasT) + B2_L1_ELEMS * (int)sizeof(BiasT); // 225,792

// Cube fractal shape for int8 on 5102: MC62CM12AA.ini [DtypeMKN] DT_INT8 = 16,32,16.
// ---------------------------------------------------------------------------
// 性能探针开关 —— 只用于定位 mac 的 1.119 us 效率缺口，定位完就撤掉。
//
//   0 = 正常
//   1 = conv1 阶段跑两遍  -> mac 增量 = 我们自己 conv1 的 mac
//   2 = conv2 阶段跑两遍  -> mac 增量 = 我们自己 conv2 的 mac
//
// 两个探针都保证输出 **bit 不变**：conv1 第二遍把同样的 mid 重写一次；conv2 第二
// 遍靠 t==0 的 MMAD_BIAS 重新初始化 L0C，所以最终 y 一样。于是 UT 能验证探针本身
// 没写错 —— 这是选"重复一个阶段"而不是"删掉另一个阶段"的全部理由：删代码要动事件
// 账，而事件账正是上次 AI Core 超时死锁的来源。
//
// tiling 一行都不用改：REP1/REP2 是 constexpr，chunkTotal / chunksPerCore /
// blockDim 三个真正过 tiling 的值都不受影响。
// ---------------------------------------------------------------------------
#ifndef FC2D_PROBE
#define FC2D_PROBE 0
#endif
constexpr int REP1 = (FC2D_PROBE == 1) ? 2 : 1;
constexpr int REP2 = (FC2D_PROBE == 2) ? 2 : 1;

constexpr int MMAD_M0 = 16;
constexpr int MMAD_K0 = 32; // <- the reason TILE_K2 = 48 is illegal
constexpr int MMAD_N0 = 16;

// ---------------------------------------------------------------------------
// Fixpipe strides, spelled once here because both are measured, not guessed
// (probed in the 5102 CPU simulation -- see fused_conv2d_impl.h's fusion point).
//
// MID_FIX_DST_STRIDE: the L0C -> L1 NZ fixpipe's dstStride is the STRIP-TO-STRIP
// distance in ELEMENTS of the destination dtype, not in C0 units and not in
// bytes-of-the-source. align16(M1) * C0 = 448 * 32 = 14,336 int8 elements, which
// is exactly conv2's Hi*Wi*C0 -- constraint (2), asserted below.
// ---------------------------------------------------------------------------
constexpr int MID_FIX_DST_STRIDE = geom_detail::Ceil16(M1) * C0; // 14,336 elements

// GM buffer element counts, for the host and the UT.
constexpr int X_GM_ELEMS = C1 * HI * WI * C0; // 2,064,384 int8  (halved in BYTES vs fp16)
constexpr int W1_GM_ELEMS = COUT1 * K1;       //    36,864 int8
constexpr int W2_GM_ELEMS = COUT2 * K2;       //    36,864 int8
constexpr int B1_GM_ELEMS = COUT1;            //        64 int32
constexpr int B2_GM_ELEMS = COUT2;            //        64 int32
constexpr int S1_GM_ELEMS = COUT1;            //        64 uint64
constexpr int S2_GM_ELEMS = COUT2;            //        64 uint64
constexpr int M_ROWS = HO2 * WO2;             //     8,064
constexpr int Y_GM_ELEMS = M_ROWS * COUT2;    //   516,096 half = 1,032,192 B

// ---------------------------------------------------------------------------
// Checks. Each one has bitten somebody.
// ---------------------------------------------------------------------------
static_assert(C0 == 32 / (int)sizeof(FmT), "C0 must be 32 bytes' worth of feature-map elements");
static_assert(CI % C0 == 0, "Cin must be a whole number of C0s (no C0 padding path here)");
static_assert(COUT1 % C0 == 0, "the fused intermediate's Cin must be a whole number of C0s");

// The Cin split: CIN_BLOCKS must divide the STRIP count, not just K.
static_assert(C1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide C1 -- with C0=32, C1 is only 2");
static_assert(K1 % CIN_BLOCKS == 0, "CIN_BLOCKS must divide K1");
static_assert(KBLK == STRIPS_PER_BLOCK * KH * KW * C0,
              "the K range of a cin block must be exactly its strips' K range");
static_assert(STRIPS_PER_BLOCK >= 1, "CIN_BLOCKS cannot exceed C1 -- a strip is indivisible");

// int8 cube K granularity.
static_assert(TILE_K1 % MMAD_K0 == 0, "TILE_K1 must be a multiple of the int8 cube K0 = 32");
static_assert(TILE_K2 % MMAD_K0 == 0,
              "TILE_K2 must be a multiple of the int8 cube K0 = 32 -- the fp16 kernel's 48 is illegal");
static_assert(KBLK % TILE_K1 == 0, "TILE_K1 must tile a cin block exactly");
static_assert(K2 % TILE_K2 == 0, "TILE_K2 must tile K2 exactly");

// M alignment: img2col mStartPt/mExtension and the mmad M all want 16.
static_assert(M1 % MMAD_M0 == 0, "M1 must be 16-aligned");
static_assert(MID_TILE_ROWS_MAX % 2 == 0, "子块行数必须是偶数，否则 rows*56 不是 16 的倍数");
static_assert(M1T_MAX % MMAD_M0 == 0, "M1T_MAX 必须 16 对齐 —— img2col 的 mStartPt 和 mExtension 都要");
static_assert(MID_ROWS % 2 == 0, "末块行数 MID_ROWS % MID_TILE_ROWS_MAX 也必须是偶数");
static_assert(CONV1_M_TILES * MID_TILE_ROWS_MAX >= MID_ROWS, "子块必须盖住整块 mid");
static_assert(CONV1_M_TILES == 3, "下面三张排布表是按 3 个子块手写的");
static_assert(CONV1_TILE_ROWS[0] + CONV1_TILE_ROWS[1] + CONV1_TILE_ROWS[2] == MID_ROWS,
              "conv1 的 M 子块必须正好盖住 MID_ROWS 行");
static_assert(CONV1_TILE_ROWS[0] % 2 == 0 && CONV1_TILE_ROWS[1] % 2 == 0 && CONV1_TILE_ROWS[2] % 2 == 0,
              "每个子块的行数必须是偶数，否则 rows * WO1 不是 16 的倍数");
static_assert(CONV1_TILE_ROWS[0] <= MID_TILE_ROWS_MAX && CONV1_TILE_ROWS[1] <= MID_TILE_ROWS_MAX &&
                  CONV1_TILE_ROWS[2] <= MID_TILE_ROWS_MAX,
              "子块行数超过 M1T_MAX 所依据的上限，L0A / L0C 会装不下");
static_assert(CONV1_TILE_ROW0[0] == 0 && CONV1_TILE_ROW0[1] == CONV1_TILE_ROWS[0] &&
                  CONV1_TILE_ROW0[2] == CONV1_TILE_ROWS[0] + CONV1_TILE_ROWS[1],
              "CONV1_TILE_ROW0 必须是 CONV1_TILE_ROWS 的前缀和");
static_assert(CONV1_FM_ROWS[0] == STRIDE1 * (CONV1_TILE_ROW0[0] + CONV1_TILE_ROWS[0] - 1) + 3 &&
                  CONV1_FM_ROWS[1] == STRIDE1 * (CONV1_TILE_ROW0[1] + CONV1_TILE_ROWS[1] - 1) + 3 &&
                  CONV1_FM_ROWS[2] == STRIDE1 * (CONV1_TILE_ROW0[2] + CONV1_TILE_ROWS[2] - 1) + 3,
              "CONV1_FM_ROWS 必须等于该子块最后一行 mid 所需要的 x 行数");
static_assert(CONV1_FM_ROWS[CONV1_M_TILES - 1] == XROWS, "最后一个子块必须用满整个 fm 窗口");
static_assert(CONV1_FM_ROWS[0] <= CONV1_FM_ROWS[1] && CONV1_FM_ROWS[1] <= CONV1_FM_ROWS[2],
              "分段灌是递增的，行区间不能回退");
static_assert(CONV2_TILE_ROWS[0] + (CONV2_M_TILES > 1 ? CONV2_TILE_ROWS[1] : 0) == HB,
              "conv2 的 M 子块必须正好盖住 HB 行");
static_assert(CONV2_TILE_ROWS[0] % 2 == 0 && (CONV2_M_TILES == 1 || CONV2_TILE_ROWS[1] % 2 == 0),
              "conv2 子块行数必须是偶数，否则 rows * WO2 不是 16 的倍数");
static_assert(CONV2_M_TILES == 1 || CONV2_TILE_ROW0[1] == CONV2_TILE_ROWS[0],
              "CONV2_TILE_ROW0 必须是 CONV2_TILE_ROWS 的前缀和");
static_assert((CONV1_M_TILES - 1) * MID_TILE_ROWS_MAX < MID_ROWS, "子块数多了，会有空块");
static_assert(M2 % MMAD_M0 == 0, "M2 must be 16-aligned");
static_assert(HB % 2 == 0, "HB must be even so that HB*56 and (HB+2)*56 are 16-aligned");
static_assert(HO2 % HB == 0, "HB must divide Ho2 so no chunk is ragged");
static_assert(COUT1 % MMAD_N0 == 0 && COUT2 % MMAD_N0 == 0, "Cout must be 16-aligned");
// The NZ fixpipe rejects a non-multiple-of-16 nSize outright.
static_assert(COUT1 % 16 == 0, "the L0C->L1 NZ fixpipe requires nSize % 16 == 0");

// Constraint (2): the fixpipe's NZ strip stride must equal conv2's Hi*Wi*C0.
static_assert(MID_FIX_DST_STRIDE == MID_ROWS * WO1 * C0,
              "L0C->L1 dstStride (align16(M1)*C0 elements) must equal conv2's Hi*Wi*C0, or channel "
              "strip 0 is correct and every later strip is displaced");
static_assert(MID_L1_ELEMS == MID_C1 * MID_ROWS * WO1 * C0,
              "the mid L1 buffer must be exactly MID_C1 NC1HWC0 strips");

// Bank capacities.
static_assert(L0A1_BYTES <= L0A_SLOT_BYTES, "conv1 L0A tile does not fit a DBuff slot");
static_assert(L0A2_BYTES <= L0A_SLOT_BYTES, "conv2 L0A tile does not fit a DBuff slot");
static_assert(L0B_FULL_BYTES <= L0B_BYTES,
              "整套权重放不进 L0B —— 那就只能退回按 K tile 重装的老写法");
static_assert(L0A_SLOT_BYTES * 2 <= L0A_BYTES, "L0A DBuff exceeds the bank");

static_assert(L0C_USED_BYTES <= L0C_BYTES, "共享的 L0C 缓冲装不下 conv2 那一整条 band");
static_assert(L0C1_ELEMS <= L0C_SHARED_ELEMS, "conv1 的子块必须能放进共享 L0C 的前缀");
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
// 同类事件不得重号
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
// 三组分开开，总量不变；分组只是把 8 次 InitBuffer 变成 3 次。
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

// The scale tables move as whole 32 B blocks.
static_assert(S1_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0 && S2_L1_ELEMS * (int)sizeof(ScaleT) % 32 == 0,
              "a requant table must be a whole number of 32 B DataCopy blocks");

// Band schedule sanity.
static_assert(XROWS <= HI, "a chunk stages more input rows than the image has");
static_assert(STRIDE1 * (HO1 - 1) + KH - 2 * PAD <= HI, "conv1 output height is inconsistent with HI");
static_assert(A_LAST >= 0 && A_LAST + MID_ROWS == HO1, "A_LAST must be the last legal window start");
static_assert(NCHUNK * HB == HO2, "chunks must cover the output exactly");

} // namespace FusedConv2d

#endif // FUSED_CONV2D_GEOMETRY_H
