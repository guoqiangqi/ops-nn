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
 * \file fused_conv2d_impl.h
 * \brief conv1 -> conv2 fused on-chip, INT8 / int32-accumulate, MC62 (__NPU_ARCH__ == 5102)
 *
 * What this fuses
 * ---------------
 * Two back-to-back 3x3 convolutions. Unfused, conv1 writes its whole output to
 * GM and conv2 reads it back. Here conv1's output never leaves the chip: it
 * lands in L0C as int32, goes L0C -> L1 through the fixpipe -- REQUANTISED to
 * int8 on the way -- and conv2 img2cols straight out of that L1 buffer.
 *
 * The data path is the ProcessMMode path of conv2d_small_kernel_parallelism.h:
 * M = Ho*Wo flattened, the M axis split across cores, K walked in tiles with
 * L0A/L0B double buffered and the bias delivered through the BT (C2) table.
 *
 * The numeric pipeline, exactly
 * -----------------------------
 *   x, filter1, filter2   int8
 *   bias1, bias2          int32, seeded into L0C through the BT table
 *   both accumulators     int32, and EXACT: 576 * 127 * 127 = 9.29e6 << 2^31,
 *                         so there is no rounding anywhere inside a convolution
 *   scale1, scale2        uint64 per-channel fixpipe requant tables, supplied
 *                         by the caller already packed (see the encoding note
 *                         at the fusion point). The kernel never computes them.
 *   mid, y                int8
 *
 * The ONLY rounding in the operator is the two fixpipe requants.
 *
 * Why int8 at all: the 5102 cube has NO floating-point accumulator. mad() on
 * dav-510r2 exists only with an int32 L0C destination; the fp32-accumulator
 * call does not even fail to compile in the CPU simulation -- it binds the
 * bias-address mad overload with every operand shifted one slot and runs with
 * n = 0. MMAD / MMAD_BIAS in fused_conv2d_tensorutils.h static_assert on that;
 * the int8 rework is what makes the guard moot for these call sites.
 *
 * Why the chunking looks the way it does
 * --------------------------------------
 * Fusing costs recompute at the seams: conv2's 3x3 window needs one conv1 row
 * above and below its own band, so each chunk stages MID_ROWS = HB + 2 conv1
 * rows to produce HB conv2 rows. The chunk is the unit of work, and
 * NCHUNK = 24 chunks are handed out across cores.
 *
 * The awkward part is the image edges. A chunk in the middle stages rows
 * [6t-1, 6t+7) and neither pad applies. The first chunk has nothing above row 0,
 * the last nothing below row 143, so those two get a padded conv2 window
 * instead of a real row. `a` is the clamped first staged conv1 row, and
 * topClip/botClip recover which end got clamped.
 *
 * The subtlety that cost the most: img2col's mStartPt must be 16-aligned, and a
 * row of conv2 output is WO2 = 56 wide, so a one-row shift (56) is not aligned
 * but a two-row shift (112) is. The last chunk carries BOTH padTop and
 * padBottom -- hence `padT2 = topClip + botClip`, which looks wrong until you
 * notice it is what makes m0_2 land on a multiple of 16. All of this is
 * dtype-independent and unchanged from the fp16 version.
 *
 * What the int8 rework had to touch, and what it did not
 * -----------------------------------------------------
 * UNCHANGED: the band schedule (HB, NCHUNK, MID_ROWS, XROWS, M1, M2, A_LAST),
 * every edge/pad expression, the event graph, and every L1/L0 offset expression
 * -- because each of them is written in ELEMENTS or in units that already carry
 * C0, so they re-derive correctly when C0 goes 16 -> 32. The two that deserve
 * an explicit audit are called out at their use sites below.
 *
 * CHANGED: every dtype; TILE_K2 48 -> 64 (48 is not a multiple of the int8 cube
 * K0 = 32); two new uint64 scale tables staged in L1; both fixpipes became
 * requantising; and the L0A/L0B slot index is now a running counter instead of
 * the K-tile index (see `l0Slot`).
 *
 * K tiling, and why it is what it is
 * ----------------------------------
 * Driven by a hardware profile, not by a capacity bound. On 5102 the fused
 * kernel measured 22.73 us against 9.14 + 7.21 = 16.35 us for the two
 * convolutions run separately, and the breakdown said where it went:
 *
 *     us         mac     scalar    mte1     mte2   fixpipe   total
 *     conv1+2   7.449     0.980   6.936    4.103    7.833   16.35
 *     fused    11.265     5.219  10.368    4.979    2.316   22.73
 *
 * The fusion works -- fixpipe fell 70%, which is conv1's output not going to
 * GM. What ate the win is `scalar`, up 5.3x and the single largest regression,
 * with mte1's instruction count behind it. Both scale with the inner-loop trip
 * count, so the trip count is what this revision attacks:
 *
 *     TILES1  18 -> 9   (CIN_BLOCKS 2 -> 1 unlocks TILE_K1 32 -> 64)
 *     TILES2   9 -> 6   (TILE_K2 64 -> 96)
 *     per chunk: 27 -> 15 iterations, -44%
 *
 * Bit-exactness is not an assumption here: both accumulators are int32 and
 * provably non-overflowing, so regrouping the K sum cannot change an output
 * bit. The kernel UT compares against the same golden and must stay at
 * mismatches = 0 -- and does.
 *
 * NOT done in this revision, and the reason:
 *   * The `PipeBarrier<PIPE_ALL>()` at the top of the chunk loop drains every
 *     pipe at each band boundary and is the obvious next target -- it stops
 *     band b+1's 119 KB GM->L1 fill from overlapping band b's compute. It is
 *     left alone because removing a full barrier is a SYNCHRONISATION change,
 *     and the CPU simulation is functional-only: a race it introduces would not
 *     show up as a mismatch. That one needs the device.
 *   * The halo (conv1 computes 192 output rows for 144, +33%) is the other
 *     structural cost. Removing it needs the rolling L1 window, which is a
 *     different kernel, not a tuning change.
 */

#ifndef FUSED_CONV2D_IMPL_H
#define FUSED_CONV2D_IMPL_H

#include "fused_conv2d_tensorutils.h"
#include "fused_conv2d_geometry.h"

namespace FusedConv2d {

// ---------------------------------------------------------------------------
// fm 的分段灌：把 band 窗口的第 [r0, r1) 行（窗口第 0 行是 GM 的第 b 行）搬进 L1。
// 两个 NC1HWC0 strip 各搬一次。
//
// 为什么可以随便切行：Nd2Nz 的 dValue 传的是 C0 = 32，正好是一个 C0 组，所以
// NZ 里元素 (n, d) 就落在 n*C0 + d —— 行 n 的落点只跟 n 有关，与这一批搬了几行
// 无关。于是第 r0 行的目标偏移就是 r0*WI*C0，分几次搬结果完全一样。
//
// dstStride 仍传整块的 XROWS*WI：img2col 按 mStartPt 自己算行偏移，它不知道也
// 不需要知道数据是分几次到的。
// ---------------------------------------------------------------------------
// 见 geometry.h 里 FC2D_MBARRIER 那段：默认 1 = 保留现状。
__aicore__ inline void MmadBarrier()
{
#if FC2D_MBARRIER
    PipeBarrier<PIPE_M>();
#endif
}

__aicore__ inline void LoadFmRows(LocalTensor<FmT> fm, GlobalTensor<FmT> x, int b, int r0, int r1)
{
    const int rows = r1 - r0;
    for (int strip = 0; strip < C1; ++strip) {
        GM2L1_ND2NZ(fm[strip * C0 * (XROWS * WI) + r0 * WI * C0], x[(WI * (b + r0) + strip * PLANE_IN) * C0],
                    rows * WI, C0, C0, XROWS * WI);
    }
}

__aicore__ inline void FusedConv2dKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR s1_, GM_ADDR w2_, GM_ADDR b2_,
                                         GM_ADDR s2_, GM_ADDR y_, uint32_t chunksPerCore, uint32_t chunkTotal)
{
    TPipe pipe;

    // MTE2 -> MTE1 on the L1 staging buffers. Index 0 guards the weights,
    // biases and requant tables (loaded once); index 1 guards the feature-map
    // strips, which are reloaded for every cin block of every chunk.
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> l1Ready0;
    // w2 单独一本账：它只有 conv2 要用，所以把它的 GM->L1 挪进 band 里、排在 fm
    // 首段之后，让这 36,864 B 和 conv1 的计算重叠，而不是压在串行前缀里。
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0B> l1Ready0b;
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE1> l1Free1;
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY1> l1Ready1;
    // M <-> MTE1 on the double-buffered L0A/L0B pair.
    // 这一对只在前缀里用一次（BT 装载），DEvent 会白占两个 flag ID，改成 SEvent。
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE0> l0Free0;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY0> l0Ready0;
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE1_A, EVID_L0FREE1_B> l0Free1;
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY1_A, EVID_L0READY1_B> l0Ready1;
    // M <-> MTE1 on the single L0B. 一个 band 两次：conv1 阶段装 w1 之前、conv2
    // 阶段装 w2 之前各一次 wait，对应两次 set（各自阶段最后一条 mmad 之后）。
    // 账：每 band 2 wait / 2 set，preset 补第一次，水位 1->0->1->0->1，不会为负。
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_L0BFREE> l0bFree;
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0BREADY> l0bReady;
    // FIX <-> M on L0C.
    SEvent<PIPE_FIX, PIPE_M, true, EVID_FIXFREE> fixFree;
    SEvent<PIPE_M, PIPE_FIX, false, EVID_FIXREADY> fixReady;

    GlobalTensor<FmT> x;
    x.SetGlobalBuffer((__gm__ FmT*)x_);
    GlobalTensor<WtT> w1;
    w1.SetGlobalBuffer((__gm__ WtT*)w1_);
    GlobalTensor<BiasT> b1;
    b1.SetGlobalBuffer((__gm__ BiasT*)b1_);
    GlobalTensor<ScaleT> s1;
    s1.SetGlobalBuffer((__gm__ ScaleT*)s1_);
    GlobalTensor<WtT> w2;
    w2.SetGlobalBuffer((__gm__ WtT*)w2_);
    GlobalTensor<BiasT> b2;
    b2.SetGlobalBuffer((__gm__ BiasT*)b2_);
    GlobalTensor<ScaleT> s2;
    s2.SetGlobalBuffer((__gm__ ScaleT*)s2_);
    GlobalTensor<OutT> y;
    y.SetGlobalBuffer((__gm__ OutT*)y_);

    // L1 budget, in BYTES (int8 makes elements and bytes the same for four of
    // these). See L1_USED_BYTES in the geometry header for the checked total.
    //   fm  119.0 KB (was 238.0 as fp16)     mid  28.0 KB (was 56.0)
    //   w1   36.0 KB (was  72.0)             w2   36.0 KB (was 72.0)
    //   s1    0.5 KB (new)                   s2    0.5 KB (new)
    //   b1    0.25 KB                        b2    0.25 KB
    //   total 220.5 KB of 512 KB  --  roughly half the fp16 version's 438.5 KB.
    // Allocation ORDER matters only for the two uint64 tables: putting them
    // after the four int8 buffers puts them on a 512 B boundary, which keeps
    // the fixpipe's L1 -> FB fetch of the deq table comfortably aligned.
    // 全部直接按字节地址构造，零次 TPipe::InitBuffer。地址表和「不重叠 / 不越界 /
    // 对齐」的 static_assert 都在 geometry.h 里。
    LocalTensor<FmT> fm = TensorAt<TPosition::A1, FmT>(FM_L1_ADDR, FM_L1_ELEMS);
    LocalTensor<MidT> mid = TensorAt<TPosition::A1, MidT>(MID_L1_ADDR, MID_L1_ELEMS);
    LocalTensor<WtT> w1l1 = TensorAt<TPosition::A1, WtT>(W1_L1_ADDR, W1_L1_ELEMS);
    LocalTensor<WtT> w2l1 = TensorAt<TPosition::A1, WtT>(W2_L1_ADDR, W2_L1_ELEMS);
    LocalTensor<ScaleT> s1l1 = TensorAt<TPosition::A1, ScaleT>(S1_L1_ADDR, S1_L1_ELEMS);
    LocalTensor<ScaleT> s2l1 = TensorAt<TPosition::A1, ScaleT>(S2_L1_ADDR, S2_L1_ELEMS);
    LocalTensor<BiasT> b1l1 = TensorAt<TPosition::A1, BiasT>(B1_L1_ADDR, B1_L1_ELEMS);
    LocalTensor<BiasT> b2l1 = TensorAt<TPosition::A1, BiasT>(B2_L1_ADDR, B2_L1_ELEMS);

    // DBuff::Init takes ELEMENTS. The fp16 kernel spelled these 128*128 half =
    // 32,768 B; the same 32,768 B slot is 32,768 int8 elements.
    DBuff<FmT, TPosition::A2> l0a;
    l0a.InitAt(L0A_S0_ADDR, L0A_SLOT_ELEMS);
    // L0B 常驻整套权重，不再按 K tile 重装。一个 band 里 conv1 阶段装 w1、conv2
    // 阶段装 w2，各一次；mmad 按 k0 偏移去读。L0A 仍是 DBuff（fmap tile 每个 K
    // tile 都在变）。见 geometry 里 L0B_FULL_BYTES 那段。
    LocalTensor<WtT> l0b = TensorAt<TPosition::B2, WtT>(L0B_ADDR, L0B_FULL_ELEMS);
    DBuff<BiasT, TPosition::C2> bt;
    bt.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);
    // 一块共享 L0C：conv1 的 M 子块用它的前缀，conv2 用整块。两者在时间上互不
    // 重叠（conv1 最后一个子块 fixpipe 完才轮到 conv2），由 fixFree / fixReady 守。
    // 以前两个累加器必须并存，是把 HB 卡在 8 以内的那条约束；拆成两阶段之后没了。
    LocalTensor<AccT> l0c = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, L0C_SHARED_ELEMS);

    // mid is written by FIX (conv1's fixpipe) and read by MTE1 (conv2's
    // img2col), so it needs its own pair. midFree starts set because the first
    // chunk has no previous conv2 to wait for.
    SEvent<PIPE_MTE1, PIPE_FIX, true, EVID_MIDFREE> midFree;
    SEvent<PIPE_FIX, PIPE_MTE1, false, EVID_MIDREADY> midReady;

    // Weights, biases and requant tables are chunk-invariant: hoist them out.
    l1Free0.wait();
    // [Cout, K] ND -> NZ. Dtype-generic: Nd2Nz's dstNzC0Stride is in C0 (32 B)
    // units, so align16(Cout) is right for int8 exactly as it was for fp16, and
    // K-column j lands at j * align16(Cout) * C0 elements == (j*C0) * Cout.
    GM2L1_ND2NZ(w1l1, w1, COUT1, K1, K1, COUT1);
    // w2 不在这里灌 —— 见下面 band 里的注释。串行前缀因此少 36,864 B。
    // bias is int32 now, not fp32 -- same 4 bytes, so the same burst length.
    GM2L1PAD(b1l1, b1, 1, COUT1 * (int)sizeof(BiasT), 0, 0);
    GM2L1PAD(b2l1, b2, 1, COUT2 * (int)sizeof(BiasT), 0, 0);
    // The requant tables: one uint64 per output channel, 64 * 8 = 512 B = 16
    // blocks of 32 B each. Copied verbatim -- the packing is the caller's job.
    GM2L1(s1l1, s1, 1, S1_L1_ELEMS * (int)sizeof(ScaleT) / 32, 0, 0);
    GM2L1(s2l1, s2, 1, S2_L1_ELEMS * (int)sizeof(ScaleT) / 32, 0, 0);
    l1Ready0.set();
    l1Ready0.wait();

    l0Free0.wait();
    L1_TO_BT(bt.get(0), b1l1, COUT1);
    L1_TO_BT(bt.get(1), b2l1, COUT2);
    l0Ready0.set();
    l0Ready0.wait();

    // l1Ready0 covers MTE2 -> MTE1 (the weights). The two scale tables are read
    // by the FIX pipe instead, through AscendC's own L1 -> FB copy inside
    // Fixpipe, and there is no MTE2 -> FIX hardware event in this event set. A
    // one-off full barrier is the cheap, unambiguous way to order that; the
    // chunk loop's own PipeBarrier<PIPE_ALL> would also cover it, but relying on
    // that is exactly the kind of implicit dependency that breaks silently.
    PipeBarrier<PIPE_ALL>();

    int cLo = (int)chunksPerCore * (int)GetBlockIdx();
    int cHi = Min((int)chunkTotal, (int)chunksPerCore * ((int)GetBlockIdx() + 1));

    // L0A/L0B double-buffer slot, advanced exactly once per l0Free1.wait().
    //
    // WHY THIS IS NOT THE TILE INDEX ANY MORE. l0Free1 is a DEvent: it owns two
    // hardware flags and alternates between them on its OWN internal counters.
    // Correctness needs (flag the wait uses) to track (buffer the wait is
    // acquiring). The fp16 kernel got that by writing l0a.get(g) in conv1 and
    // l0a.get(t) in conv2, which only stays in step across chunks when the
    // per-chunk wait count TILES1 + TILES2 is even -- true by luck for
    // 18 + 12 = 30, false for the int8 9 + 6 = 15. Deriving the slot from a
    // counter that advances with the waits makes the invariant hold by
    // construction, for any TILES1/TILES2, and it survives the conv1 -> conv2
    // seam and the chunk boundary without a compensating set/wait pair.
    //
    // 与之配套的一条不变量，破了就是死锁而不是错数：每个 chunk 里 l0Free1 的
    // wait 次数和 set 次数只允许差 1（那一个由 preset 补），无论 conv1 被切成
    // 几个 M 子块。见 conv1 内层循环里 `ct > 0 || g > 0` 的注释。
    int l0Slot = 0;

    for (int chunk = cLo; chunk < cHi; ++chunk) {
        // 第一个 chunk 不需要：上面刚做过一次全排空，中间只有几条标量运算。
        // chunksPerCore = 1 时这一条整个消失。
        if (chunk > cLo) {
            PipeBarrier<PIPE_ALL>();
        }

        // First conv1 output row this chunk stages, clamped to the image.
        int a = Min(Max(0, HB * chunk - 1), A_LAST);
        int topClip = Max(0, a - (HB * chunk - 1)); // 1 on the first chunk
        int botClip = Max(0, (HB * chunk - 1) - a); // 1 on the last chunk
        // Both clips add to padTop: see the header comment on 16-alignment.
        int padT2 = topClip + botClip;
        int padB2 = botClip;
        int m0_2 = (HB * chunk - a + padT2 - 1) * WO2;
        // Corresponding first input row, and the conv1 top pad it implies.
        int bRaw = STRIDE1 * a - 1;
        int b = Max(0, bRaw);
        int padT1 = b - bRaw;

        // ---- conv1：先把整条 band 的 x 灌进 L1，再分 M 子块产出 ----
        //
        // CIN_BLOCKS 已经是 1，两个 NC1HWC0 strip 一次灌完 —— 这是 64 宽的 K tile
        // 可以跨 c1 接缝的前提。
        // fm 分段灌 —— 这是这一轮最主要的改动。
        //
        // 改之前：一次灌满 41 行（294 KB），l1Ready1.wait() 卡在所有计算前面。
        // chunksPerCore = 1 意味着此刻没有任何别的 band 的计算能盖住这段 mte2，
        // 探针量出来它占核内时间的 19%，且 98% 是「固定」的（不属于任何一个卷积）。
        //
        // 改之后：只灌 CONV1_FM_ROWS[0] = 9 行（64 KB）就放 conv1 开工，剩下的
        // 32 行在 ct 循环里边算边灌。串行前缀 294 KB -> 64 KB。
        //
        // dstStride 仍然传整块的 XROWS*WI —— NZ 布局必须是整个 fm 缓冲的，img2col
        // 按 mStartPt 自己算行偏移，不知道数据是分几次到的。
        l1Free1.wait();
        LoadFmRows(fm, x, b, 0, CONV1_FM_ROWS[0]);
        l1Ready1.set();

        // w2 排在 fm 首段之后：conv1 一旦开工，这 36,864 B 就在后台走，conv2 之前
        // 才 wait。放在这里而不是 kernel 前缀，是为了不挡住 fm 首段 —— MTE2 是顺序
        // 发射的，排在 fm 前面的任何东西都会加长串行前缀。
        //
        // 每个 band 都重灌一次。chunksPerCore = 1 时这就是「恰好一次」；真要 > 1
        // 也只是多灌几遍，账仍然是每 band 1 set / 1 wait。
        GM2L1_ND2NZ(w2l1, w2, COUT2, K2, K2, COUT2);
        l1Ready0b.set();

        // mid 整块由 FIX 写、由 MTE1（conv2 的 img2col）读，所以这一对守的是整条
        // band，不是单个子块。
        midFree.wait();

        // conv1 阶段的权重：整套 w1 一次装进 L0B，之后 9 x 3 条 mmad 都按 k0 偏移
        // 去读，不再重装。
        l0bFree.wait();
        L0NZ2NZ(l0b, w1l1, COUT1, K1, COUT1, K1);
        l0bReady.set();
        l0bReady.wait();

        for (int rep1 = 0; rep1 < REP1; ++rep1) {  // FC2D_PROBE==1 时跑两遍
        for (int ct = 0; ct < CONV1_M_TILES; ++ct) {
            // 子块排布查表，不再是等分：4 / 8 / 8。见 geometry 里 CONV1_TILE_ROWS。
            const int rowsCt = CONV1_TILE_ROWS[ct];
            const int mCt = rowsCt * WO1;              // 224 / 448 / 448，都 16 对齐
            // img2col 的 mStartPt 就是子块在 conv1 输出里的 M 偏移；fm 窗口、padT1
            // 都不变 —— 硬件按 mStartPt 自己算该读哪几行 x。
            const int m0_1 = CONV1_TILE_ROW0[ct] * WO1;

            // 等本子块要的 fm 行到位，然后立刻把下一段发出去 —— MTE2 在本子块算的
            // 时候跑，这就是重叠的全部内容。
            //
            // 账：set 3 次（首段 1 + 循环里 2），wait 3 次。任一时刻最多 1 段在飞，
            // 所以单个 SEvent 够用。rep1 > 0（探针）时 fm 早就全在 L1 了，一次都
            // 不能再做，否则 wait 6 次 / set 5 次直接死锁。
            if (rep1 == 0) {
                l1Ready1.wait();
                if (ct + 1 < CONV1_M_TILES) {
                    LoadFmRows(fm, x, b, CONV1_FM_ROWS[ct], CONV1_FM_ROWS[ct + 1]);
                    l1Ready1.set();
                }
            }
            for (int g = 0; g < TILES1; ++g) {
                int k0 = g * TILE_K1;
                // `ct > 0 || g > 0`，不是 `g > 0`。这一个条件就是 AI Core 超时死锁的
                // 全部内容，值得把账算给后来人看。
                //
                // l0Free1 是 DEvent，preset 给 2 个信用（两个 L0A/L0B 槽）。写成
                // `g > 0` 时每个 ct 有 TILES1 次 wait 但只有 TILES1-1 次 set —— 每
                // 进一个 ct 就欠 1 个。conv1 只有一个 M 块时欠 1，两个时欠 2，都被
                // preset 的 2 个盖住；**到 3 个就欠 3**，第三个子块的 g==0 那次
                // wait 永远等不到 set，MTE1 流水挂死。8 个核跑同一段代码，所以 8 个
                // 核会整齐地停在同一条指令上，表现为 aicore timeout（retCode=0x25）
                // 而不是任何访存异常 —— cube/mte error info 全是 0。
                //
                // 只有整个 chunk 的第一条 tile 该跳过 set：那一个缺口由 preset 补。
                // 之后每次 wait 都必须有配对的 set，跨 ct 边界也不例外 —— 上一个 ct
                // 的最后一条 mmad 同样把槽用完了，该还就得还。
                //
                // 这个 bug 在 CPU 仿真里是隐形的：功能模型不真的按 flag 阻塞，
                // 账不平也照样算出正确结果。只有真机会挂。
                if (rep1 > 0 || ct > 0 || g > 0) {
                    l0Free1.set();
                }
                l0Free1.wait();
                int sl = l0Slot++;
                // TILE_K1 = 64 = 两个 C0 fractal，每个 tile 发两条 load3d。
                L12L0A_IMG2COL(l0a.get(sl), fm, XROWS, WI, CI, KH, KW, PAD, PAD, padT1, 0, STRIDE1, STRIDE1, 1, 1, k0,
                               m0_1, TILE_K1, mCt);
                // 权重不在这里装了。l0b[k0 * COUT1]：L0B 的 NZ 里第 j 个 K fractal
                // 落在 j * Ceil16(COUT1) * 32 == (j*32) * COUT1 个元素处，所以 K 列
                // k0 的偏移就是 k0 * COUT1 —— 和 L1 侧的表达式同形。
                l0Ready1.set();
                l0Ready1.wait();
                if (g == 0) {
                    // 每个子块都要自己的 bias 初始化：它们是各自独立的一次累加，
                    // 不是同一个 L0C 的续算。
                    fixFree.wait();
                    MMAD_BIAS(l0c, l0a.get(sl), l0b[k0 * COUT1], bt.get(0), mCt, TILE_K1, COUT1);
                } else {
                    MMAD(l0c, l0a.get(sl), l0b[k0 * COUT1], mCt, TILE_K1, COUT1, false);
                }
                MmadBarrier();
            }

            // ---- 融合点：int32 L0C -> 逐通道重量化 -> int8 L1 的一个行区间 ----
            //
            // 目标带偏移，源不带：子块自己从 L0C 偏移 0 起算。
            //   dst  mid[ct*MID_TILE_ROWS_MAX*WO1*C0] —— NZ 布局
            //        off(m,n) = (n/32)*dstStride + m*32 + (n%32)，行偏移
            //        ct*MID_TILE_ROWS_MAX*WO1 对应元素偏移再乘 C0。
            //   dst_M 传 M1（整块 mid 的 M）而不是 M1T：dstStride 必须是整块的
            //        strip 间距，否则第二个子块的 strip 1 会落错地方。
            //   nz_M  传 mCt：srcStride 是这个 L0C 子块自己的 M。
            //
            // AscendC 的 Fixpipe 走 dst.GetPhyAddr()，偏移是认的
            // （kernel_operator_fixpipe_intf_impl.h:114）。设计文档里"切片被忽略、
            // 整块清零"那条说的是 easyasc 仿真器，不是这条 AscendC 路径。
            fixReady.set();
            fixReady.wait();
            L0C2L1_VREQ8(mid[CONV1_TILE_ROW0[ct] * WO1 * C0], l0c, s1l1, mCt, COUT1, M1, mCt);
            // 把 L0C 还给 M 流水：下一个子块，或者 conv2。
            fixFree.set();
        }
        }  // rep1

        midReady.set();
        midReady.wait();

        // conv1 的 mmad 全部完成，L0B 可以换成 w2 了。w2 的 GM->L1 是在 fm 首段之后
        // 发出去的，到这里应该早就落完了 —— 这个 wait 正常情况下不花时间。
        l1Ready0b.wait();
        l0bFree.set();
        l0bFree.wait();
        L0NZ2NZ(l0b, w2l1, COUT2, K2, COUT2, K2);
        l0bReady.set();
        l0bReady.wait();

        // ---- conv2: img2col straight out of L1, never touching GM ----
        for (int rep2 = 0; rep2 < REP2; ++rep2) {  // FC2D_PROBE==2 时跑两遍
        for (int q = 0; q < CONV2_M_TILES; ++q) {
            // FC2D_CONV2_MSPLIT = 0 时 CONV2_M_TILES = 1，rowsQ = HB，这个循环只转
            // 一圈，生成的代码和分块前完全一样。
            const int rowsQ = CONV2_TILE_ROWS[q];
            const int mQ = rowsQ * WO2;
            const int mOff = CONV2_TILE_ROW0[q] * WO2;
        for (int t = 0; t < TILES2; ++t) {
            int k0 = t * TILE_K2;
            l0Free1.set();
            l0Free1.wait();
            int sl = l0Slot++;
            // TILE_K2 = 96 = three C0 fractals, so this issues three load3d
            // calls at kStartPt k0, k0+32, k0+64. Tile t = 3 spans
            // K = [288, 384) and tile 2 spans [192, 288): the c1 seam at 288
            // now falls on a tile boundary rather than inside one. Either way is
            // harmless -- each call carries its own kStartPt and the matching
            // L0B columns are contiguous.
            L12L0A_IMG2COL(l0a.get(sl), mid, MID_ROWS, WO1, COUT1, KH, KW, PAD, PAD, padT2, padB2, STRIDE2, STRIDE2, 1,
                           1, k0, m0_2 + mOff, TILE_K2, mQ);
            // 权重已经整套常驻，按 k0 偏移读。
            l0Ready1.set();
            l0Ready1.wait();
            if (t == 0) {
                // 每个 M 子块都要自己的 bias 初始化 —— 和 conv1 的 ct 循环同构。
                // 这也是探针第二遍能算出同样结果的原因：MMAD_BIAS 重置 L0C，不是
                // 在上一遍的结果上累加。
                fixFree.wait();
                MMAD_BIAS(l0c, l0a.get(sl), l0b[k0 * COUT2], bt.get(1), mQ, TILE_K2, COUT2);
            } else {
                MMAD(l0c, l0a.get(sl), l0b[k0 * COUT2], mQ, TILE_K2, COUT2, false);
            }
            MmadBarrier();
        }
            // Output store: int32 L0C -> per-channel requant -> int8 GM, NZ2ND.
            // y is [Ho2*Wo2, Cout2] = [8064, 64] int8, M-major，本 band 的第一行落在
            // 元素 M2*chunk*COUT2，ND 行距是 COUT2 个元素。分块时第 q 块再偏 mOff 行。
            //
            // 分块打开后这条写出发生在后半块还在算的时候，收尾那 0.9 us 的 fixpipe
            // 就被盖住了；关掉时它就是原来那一条整块写出。
            fixReady.set();
            fixReady.wait();
            L0C2GM_NZ2ND_VDEQF16(y[(M2 * chunk + mOff) * COUT2], l0c, s2l1, mQ, COUT2, COUT2, mQ);
            // 把 L0C 还给 M 流水：下一个 M 子块，或者下一个 band。
            fixFree.set();
        }
        }  // rep2

        midFree.set();
        l1Free1.set();
        l0Free1.set();
        l0bFree.set();
    }

    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedConv2d

#endif // FUSED_CONV2D_IMPL_H
