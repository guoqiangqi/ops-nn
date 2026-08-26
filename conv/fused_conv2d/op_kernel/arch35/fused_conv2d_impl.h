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

__aicore__ inline void FusedConv2dKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR s1_, GM_ADDR w2_, GM_ADDR b2_,
                                         GM_ADDR s2_, GM_ADDR y_, uint32_t chunksPerCore, uint32_t chunkTotal)
{
    TPipe pipe;

    // MTE2 -> MTE1 on the L1 staging buffers. Index 0 guards the weights,
    // biases and requant tables (loaded once); index 1 guards the feature-map
    // strips, which are reloaded for every cin block of every chunk.
    SEvent<PIPE_MTE1, PIPE_MTE2, true> l1Free0;
    SEvent<PIPE_MTE2, PIPE_MTE1, false> l1Ready0;
    SEvent<PIPE_MTE1, PIPE_MTE2, true> l1Free1;
    SEvent<PIPE_MTE2, PIPE_MTE1, false> l1Ready1;
    // M <-> MTE1 on the double-buffered L0A/L0B pair.
    DEvent<PIPE_M, PIPE_MTE1, true> l0Free0;
    DEvent<PIPE_MTE1, PIPE_M, false> l0Ready0;
    DEvent<PIPE_M, PIPE_MTE1, true> l0Free1;
    DEvent<PIPE_MTE1, PIPE_M, false> l0Ready1;
    // FIX <-> M on L0C.
    SEvent<PIPE_FIX, PIPE_M, true> fixFree;
    SEvent<PIPE_M, PIPE_FIX, false> fixReady;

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
    LocalTensor<FmT> fm = AllocateLocalTensor<TPosition::A1, FmT>(FM_L1_ELEMS);
    LocalTensor<MidT> mid = AllocateLocalTensor<TPosition::A1, MidT>(MID_L1_ELEMS);
    LocalTensor<WtT> w1l1 = AllocateLocalTensor<TPosition::A1, WtT>(W1_L1_ELEMS);
    LocalTensor<WtT> w2l1 = AllocateLocalTensor<TPosition::A1, WtT>(W2_L1_ELEMS);
    LocalTensor<ScaleT> s1l1 = AllocateLocalTensor<TPosition::A1, ScaleT>(S1_L1_ELEMS);
    LocalTensor<ScaleT> s2l1 = AllocateLocalTensor<TPosition::A1, ScaleT>(S2_L1_ELEMS);
    LocalTensor<BiasT> b1l1 = AllocateLocalTensor<TPosition::A1, BiasT>(B1_L1_ELEMS);
    LocalTensor<BiasT> b2l1 = AllocateLocalTensor<TPosition::A1, BiasT>(B2_L1_ELEMS);

    // DBuff::Init takes ELEMENTS. The fp16 kernel spelled these 128*128 half =
    // 32,768 B; the same 32,768 B slot is 32,768 int8 elements.
    DBuff<FmT, TPosition::A2> l0a;
    l0a.Init(L0A_SLOT_ELEMS);
    DBuff<WtT, TPosition::B2> l0b;
    l0b.Init(L0B_SLOT_ELEMS);
    DBuff<BiasT, TPosition::C2> bt;
    bt.Init(BT_SLOT_ELEMS);
    LocalTensor<AccT> l0c1 = AllocateLocalTensor<TPosition::CO1, AccT>(L0C1_ELEMS);
    LocalTensor<AccT> l0c2 = AllocateLocalTensor<TPosition::CO1, AccT>(L0C2_ELEMS);

    // mid is written by FIX (conv1's fixpipe) and read by MTE1 (conv2's
    // img2col), so it needs its own pair. midFree starts set because the first
    // chunk has no previous conv2 to wait for.
    SEvent<PIPE_MTE1, PIPE_FIX, true> midFree;
    SEvent<PIPE_FIX, PIPE_MTE1, false> midReady;

    // Weights, biases and requant tables are chunk-invariant: hoist them out.
    l1Free0.wait();
    // [Cout, K] ND -> NZ. Dtype-generic: Nd2Nz's dstNzC0Stride is in C0 (32 B)
    // units, so align16(Cout) is right for int8 exactly as it was for fp16, and
    // K-column j lands at j * align16(Cout) * C0 elements == (j*C0) * Cout.
    GM2L1_ND2NZ(w1l1, w1, COUT1, K1, K1, COUT1);
    GM2L1_ND2NZ(w2l1, w2, COUT2, K2, K2, COUT2);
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
    int l0Slot = 0;

    for (int chunk = cLo; chunk < cHi; ++chunk) {
        PipeBarrier<PIPE_ALL>();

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

        // ---- conv1: M = M1 rows, K walked in CIN_BLOCKS halves ----
        for (int blk = 0; blk < CIN_BLOCKS; ++blk) {
            if (blk > 0) {
                l1Free1.set();
            }
            l1Free1.wait();
            // CIN_BLOCKS is 1, so the blk loop runs once, STRIPS_PER_BLOCK is 2
            // and this body runs TWICE: `strip` is just `s`, and both NC1HWC0
            // strips are staged before the first K tile. That is what lets a
            // 64-wide K tile straddle the c1 seam at K = 288 (tile 4 does).
            // Kept in loop form because the block -> strip mapping, not the trip
            // count, is what the rest of the kernel depends on.
            //
            // Both offsets scale with C0 and are therefore correct unchanged:
            //   dst  fm[strip * C0 * (XROWS*WI)]  = strip * 32 * 1904 = strip * 60,928
            //        and the buffer is XROWS*WI*CI = 121,856 int8 -- exact fit.
            //   src  x[(WI*b + strip*PLANE_IN) * C0]: the GM feature map is
            //        [C1*HI*WI, C0] = [64512, 32] int8, so a strip is
            //        PLANE_IN*C0 = 1,032,192 elements apart (it was 516,096
            //        half). Row b of strip `strip` is at (WI*b + strip*PLANE_IN)*C0.
            // The Nd2Nz itself moves h = XROWS*WI = 1904 rows of w = C0 = 32
            // elements with srcDValue = C0: exactly one C0-wide NZ column, so
            // dstNzC0Stride never comes into play and the copy is contiguous.
            for (int s = 0; s < STRIPS_PER_BLOCK; ++s) {
                int strip = blk * STRIPS_PER_BLOCK + s;
                GM2L1_ND2NZ(fm[strip * C0 * (XROWS * WI)], x[(WI * b + strip * PLANE_IN) * C0], XROWS * WI, C0, C0,
                            XROWS * WI);
            }
            l1Ready1.set();
            l1Ready1.wait();

            for (int t = 0; t < TILES_PER_BLOCK; ++t) {
                int g = blk * TILES_PER_BLOCK + t; // global K-tile index, 0..TILES1-1
                int k0 = g * TILE_K1;
                if (g > 0) {
                    l0Free1.set();
                }
                l0Free1.wait();
                int sl = l0Slot++;
                // TILE_K1 = 64 = two C0 fractals, so L12L0A_IMG2COL issues two
                // load3d per tile at kStartPt k0 and k0+32. The A-side MTE1
                // instruction count is therefore UNCHANGED by the 32 -> 64
                // move (9 tiles x 2 == 18 tiles x 1); what halves is the L0B
                // reload, the mmad issue, the l0Free1/l0Ready1 round trip and
                // the scalar address arithmetic. k0 walks the (c1, kh, kw, c0)
                // K-order, and tile 4 spans [256, 320), straddling the c1 seam
                // at 288 -- legal because both strips are resident and each
                // load3d carries its own kStartPt.
                L12L0A_IMG2COL(l0a.get(sl), fm, XROWS, WI, CI, KH, KW, PAD, PAD, padT1, 0, STRIDE1, STRIDE1, 1, 1, k0,
                               0, TILE_K1, M1);
                // w1l1[k0 * COUT1]: NZ column k0/C0 starts at
                // (k0/C0) * align16(COUT1) * C0 == k0 * COUT1 elements, because
                // align16(COUT1) == COUT1. Dtype-generic, so unchanged.
                L0NZ2NZ(l0b.get(sl), w1l1[k0 * COUT1], COUT1, TILE_K1, COUT1, K1);
                l0Ready1.set();
                l0Ready1.wait();
                if (g == 0) {
                    // int32 bias enters through the BT table on the initialising
                    // tile; every later tile accumulates into the same L0C.
                    fixFree.wait();
                    MMAD_BIAS(l0c1, l0a.get(sl), l0b.get(sl), bt.get(0), M1, TILE_K1, COUT1);
                } else {
                    MMAD(l0c1, l0a.get(sl), l0b.get(sl), M1, TILE_K1, COUT1, false);
                }
                PipeBarrier<PIPE_M>();
            }
        }

        // ---- the fusion point: int32 L0C -> per-channel requant -> int8 L1 ----
        //
        // This is the whole operator in one instruction. scale1 is a table of
        // COUT1 uint64 entries staged in L1; AscendC does the L1 -> FB hop
        // itself inside Fixpipe (CopyDeqTensorToFbuf), so nothing here manages
        // the fixpipe buffer. Entry encoding, measured bit by bit on 5102:
        //     [31:13] fp32 bit pattern of the scale, low 13 mantissa bits
        //             DROPPED (effective value = bitcast<float>(u & 0xFFFFE000));
        //             the sign bit IS honoured
        //     [45:37] signed 9-bit offset, added to the ROUNDED integer
        //     [46]    1 = saturate signed to [-128,127]; 0 = unsigned [0,255].
        //             It is NOT inferred from the dst type -- an int8 output
        //             REQUIRES bit 46 set. The caller packs this.
        // Rounding is round-half-to-even.
        //
        // The dstStride the wrapper computes is align16(M1)*C0 = 14,336 int8
        // ELEMENTS -- the NZ strip-to-strip distance. MEASURED in the 5102 CPU
        // simulation, not read off the API doc: with mSize = 32 and nSize = 64
        // the destination map came out as
        //     off(m, n) = (n/32) * dstStride + m*32 + (n%32)
        // with dstStride in elements of the DESTINATION dtype (the impl header's
        // 'unit of C0' comment applies only to the multi-n-iteration path, which
        // nSize <= 1024 never takes). Getting it wrong does not fail: strip 0
        // comes out right and strip 1 is displaced.
        //
        // 14,336 is exactly conv2's Hi*Wi*C0 = MID_ROWS*WO1*C0, which is what
        // makes this NZ tile readable as a flat NC1HWC0 image by conv2's
        // img2col. static_assert'ed in the geometry header.
        //
        // NOTE ON CANN 9.2.0. As shipped, ccec rejects this hop for
        // --cce-aicore-arch=dav-510r2 with "does not support the given target
        // feature". That is NOT a hardware limit and NOT a reason to route
        // around it: the two architectures simply take different arities for the
        // copy_matrix_cc_to_cbuf builtin -- 23 operands on dav-510r2, 25 on
        // dav-c310-cube -- and CANN's own dav_m510/kernel_operator_fixpipe_impl.h
        // emits the 25-operand (3510) form. Measured, with the sibling
        // copy_matrix_cc_to_gm as the control: at 25 operands cc_to_cbuf is
        // rejected on dav-510r2 and accepted on dav-c310-cube, at 23 it is the
        // exact mirror, while cc_to_gm takes 25 on both. The 23-operand form
        // emits real instructions on 5102 (two more than an empty kernel).
        // The fix is to drop two operands in that CANN header, not to change
        // anything here; it is written up separately as a CANN issue. Until that
        // lands upstream, a device build of this operator needs the patched
        // header, and the verification target is the CPU simulation.
        midFree.wait();
        fixReady.set();
        fixReady.wait();
        L0C2L1_VREQ8(mid, l0c1, s1l1, M1, COUT1, M1, M1);
        midReady.set();
        midReady.wait();

        // ---- conv2: img2col straight out of L1, never touching GM ----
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
                           1, k0, m0_2, TILE_K2, M2);
            L0NZ2NZ(l0b.get(sl), w2l1[k0 * COUT2], COUT2, TILE_K2, COUT2, K2);
            l0Ready1.set();
            l0Ready1.wait();
            if (t == 0) {
                fixFree.set();
                fixFree.wait();
                MMAD_BIAS(l0c2, l0a.get(sl), l0b.get(sl), bt.get(1), M2, TILE_K2, COUT2);
            } else {
                MMAD(l0c2, l0a.get(sl), l0b.get(sl), M2, TILE_K2, COUT2, false);
            }
            PipeBarrier<PIPE_M>();
        }

        midFree.set();
        fixReady.set();
        fixReady.wait();
        // Output store: int32 L0C -> per-channel requant -> int8 GM, NZ2ND.
        // y is [Ho2*Wo2, Cout2] = [8064, 64] int8, M-major, so this chunk's
        // M2 = 336 rows start at element M2*chunk*COUT2 and the ND row pitch is
        // COUT2 elements. Same scale-entry encoding as the fusion point, from
        // the caller's scale2 table.
        L0C2GM_NZ2ND_VREQ8(y[M2 * chunk * COUT2], l0c2, s2l1, M2, COUT2, COUT2, M2);

        l1Free1.set();
        l0Free1.set();
        fixFree.set();
    }

    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedConv2d

#endif // FUSED_CONV2D_IMPL_H
