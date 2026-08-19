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
 * \brief conv1 -> conv2 fused on-chip, modelled on conv2d_small_kernel_parallelism.h
 *
 * What this fuses
 * ---------------
 * Two back-to-back 3x3 convolutions. Unfused, conv1 writes its whole output to
 * GM and conv2 reads it back; measured on Ascend950PR that pair costs 9.390 us
 * + 8.607 us = 17.997 us of device time. Here conv1's output never leaves the
 * chip: it lands in L0C, goes L0C->L1 through the fixpipe, and conv2 img2cols
 * straight out of that L1 buffer.
 *
 * The data path is the ProcessMMode path of conv2d_small_kernel_parallelism.h:
 * M = Ho*Wo flattened, the M axis split across cores, K walked in tiles with
 * L0A/L0B double buffered and the bias delivered through the BT (C2) table.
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
 * top_clip/bot_clip recover which end got clamped.
 *
 * The subtlety that cost the most: img2col's mStartPt must be 16-aligned, and a
 * row of conv2 output is WO2 = 56 wide, so a one-row shift (56) is not aligned
 * but a two-row shift (112) is. The last chunk carries BOTH padTop and
 * padBottom -- hence `pad_t2 = top_clip + bot_clip`, which looks wrong until
 * you notice it is what makes m0_2 land on a multiple of 16.
 */

#ifndef FUSED_CONV2D_IMPL_H
#define FUSED_CONV2D_IMPL_H

#include "fused_conv2d_tensorutils.h"
#include "fused_conv2d_geometry.h"

namespace FusedConv2D {

__aicore__ inline void FusedConv2DKernel(GM_ADDR x_, GM_ADDR w1_, GM_ADDR b1_, GM_ADDR w2_, GM_ADDR b2_, GM_ADDR y_,
                                         uint32_t chunksPerCore, uint32_t chunkTotal)
{
    TPipe pipe;

    // MTE2 -> MTE1 on the L1 staging buffers. Index 0 guards the weights and
    // biases (loaded once); index 1 guards the feature-map strips, which are
    // reloaded for every cin block of every chunk.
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

    GlobalTensor<half> x;
    x.SetGlobalBuffer((__gm__ half*)x_);
    GlobalTensor<half> w1;
    w1.SetGlobalBuffer((__gm__ half*)w1_);
    GlobalTensor<float> b1;
    b1.SetGlobalBuffer((__gm__ float*)b1_);
    GlobalTensor<half> w2;
    w2.SetGlobalBuffer((__gm__ half*)w2_);
    GlobalTensor<float> b2;
    b2.SetGlobalBuffer((__gm__ float*)b2_);
    GlobalTensor<float> y;
    y.SetGlobalBuffer((__gm__ float*)y_);

    // L1 budget: fm 238 KB + mid 56 KB + w1 72 KB + w2 72 KB.
    LocalTensor<half> fm = AllocateLocalTensor<TPosition::A1, half>(XROWS * WI * CI);
    LocalTensor<half> mid = AllocateLocalTensor<TPosition::A1, half>(M1 * CI);
    LocalTensor<half> w1l1 = AllocateLocalTensor<TPosition::A1, half>(COUT1 * K1);
    LocalTensor<half> w2l1 = AllocateLocalTensor<TPosition::A1, half>(COUT2 * K2);
    LocalTensor<float> b1l1 = AllocateLocalTensor<TPosition::A1, float>(COUT1);
    LocalTensor<float> b2l1 = AllocateLocalTensor<TPosition::A1, float>(COUT2);

    DBuff<half, TPosition::A2> l0a;
    l0a.Init(128 * 128);
    DBuff<half, TPosition::B2> l0b;
    l0b.Init(128 * 128);
    DBuff<float, TPosition::C2> bt;
    bt.Init(512);
    LocalTensor<float> l0c1 = AllocateLocalTensor<TPosition::CO1, float>(M1 * COUT1);
    LocalTensor<float> l0c2 = AllocateLocalTensor<TPosition::CO1, float>(M2 * COUT2);

    // mid is written by FIX (conv1's fixpipe) and read by MTE1 (conv2's
    // img2col), so it needs its own pair. mid_ready starts set because the
    // first chunk has no previous conv2 to wait for.
    SEvent<PIPE_MTE1, PIPE_FIX, true> midFree;
    SEvent<PIPE_FIX, PIPE_MTE1, false> midReady;

    // Weights and biases are chunk-invariant: hoist them out of the loop.
    l1Free0.wait();
    GM2L1_ND2NZ(w1l1, w1, COUT1, K1, K1, COUT1);
    GM2L1_ND2NZ(w2l1, w2, COUT2, K2, K2, COUT2);
    GM2L1PAD(b1l1, b1, 1, COUT1 * (int)sizeof(float), 0, 0);
    GM2L1PAD(b2l1, b2, 1, COUT2 * (int)sizeof(float), 0, 0);
    l1Ready0.set();
    l1Ready0.wait();

    l0Free0.wait();
    L1_TO_BT(bt.get(0), b1l1, COUT1);
    L1_TO_BT(bt.get(1), b2l1, COUT2);
    l0Ready0.set();
    l0Ready0.wait();

    int cLo = (int)chunksPerCore * (int)GetBlockIdx();
    int cHi = Min((int)chunkTotal, (int)chunksPerCore * ((int)GetBlockIdx() + 1));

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
                L12L0A_IMG2COL(l0a.get(g), fm, XROWS, WI, CI, 3, 3, 1, 1, padT1, 0, STRIDE1, STRIDE1, 1, 1, k0, 0,
                               TILE_K1, M1);
                L0NZ2NZ(l0b.get(g), w1l1[k0 * COUT1], COUT1, TILE_K1, COUT1, K1);
                l0Ready1.set();
                l0Ready1.wait();
                if (g == 0) {
                    // Bias enters through the BT table on the initialising tile.
                    fixFree.wait();
                    MMAD_BIAS(l0c1, l0a.get(g), l0b.get(g), bt.get(0), M1, TILE_K1, COUT1);
                } else {
                    MMAD(l0c1, l0a.get(g), l0b.get(g), M1, TILE_K1, COUT1, false);
                }
                PipeBarrier<PIPE_M>();
            }
        }

        // ---- the fusion point: L0C -> L1, fp32 accumulator down to fp16 ----
        midFree.wait();
        fixReady.set();
        fixReady.wait();
        L0C2L1(mid, l0c1, M1, COUT1, M1, M1, false);
        midReady.set();
        midReady.wait();

        // ---- conv2: img2col straight out of L1, never touching GM ----
        for (int t = 0; t < TILES2; ++t) {
            int k0 = t * TILE_K2;
            l0Free1.set();
            l0Free1.wait();
            L12L0A_IMG2COL(l0a.get(t), mid, MID_ROWS, WO1, COUT1, 3, 3, 1, 1, padT2, padB2, 1, 1, 1, 1, k0, m0_2,
                           TILE_K2, M2);
            L0NZ2NZ(l0b.get(t), w2l1[k0 * COUT2], COUT2, TILE_K2, COUT2, K2);
            l0Ready1.set();
            l0Ready1.wait();
            if (t == 0) {
                fixFree.set();
                fixFree.wait();
                MMAD_BIAS(l0c2, l0a.get(t), l0b.get(t), bt.get(1), M2, TILE_K2, COUT2);
            } else {
                MMAD(l0c2, l0a.get(t), l0b.get(t), M2, TILE_K2, COUT2, false);
            }
            PipeBarrier<PIPE_M>();
        }

        midFree.set();
        fixReady.set();
        fixReady.wait();
        L0C2GM_NZ2ND(y[M2 * chunk * COUT2], l0c2, M2, COUT2, COUT2, M2, false);

        l1Free1.set();
        l0Free1.set();
        fixFree.set();
    }

    l1Free0.set();
    l0Free0.set();
}

} // namespace FusedConv2D

#endif // FUSED_CONV2D_IMPL_H
