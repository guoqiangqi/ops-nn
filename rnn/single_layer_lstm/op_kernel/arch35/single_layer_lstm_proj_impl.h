/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file single_layer_lstm_proj_impl.h
 * \brief Phase A of the SingleLayerLstm kernel: the input projection.
 *
 *     igates[t, r, :] = x[t, r, :] @ w[0:I, :] + b            for the rows THIS cluster owns
 *
 * The input projection does not depend on h, so it is ONE batched GEMM over all timesteps and is
 * lifted out of the recurrence entirely -- that is invariant 3 of the RNN paradigm ("input
 * projection can be precomputed, hidden projection must stay serial").
 *
 * PARTITIONED ON BATCH ROWS, LIKE THE RECURRENCE, AND FOR THE SAME REASON. Each cluster projects
 * exactly the rows it will then recur over, so phase B never reads another cluster's bytes and the
 * single-launch design needs no grid barrier. Partitioning the projection over T*B instead -- the
 * obvious choice, since the projection has no time dependence at all -- would put phase B's input
 * under another cluster's pen.
 *
 * THE A TILE IS ORDERED (r, t), NOT (t, r): row index = r*tChunk + t. That makes each row's
 * destination in `igates` a constant stride apart, and it lines the Fixpipe M-split up with the
 * recurrence's row split whenever mBlk is even.
 *
 * BIAS RIDES THE BIAS TABLE, NOT A VECTOR ADD. The BT broadcasts one row over all M rows in
 * hardware, so there is no "replicate b across m rows in UB" block at all -- and no broadcast-add
 * primitive is needed, which is just as well because AscendC has none at this shape.
 *
 * K IS BLOCKED. B is [I, H] and I is an input dimension: at I=256 H=128 that tile is 128 KB against
 * L0B's 64 KB. `kChunk` divides I exactly -- see op_host/arch35/single_layer_lstm_budget.h.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H
#define OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "sync_helper.h"
#include "single_layer_lstm_layout.h"

/* 命名空间一律带 sll (SingleLayerLstm) 前缀。这些头是算子内部的, 但 ch / fwd / sh /
 * proj / vh 这种名字在顶层是抢地盘的 -- 同名的 fwd::Layout 在另一个 RNN 算子里也存在过,
 * 两者一旦被同一次编译收进来就是重定义。同族的 SingleLayerLstmGrad 用 lgrad / lgradtiling,
 * 这里照同一个办法。 */
namespace sllproj {

/* On-chip layout for one projection chunk. Same discipline as sllfwd::Layout: both cores build it from
 * the same scalars, which is how they agree on every address without exchanging any. */
struct Layout {
    uint32_t mBlk, tChunk, kChunk, inSize, hid, batch, steps;
    uint32_t m; // rows in one chunk = tChunk * mBlk
    uint32_t a1Elems, bElems, cElems;
    uint32_t rowsMax, plane;
    uint32_t bOff, biasL1Off, btOff; // L1 / BT offsets
    uint32_t cubOff;                 // UB
    uint32_t l1Bytes, ubBytes;

    __aicore__ inline Layout(uint32_t mBlkIn, uint32_t tcIn, uint32_t kcIn, uint32_t iIn, uint32_t hIn, uint32_t bIn,
                             uint32_t tIn)
        : mBlk(mBlkIn), tChunk(tcIn), kChunk(kcIn), inSize(iIn), hid(hIn), batch(bIn), steps(tIn), m(tcIn * mBlkIn)
    {
        const uint32_t c0 = sllfwd::C0F;
        a1Elems = sllch::CeilDiv(inSize, c0) * sllch::CeilAlign(m, sllch::CUBE_BLOCK) * c0;  // [m, I]
        bElems = sllch::CeilDiv(hid, c0) * sllch::CeilAlign(kChunk, sllch::CUBE_BLOCK) * c0; // [kChunk, H]
        cElems = sllch::CeilAlign(m, sllch::CUBE_BLOCK) * sllch::CeilAlign(hid, sllch::CUBE_BLOCK);
        rowsMax = sllch::DrainRowsMax(m, sllfwd::SPLIT);
        plane = rowsMax * hid;

        sllch::Bump l1;
        l1.TakeT<float>(a1Elems); // A tile at offset 0
        bOff = l1.TakeT<float>(bElems);
        biasL1Off = l1.TakeT<float>(sllch::BtElems(hid));
        l1Bytes = l1.cur;

        sllch::Bump bt;
        btOff = bt.TakeT<float>(sllch::BtElems(hid));

        sllch::Bump ub;
        cubOff = ub.TakeT<float>(plane);
        ubBytes = ub.cur;
    }
};

/* Cube half. `xGM` is [T, B, I]; `wGM` is the fused [I+H, 4H], of which only the first I rows are
 * ours. `bGM` is [4H]. */
__aicore__ inline void CubeProject(AscendC::GlobalTensor<float> xGM, AscendC::GlobalTensor<float> wGM,
                                   AscendC::GlobalTensor<float> bGM, uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.a1Elems);
    AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasL1Off, sllch::BtElems(L.hid));
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.a1Elems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, L.btOff, sllch::BtElems(L.hid));
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = sllch::CeilDiv(L.steps, L.tChunk);
    const uint32_t kBlocks = L.inSize / L.kChunk;
    const uint32_t gw = sllfwd::GATES * L.hid; // row stride of w, in elements

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;

        /* A tile: one CopyInNd2Nz per batch row, laying that row's `tc` timesteps contiguously at
         * NZ row offset r*tChunk. Consecutive timesteps of one row are B*I apart in x. */
        for (uint32_t r = 0; r < L.mBlk; ++r) {
            /* THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM. Inside a C0 block, row i
             * sits at i*c0 -- which is why sllch::NzLayout::ColBlock multiplies by c0 as well. Writing
             * r*tChunk here (a ROW count used as an ELEMENT offset) overlaps every batch row onto
             * the first 1/c0 of its slot: it builds fine, runs fine, and the projection comes out
             * wrong by O(1). */
            sllch::CopyInNd2Nz<float>(a1[r * L.tChunk * sllfwd::C0F], xGM[(t0 * L.batch + blockBase + r) * L.inSize], tc,
                                   L.inSize, L.batch * L.inSize, L.m);
        }
        sllsh::WaitMte2ToMte1();

        for (uint32_t g = 0; g < sllfwd::GATES; ++g) {
            /* EXACTLY L.hid ELEMENTS FROM GM, NOT sllch::BtElems(L.hid). The bias-table burst is
             * 64-byte granular, so the L1 tile and the BT slot are both allocated at BtElems(H) --
             * but the SOURCE is `b[4H]`, where gate g owns only H floats. Using the padded count as
             * the read length walks off the end of `b` for every gate whenever H*4 < 64, i.e. H < 16:
             * at H = 8 each gate reads 8 floats past its slice, and gate 3 reads past the tensor.
             * H is a multiple of 8, so H*4 is always a whole number of 32-byte blocks and the exact
             * length is expressible.
             * The BT pad beyond H may then hold stale L1 bytes. That is harmless and not an
             * oversight: Mmad's n is CeilAlign(H, 16) to match the L0C footprint, so the pad columns
             * are computed but the drain is given the REAL H and never reads them -- the same
             * arrangement as the M pad row that MmadM's floor of 2 produces. */
            sllch::CopyInFlat<float>(bl1, bGM[g * L.hid], L.hid);
            sllsh::WaitMte2ToMte1();
            sllch::LoadBiasToBT(bt, bl1, L.hid);

            for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                /* w rows [kb*kChunk, +kChunk), columns [g*H, +H). A row range of an [I+H, 4H]
                 * matrix -- contiguous rows, stride 4H. */
                sllch::CopyInNd2Nz<float>(b1, wGM[(kb * L.kChunk) * gw + g * L.hid], L.kChunk, L.hid, gw, L.kChunk);
                sllsh::WaitMte2ToMte1();
                /* L.m, not mNow: SplitA derives its srcStride from the `m` it is given, and that
                 * stride belongs to the PARENT L1 tile, which is always allocated for L.m rows.
                 * Handing it a smaller m makes it stride by the wrong amount and read the wrong
                 * rows -- silently. Mmad below is the one that gets the real extent. */
                sllch::SplitA<float>(a2, a1[sllch::CeilAlign(L.m, sllch::CUBE_BLOCK) * kb * L.kChunk], L.m, L.kChunk);
                sllch::SplitB<float>(b2, b1, L.kChunk, L.hid);
                sllsh::WaitMte1ToM();
                if (kb == 0) {
                    sllch::MmadBias(c, a2, b2, bt, mNow, L.hid, L.kChunk); // bias seeds L0C
                } else {
                    sllch::MmadAccum(c, a2, b2, mNow, L.hid, L.kChunk);
                }
                /* The next k block reuses L0A/L0B, so its MTE1 loads must not overtake this Mmad's
                 * reads. Without this the last block silently wins parts of the earlier ones. */
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sllsh::WaitMToFix();
            /* Not before the FIRST drain of all: nothing has been handed to the AIVs yet, so there
             * is no round to wait for. Every later drain must wait, or it overwrites a UB tile the
             * AIVs are still reading -- the V2C round is a write-after-read barrier as much as a
             * data-ready signal. */
            if (!(ci == 0 && g == 0)) {
                sllsh::CubeWaitVec();
            }
            sllch::DrainToUB(cub, c, mNow, L.hid, sllfwd::SPLIT);
            sllsh::CubeSignalVec();
        }
    }
}

/* Vector half: take each drained gate plane and scatter it into igates[t, row, g*H : (g+1)*H]. */
__aicore__ inline void VectorProject(AscendC::GlobalTensor<float> igGM, uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = sllch::CeilDiv(L.steps, L.tChunk);
    const uint32_t gw = sllfwd::GATES * L.hid;

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;
        const sllch::RowStripe stripe = sllch::DrainStripe(mNow, sllfwd::SPLIT, AscendC::GetSubBlockIdx());

        for (uint32_t g = 0; g < sllfwd::GATES; ++g) {
            sllsh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            /* A subcore owning no rows still rides EVERY round: the V2C flag is a barrier and needs
             * both subcores, or the cube waits forever. */
            for (uint32_t i = 0; i < stripe.count; ++i) {
                const uint32_t row = stripe.base + i; // (r, t) flattened, r-major
                const uint32_t r = row / L.tChunk;
                const uint32_t t = row % L.tChunk;
                if (t >= tc || r >= L.mBlk) {
                    continue; // L0C padding at odd m
                }
                AscendC::DataCopy(igGM[((t0 + t) * L.batch + blockBase + r) * gw + g * L.hid], cub[i * L.hid], L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if (!(ci == nChunk - 1 && g == sllfwd::GATES - 1)) {
                sllsh::VecSignalCube();
            }
        }
    }
    /* Flush on the PRODUCER, for the buffer this core wrote. Phase B's row split is not this
     * phase's M split, so an AIV can read igates rows a DIFFERENT core produced. Doing this on the
     * consumer instead has been measured, repeatedly, to be worse than doing nothing. */
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(igGM);
}

/* The phase A -> phase B boundary. One full round, used purely as an AIV <-> AIV barrier: the two
 * subcores of a cluster have no direct handshake, so they synchronise THROUGH the cube. Needed
 * because phase A splits M by (r, t) while phase B splits by r, and at mBlk == 1 those differ. */
__aicore__ inline void CubeBoundary()
{
    sllsh::CubeWaitVec();
    sllsh::CubeSignalVec();
}

__aicore__ inline void VectorBoundary()
{
    sllsh::VecSignalCube();
    sllsh::VecWaitCube();
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace sllproj

#endif // OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H
