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
 *
 * THIS IS THE ONLY PHASE THE OPERATOR'S DTYPE REACHES: x and w[0:I] enter the cube at the caller's
 * width, and L0C, the bias table and everything downstream are fp32 regardless. Why it is arranged
 * that way is in single_layer_lstm_layout.h.
 *
 * WHAT THE NARROW WIDTHS MOVE. C0 is 32 BYTES, so the fractal is 16x8 at fp32 and 16x16 at fp16 and
 * bf16. `input_size` therefore has to be a multiple of 16 rather than 8, and both the L0A ceiling
 * on `tChunk` and the L0B ceiling on `kChunk` double. `hidden_size` keeps its multiple-of-8 rule:
 * it is the N axis here, where a partial fractal's pad columns are computed and then not drained --
 * the same arrangement as the bias-table pad below and the M pad row MmadM's floor of 2 produces.
 *
 * THE N AXIS IS TILED, AND THAT IS WHY hidden_size DOES NOT BOUND THIS PHASE. One gate is computed
 * `nChunk` columns at a time, one cross-core round each, so the B tile is [kChunk, nChunk], the L0C
 * accumulator [m, nChunk] and the drained UB plane [rowsMax, nChunk]. All three were hidden_size
 * wide until then, which capped H at 1024 in fp32 and, at batch 1024, at 512 in fp16. There is one
 * round per (time chunk, gate, column chunk) and both halves derive the count the same way.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H
#define OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "sync_helper.h"
#include "single_layer_lstm_layout.h"

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmProj {

/* On-chip layout for one projection chunk. Same discipline as SingleLayerLstmFwd::Layout: both cores build it from
 * the same scalars, which is how they agree on every address without exchanging any.
 *
 * Templated on the CALLER's element type, which is what x and w[0:I] occupy in L1 and L0A/L0B. The
 * host cannot instantiate this (it includes kernel_operator.h), so op_host re-derives the same
 * extents in SingleLayerLstmBudget::PickProjTiling from an element WIDTH -- the two must be read
 * together, and the width is that function's `inBytes` parameter. */
/* NOT TEMPLATED ON THE CALLER'S WIDTH ANY MORE. Both operands reach the cube as fp32 at every
 * dtype -- the narrow slabs are widened into workspace once per launch, before this phase runs --
 * so the fractal here is the fp32 one and `input_size` keeps a multiple-of-8 rule at all three
 * dtypes rather than doubling to 16 at the narrow two. */
struct Layout {
    static constexpr uint32_t C0IN = SingleLayerLstmCube::C0<float>();

    uint32_t mBlk, tChunk, kChunk, nChunk, inSize, hid, batch, steps;
    uint32_t m;       // rows in one chunk = tChunk * mBlk
    uint32_t nChunks; // column chunks of one gate
    /* `a1Elems` is what the A tile costs IN L1. The whole [m, I] when it fits -- so one pass of x
     * serves every gate and every column chunk -- and one [m, kChunk] block when it does not, in
     * which case the load moves inside the k loop and x is re-read per (gate, column chunk). At
     * I=2056 with 80 aligned rows the whole tile is 658 KB against L1's 512, and that shape used to
     * be refused outright. */
    bool aResident;
    uint32_t a1Elems, bElems, cElems;
    uint32_t rowsMax, plane;
    uint32_t bOff, biasL1Off, btOff; // L1 / BT offsets
    uint32_t cubOff;                 // UB
    uint32_t l1Bytes, ubBytes;

    __aicore__ inline Layout(uint32_t mBlkIn, uint32_t tcIn, uint32_t kcIn, uint32_t ncIn, uint32_t iIn, uint32_t hIn,
                             uint32_t bIn, uint32_t tIn)
        : mBlk(mBlkIn),
          tChunk(tcIn),
          kChunk(kcIn),
          nChunk(ncIn),
          inSize(iIn),
          hid(hIn),
          batch(bIn),
          steps(tIn),
          m(tcIn * mBlkIn)
    {
        const uint32_t c0 = C0IN;
        nChunks = (nChunk == 0) ? 0 : SingleLayerLstmCube::CeilDiv(hid, nChunk);
        const uint32_t mAl = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK);
        const uint32_t aWhole = SingleLayerLstmCube::CeilDiv(inSize, c0) * mAl * c0;   // [m, I]
        const uint32_t aChunk = SingleLayerLstmCube::CeilDiv(kChunk, c0) * mAl * c0;   // [m, kChunk]
        aResident = (static_cast<uint64_t>(aWhole) * sizeof(float) <= SingleLayerLstmCube::CAP_L1);
        a1Elems = aResident ? aWhole : aChunk;
        /* [kChunk, nChunk], NOT [kChunk, H]. THE N AXIS IS TILED HERE TOO. This tile, the L0C
         * accumulator and the drained UB plane below were the three things in phase A that grew
         * with hidden_size, and they are exactly what used to cap it -- at H=1024 in fp32 and, at
         * batch 1024, at H=512 in fp16. One gate is now computed nChunk columns at a time, one
         * cross-core round each, the same shape phase B uses.
         *
         * THE COLUMN COUNT IS ROUNDED UP TO A FRACTAL BEFORE IT IS DIVIDED INTO C0 BLOCKS. SplitB's
         * transpose granule is 16x16 ELEMENTS, so at an N that is a multiple of 8 but not 16 it
         * reads one column block past the live data; allocating that block is what keeps the
         * over-read inside this tile rather than in whatever L1 holds next. Mmad's n is likewise
         * CeilAlign(n, 16) and the drain is given the real n, so those columns are computed and
         * never read. */
        const uint32_t nAl = SingleLayerLstmCube::CeilAlign(nChunk, SingleLayerLstmCube::CUBE_BLOCK);
        bElems = SingleLayerLstmCube::CeilDiv(nAl, c0) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        /* L0C is fp32 whatever the operands are, so its extent is aligned to CUBE_BLOCK on both
         * axes and does NOT follow C0IN. */
        cElems = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * nAl;
        rowsMax = SingleLayerLstmCube::DrainRowsMax(m, SingleLayerLstmFwd::SPLIT);
        plane = rowsMax * nChunk;

        SingleLayerLstmCube::Bump l1;
        l1.TakeT<float>(a1Elems); // A tile at offset 0
        bOff = l1.TakeT<float>(bElems);
        /* The bias is fp32 in the operator's own signature, not the caller's width. The bias table
         * takes fp32 and nothing else (SingleLayerLstmCube::LoadBiasToBT), and `b` is [4H] -- small
         * enough that converting it once at the aclnn level costs less than a cross-core widening
         * round inside the phase A handshake would. See the note on `b` in single_layer_lstm_def.cpp. */
        biasL1Off = l1.TakeT<float>(SingleLayerLstmCube::BtElems(nChunk));
        l1Bytes = l1.cur;

        SingleLayerLstmCube::Bump bt;
        btOff = bt.TakeT<float>(SingleLayerLstmCube::BtElems(nChunk));

        SingleLayerLstmCube::Bump ub;
        cubOff = ub.TakeT<float>(plane);
        ubBytes = ub.cur;
    }
};

/* `kCur` columns of x starting at column `k0`, for the `tc` timesteps of this chunk, laid into the
 * L1 A tile. One CopyInNd2Nz per batch row: that row's timesteps go contiguously at NZ row offset
 * r*tChunk, and consecutive timesteps of one row are B*I apart in x.
 *
 * THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM. Inside a C0 block, row i sits at i*c0 --
 * which is why SingleLayerLstmCube::NzLayout::ColBlock multiplies by c0 as well. Writing
 * r*tChunk here (a ROW count used as an ELEMENT offset) overlaps every batch row onto the first
 * 1/c0 of its slot: it builds fine, runs fine, and the projection comes out wrong by O(1). */
__aicore__ inline void LoadATile(const AscendC::LocalTensor<float>& a1, const AscendC::GlobalTensor<float>& xGM,
                                 uint32_t t0, uint32_t tc, uint32_t k0, uint32_t kCur, uint32_t blockBase,
                                 const Layout& L)
{
    for (uint32_t r = 0; r < L.mBlk; ++r) {
        SingleLayerLstmCube::CopyInNd2Nz<float>(a1[r * L.tChunk * Layout::C0IN],
                                                xGM[(t0 * L.batch + blockBase + r) * L.inSize + k0], tc, kCur,
                                                L.batch * L.inSize, L.m);
    }
}

/* Cube half. `xGM` is [T, B, I] and `wGM` the fused [I+H, 4H], BOTH ALREADY FP32 -- at fp32 they
 * are the caller's own tensors, at fp16 and bf16 they are the workspace images the AIVs widened in
 * the prologue. Only the first I rows of w are ours. `bGM` is [4H] and is fp32 at every dtype. */
__aicore__ inline void CubeProject(AscendC::GlobalTensor<float> xGM, AscendC::GlobalTensor<float> wGM,
                                   AscendC::GlobalTensor<float> bGM, uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.a1Elems);
    AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasL1Off, SingleLayerLstmCube::BtElems(L.nChunk));
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.a1Elems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, L.btOff, SingleLayerLstmCube::BtElems(L.nChunk));
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    /* `tChunks` -- the TIME chunks. It was called nChunk until the N axis acquired a chunk of its
     * own; the two are different axes and the old name is now taken. */
    const uint32_t tChunks = SingleLayerLstmCube::CeilDiv(L.steps, L.tChunk);
    const uint32_t kBlocks = SingleLayerLstmCube::CeilDiv(L.inSize, L.kChunk); // the last one may be short
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid; // row stride of w, in elements

    for (uint32_t ci = 0; ci < tChunks; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;

        /* A tile: one CopyInNd2Nz per batch row, laying that row's `tc` timesteps contiguously at
         * NZ row offset r*tChunk. Consecutive timesteps of one row are B*I apart in x.
         *
         * ONCE PER TIME CHUNK WHEN THE WHOLE [m, I] FITS L1, which is the common case and the
         * schedule that shipped. When it does not, the same load runs inside the k loop for one
         * k-block at a time -- see the `!L.aResident` arm there. */
        if (L.aResident) {
            LoadATile(a1, xGM, t0, tc, 0, L.inSize, blockBase, L);
            SingleLayerLstmSync::WaitMte2ToMte1();
        }

        for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
            for (uint32_t nc = 0; nc < L.nChunks; ++nc) {
                const uint32_t nOff = nc * L.nChunk;
                const uint32_t nCur = (L.hid - nOff < L.nChunk) ? (L.hid - nOff) : L.nChunk;
                const uint32_t wCol = g * L.hid + nOff; // column origin of this tile in w and b

                /* EXACTLY nCur ELEMENTS FROM GM, NOT SingleLayerLstmCube::BtElems(nCur). The
                 * bias-table burst is 64-byte granular, so the L1 tile and the BT slot are both
                 * allocated at BtElems(nChunk) -- but the SOURCE is `b[4H]`, where this tile owns
                 * only nCur floats. Using the padded count as the read length walks off the end of
                 * `b` whenever nCur*4 < 64, i.e. nCur < 16: at H = 8 each gate would read 8 floats
                 * past its slice and gate 3 past the tensor. nCur is a multiple of 8, so nCur*4 is
                 * always a whole number of 32-byte blocks and the exact length is expressible.
                 * The BT pad beyond nCur may then hold stale L1 bytes. That is harmless and not an
                 * oversight: Mmad's n is CeilAlign(nCur, 16) to match the L0C footprint, so the pad
                 * columns are computed but the drain is given the REAL nCur and never reads them --
                 * the same arrangement as the M pad row that MmadM's floor of 2 produces. */
                SingleLayerLstmCube::CopyInFlat<float>(bl1, bGM[wCol], nCur);
                SingleLayerLstmSync::WaitMte2ToMte1();
                SingleLayerLstmCube::LoadBiasToBT(bt, bl1, nCur);

                for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                    const uint32_t k0 = kb * L.kChunk;
                    /* THE LAST K BLOCK MAY BE SHORT, and every extent below takes `kCur` rather
                     * than kChunk for it. The L1 and L0B tiles are still allocated at the full
                     * kChunk, so the rows past kCur hold whatever was there -- Mmad is given the
                     * real k and never reads them, the same arrangement the N tail already uses. */
                    const uint32_t kCur = (L.inSize - k0 < L.kChunk) ? (L.inSize - k0) : L.kChunk;
                    if (!L.aResident) {
                        LoadATile(a1, xGM, t0, tc, k0, kCur, blockBase, L);
                        SingleLayerLstmSync::WaitMte2ToMte1();
                    }
                    /* w rows [kb*kChunk, +kChunk), columns [g*H + nOff, +nCur). A row range of an
                     * [I+H, 4H] matrix -- contiguous rows, stride 4H. */
                    SingleLayerLstmCube::CopyInNd2Nz<float>(b1, wGM[k0 * gw + wCol], kCur, nCur, gw, L.kChunk);
                    SingleLayerLstmSync::WaitMte2ToMte1();
                    /* L.m, not mNow: SplitA derives its srcStride from the `m` it is given, and that
                     * stride belongs to the PARENT L1 tile, which is always allocated for L.m rows.
                     * Handing it a smaller m makes it stride by the wrong amount and read the wrong
                     * rows -- silently. Mmad below is the one that gets the real extent. */
                    const uint32_t aOff =
                        L.aResident ? (SingleLayerLstmCube::CeilAlign(L.m, SingleLayerLstmCube::CUBE_BLOCK) * k0) : 0;
                    SingleLayerLstmCube::SplitA<float>(a2, a1[aOff], L.m, kCur);
                    /* parentK is the ALLOCATED tile height, not kCur: the source strides count
                     * fractals along K of the tile that was laid out, which is kChunk tall. */
                    SingleLayerLstmCube::SplitB<float>(b2, b1, kCur, nCur, L.kChunk);
                    SingleLayerLstmSync::WaitMte1ToM();
                    if (kb == 0) {
                        SingleLayerLstmCube::MmadBias(c, a2, b2, bt, mNow, nCur, kCur); // bias seeds L0C
                    } else {
                        SingleLayerLstmCube::MmadAccum(c, a2, b2, mNow, nCur, kCur);
                    }
                    /* The next k block reuses L0A/L0B, so its MTE1 loads must not overtake this
                     * Mmad's reads. Without this the last block silently wins parts of the earlier
                     * ones. */
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                SingleLayerLstmSync::WaitMToFix();
                /* Not before the FIRST drain of all: nothing has been handed to the AIVs yet, so
                 * there is no round to wait for. Every later drain must wait, or it overwrites a UB
                 * tile the AIVs are still reading -- the V2C round is a write-after-read barrier as
                 * much as a data-ready signal. */
                if (!(ci == 0 && g == 0 && nc == 0)) {
                    SingleLayerLstmSync::CubeWaitVec();
                }
                SingleLayerLstmCube::DrainToUB(cub, c, mNow, nCur, SingleLayerLstmFwd::SPLIT);
                SingleLayerLstmSync::CubeSignalVec();
            }
        }
    }
}

/* Vector half: take each drained gate plane and scatter it into igates[t, row, g*H : (g+1)*H]. */
__aicore__ inline void VectorProject(AscendC::GlobalTensor<float> igGM, uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t tChunks = SingleLayerLstmCube::CeilDiv(L.steps, L.tChunk);
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid;

    for (uint32_t ci = 0; ci < tChunks; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;
        const SingleLayerLstmCube::RowStripe stripe = SingleLayerLstmCube::DrainStripe(mNow, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());

        for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
            for (uint32_t nc = 0; nc < L.nChunks; ++nc) {
                const uint32_t nOff = nc * L.nChunk;
                const uint32_t nCur = (L.hid - nOff < L.nChunk) ? (L.hid - nOff) : L.nChunk;

                SingleLayerLstmSync::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                /* A subcore owning no rows still rides EVERY round: the V2C flag is a barrier and
                 * needs both subcores, or the cube waits forever. The round count is now
                 * tChunks * GATES * nChunks and must match the cube's loop exactly. */
                for (uint32_t i = 0; i < stripe.count; ++i) {
                    const uint32_t row = stripe.base + i; // (r, t) flattened, r-major
                    const uint32_t r = row / L.tChunk;
                    const uint32_t t = row % L.tChunk;
                    if (t >= tc || r >= L.mBlk) {
                        continue; // L0C padding at odd m
                    }
                    AscendC::DataCopy(igGM[((t0 + t) * L.batch + blockBase + r) * gw + g * L.hid + nOff],
                                      cub[i * nCur], nCur);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                if (!(ci == tChunks - 1 && g == SingleLayerLstmFwd::GATES - 1 && nc == L.nChunks - 1)) {
                    SingleLayerLstmSync::VecSignalCube();
                }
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
    SingleLayerLstmSync::CubeWaitVec();
    SingleLayerLstmSync::CubeSignalVec();
}

__aicore__ inline void VectorBoundary()
{
    SingleLayerLstmSync::VecSignalCube();
    SingleLayerLstmSync::VecWaitCube();
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace SingleLayerLstmProj

#endif // OPS_RNN_SINGLE_LAYER_LSTM_PROJ_IMPL_H
