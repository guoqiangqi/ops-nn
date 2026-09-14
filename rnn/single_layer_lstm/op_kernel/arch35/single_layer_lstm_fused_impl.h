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
 * \file single_layer_lstm_fused_impl.h
 * \brief The T == 1 fast path: phases A and B collapsed into ONE GEMM.
 *
 * AT ONE TIMESTEP THERE IS NO RECURRENCE. h_1 depends only on h_0, and h_0 is an INPUT -- so the
 * whole operator is
 *
 *     gates = concat(x[0], h_0) [B, I+H]  @  w [I+H, 4H]  + b
 *
 * followed by the elementwise cell update. That is phase A's GEMM with its K axis extended from I
 * to I+H, and the extension is free: `w` is ALREADY the fused [I+H, 4H] matrix with the hidden rows
 * transposed, so the B operand needs no new addressing at all, and the h_0 columns go into the SAME
 * L1 A-tile the x columns do, at column block I/c0.
 *
 * WHAT IT BUYS. The persistent path keeps all four [H, H] fp32 tiles of W_hh^T resident in L1 for
 * the whole sweep, which bounds hidden_size near 176 whatever T is. This path loads no resident
 * weight, so that bound is simply absent; what is left is phase A's own N axis (one [m, H] L0C tile
 * and one [kChunk, H] L0B tile) and the epilogue's UB planes. Measured over the 500-row forward
 * table, it turns 12 refusals into launches and changes no other row's verdict.
 *
 * WHAT IT DOES NOT DO. The nonlinear epilogue is not reimplemented here: sigmoid / tanh / the cell
 * update are SingleLayerLstmVec::SingleLayerLstmGates, the same call the persistent path's
 * VectorLoop makes, over the same fifteen UB planes of SingleLayerLstmFwd::Layout. So this path
 * inherits that layout's hidden_size ceiling (3648 at fp32, 3904 at 2-byte outputs, at one row per
 * AIV) and cannot exceed it. It also writes the SAME workspace buffers -- hAll, cAll, store -- so
 * phase C, including its seq_length tail zeroing, is untouched and runs unchanged. `igates` is the
 * one workspace region this path never writes: the bias table seeds L0C and the input and hidden
 * halves are summed inside the cube, so there is nothing to hand across.
 *
 * THE K BLOCK MAY HAVE A RAGGED TAIL, and that is the one rule this path relaxes against phase A.
 * See SingleLayerLstmBudget::PickFusedTiling for why I+H cannot be asked for a divisor and why a
 * short last block is free.
 *
 * DTYPE. The h_0 half enters the cube at the CALLER's width, exactly as the x half always has --
 * the persistent path widens W_hh^T to fp32 first because its operand is h_t, a value the kernel
 * itself computed in fp32 and would otherwise round once per step. Here both operands are inputs
 * that were already narrow in GM, so there is nothing to preserve: a narrow product accumulated
 * into an fp32 L0C is exact on values a narrow type can hold. No widening prologue runs.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_FUSED_IMPL_H
#define OPS_RNN_SINGLE_LAYER_LSTM_FUSED_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "vec_helper.h"
#include "sync_helper.h"
#include "single_layer_lstm_layout.h"
#include "single_layer_lstm_proj_impl.h"

/* 命名空间用算子全名 -- 与 SingleLayerLstmFwd / SingleLayerLstmProj 同理, 见 onchip_budget.h 顶上
 * 那段。 */
namespace SingleLayerLstmFused {

/* The L1 / BT layout of one fused pass, expressed in the object PHASE A ALREADY USES rather than in
 * a new one: tChunk == 1 and the K axis is I+H, and everything else -- the A tile's NZ extent, the
 * per-block B tile, the bias slot, the L0C footprint -- is then the same arithmetic the host
 * budgeted with. A second struct here would be a second place for those extents to drift.
 *
 * `steps` is passed as 1 for the same reason; this path exists only at T == 1 and a Layout built
 * with any other value would describe a chunking that never runs. */
template <typename TIn>
__aicore__ inline SingleLayerLstmProj::Layout<TIn> PassLayout(uint32_t mStripe, uint32_t kChunk, uint32_t inSize,
                                                             uint32_t hid, uint32_t batch, uint32_t nWide = 0,
                                                             uint32_t aStream = 0)
{
    return SingleLayerLstmProj::Layout<TIn>(mStripe, 1, kChunk, inSize + hid, hid, batch, 1, nWide, aStream);
}

/* ---------------------------------------------------------------------------------------------
 * SPLIT K: HOW MANY INDEPENDENT ACCUMULATORS THE K SCAN IS BROKEN INTO.
 *
 * THE HARDWARE FACT THIS EXISTS TO WORK AROUND, stated first because everything else follows from
 * it and because it is a property of THIS SILICON, not of this operator:
 *
 *     dav_3510's fp32 Mmad accumulates into L0C WITH A ROUNDING PER k. It does NOT reduce its
 *     k-block internally at higher precision and round once. A K-long scan therefore drifts like
 *     O(K*eps), not like O(sqrt(K)*eps), and `kChunk` -- how many k a single Mmad covers -- has no
 *     effect on the error at all.
 *
 * MEASURED, not assumed. Four host models of the same ten T == 1 rows were scored against the
 * card's own cross_check `mare` (census/seqmodel.py, res-final.jsonl):
 *
 *     model                                    pearson r   median |card/model - 1|
 *     blas      numpy fp32 matmul, blocked       0.117           1.11
 *     gates64   exact gates, epilogue only       0.277           2.41
 *     seq16     exact reduction inside a         0.701           1.50
 *               16-wide k block, then accumulate
 *     seq       ONE fp32 add per k               0.817           0.15
 *
 * `seq` reproduces idx466 to three decimals (2.020 vs 2.020) and nine of ten rows inside 30%. The
 * counter-example is what makes it evidence rather than a fit: `seq16` differs from `seq` by a
 * FACTOR OF 2.5 on idx017 (0.986 vs 2.543) and the card sits at 3.213, i.e. on `seq`. An Mmad that
 * reduced its k-block without rounding would have put the card near `seq16`, and it is not there --
 * and this path already ran idx017 with kChunk = 112, so the block was wide enough for the two
 * models to separate. It also explains why long-K shapes are natively noisier here than on a
 * blocked-BLAS competitor: `blas` correlates with the card at r = 0.117, i.e. not at all.
 *
 * WHAT THE SPLIT COSTS, WHICH IS WHY P IS NOT UNBOUNDED. The AIV owns one accumulator plane per
 * gate and has no room for P/2 more, so partials are combined SEQUENTIALLY as they arrive: P-1
 * additions, each rounding at the magnitude of the running total. With W = K/P terms per slice and
 * iid terms of scale sigma, a rounding at step j of a slice is ~ u*sigma*sqrt(j), and the j-th fold
 * rounds at ~ u*sigma*sqrt(jW):
 *
 *     within a slice, over P slices   u*sigma*sqrt(P)*W/sqrt(2) = u*sigma*K/sqrt(2P)   falls with P
 *     the sequential fold             u*sigma*sqrt(W*P(P-1)/2)  = u*sigma*sqrt(K(P-1)/2) rises
 *
 * The per-rounding constant u is the same on both sides and cancels. Setting them equal gives
 * K = P(P-1), i.e. **P ~ sqrt(K)**, which is the rule below.
 *
 * MORE SPLITTING IS NOT MONOTONICALLY BETTER, and the model says so in both directions -- with a
 * pairwise-tree fold idx017 reads 1.740 at P=4, 1.187 at P=8 and 2.294 (a FAILURE) at P=16, and
 * idx460 reads 2.418 (failing) at P=2 and P=4, 1.030 at P=8, 1.370 at P=16. Anyone raising the cap
 * below should expect rows to get worse, not better.
 *
 * THE C0 CEILING IS NOT A TUNING CHOICE. A slice boundary reaches the A tile as
 * `SplitA(a2, a1[aLay.ColBlock(k0 / c0)], ...)`, so every slice must start on an NZ column block:
 * slices are whole c0 blocks and P can never exceed CeilDiv(K, c0). At I=5 H=39 (idx460) the padded
 * K is 48 and c0 is 8, so SIX slices exist at fp32 and no more, whatever the formula asks for.
 * ------------------------------------------------------------------------------------------- */
/* A CAP ON THE ROUND COUNT, AND IT IS A COST DECISION TAKEN ON A PLATEAU. Every slice past the
 * first costs one cross-core handshake per stripe AND one extra L0C -> UB drain per gate, and
 * sqrt(K) reaches 181 at the largest K this path admits, so the cost is linear in the cap and
 * unbounded without one.
 *
 * 8 RATHER THAN 16 BECAUSE THE ACCURACY IS FLAT BETWEEN THEM AND THE COST IS NOT. Scored on the ten
 * T == 1 rows (census/seqmodel.py `auto8` / `auto16`), the cap of 16 is better on six rows, worse on
 * two and identical on two -- i.e. inside the model's own fidelity, which is a median 15% against
 * the card on a MAX statistic. The cost difference is not inside anything: above kFull = 256 the cap
 * of 16 doubles both the round count and the drain traffic. Take the cheap end of a plateau.
 *
 * DO NOT RAISE THIS TO MAKE ONE ROW PASS. The two caps disagree on idx476 (K = 80, so P = 8 against
 * P = 9) by 1.608 against 2.159 -- one P apart, one side of the gate each. That is the max-element
 * lottery, not a trend, and tuning against it is aiming at the criterion rather than at the error. */
constexpr uint32_t MAX_K_SPLIT = 8;

__aicore__ inline uint32_t PickKSplit(uint32_t kFull, uint32_t c0)
{
    if (kFull == 0 || c0 == 0) {
        return 1;
    }
    /* round(sqrt(kFull)) in integers: p is the largest with (p - 1/2)^2 <= kFull, i.e. with
     * (2p-1)^2 <= 4*kFull. No <cmath>, no float, and exact at every half-integer boundary. */
    uint32_t p = 1;
    while (p < MAX_K_SPLIT && (2 * (p + 1) - 1) * (2 * (p + 1) - 1) <= 4 * kFull) {
        ++p;
    }
    /* AND THE C0 CEILING, which is the one that actually binds on the short-K shapes. */
    const uint32_t blocks = SingleLayerLstmCube::CeilDiv(kFull, c0);
    return (p > blocks) ? blocks : p;
}

/* First k of slice `sp` of `split`, in elements: whole c0 blocks, balanced by integer division so
 * no slice is left with a single block while the others carry many. */
__aicore__ inline uint32_t SplitBegin(uint32_t sp, uint32_t split, uint32_t kFull, uint32_t c0)
{
    const uint32_t blocks = SingleLayerLstmCube::CeilDiv(kFull, c0);
    const uint32_t k = (sp * blocks / split) * c0;
    return (k > kFull) ? kFull : k;
}

/* ONE EXPRESSION, TWO CORES. The slice count is the round count of a cross-core barrier, so the AIC
 * and the AIVs disagreeing about it is not a wrong number -- it is a DEADLOCK, and a deadlocked
 * kernel cannot report. Both halves take it from here, called at the same call site. */
template <typename TIn>
__aicore__ inline uint32_t FusedKSplit(uint32_t inSize, uint32_t hid)
{
    return PickKSplit(inSize + hid, SingleLayerLstmProj::Layout<TIn>::C0IN);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half.
 *
 * SYNC: ONE ROUND PER K SLICE, AND THE AIV LEADS -- the same protocol
 * SingleLayerLstmFwd::CubeLoop has at T == 1, only run kSplit times per stripe instead of once, so
 * the barrier count is nStripe * kSplit on both sides and no new protocol is introduced.
 *   AIV   VecSignalCube -> VecWaitCube -> fold slice sp into the four gate planes
 *                       -> after the last slice, run the epilogue
 *   AIC   CubeWaitVec   -> per gate: accumulate slice sp's k blocks into L0C, drain to that gate's
 *                          plane -> CubeSignalVec
 * The wait at the top of the round is what stops this round's drain from landing on the planes the
 * AIVs are still reading from the previous one; it is a write-after-read barrier as much as a
 * data-ready signal. At kSplit == 1 this is exactly the loop that was here before.
 *
 * ONE L0C TILE, GATES SERIALISED -- phase A's arrangement, not CubeLoop's four. Four live tiles at
 * this M would cost 4x the L0C and the N axis is already what binds this path; a PipeBarrier and a
 * FIX -> M wait per gate buy that back. The four DESTINATION planes are still separate, because the
 * epilogue wants all four gates at once.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void CubeFused(AscendC::GlobalTensor<TIn> xGM, AscendC::GlobalTensor<TIn> wGM,
                                 AscendC::GlobalTensor<float> bGM, AscendC::GlobalTensor<TIn> h0GM,
                                 uint32_t blockBase, uint32_t mBlk, uint32_t inSize,
                                 const SingleLayerLstmProj::Layout<TIn>& L, const SingleLayerLstmFwd::Layout& UL)
{
    AscendC::LocalTensor<TIn> a1(AscendC::TPosition::A1, 0, L.a1Elems);
    AscendC::LocalTensor<TIn> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasL1Off, SingleLayerLstmCube::BtElems(L.nWide));
    AscendC::LocalTensor<TIn> a2(AscendC::TPosition::A2, 0, L.a1Elems);
    AscendC::LocalTensor<TIn> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, L.btOff, SingleLayerLstmCube::BtElems(L.nWide));

    const uint32_t c0 = SingleLayerLstmProj::Layout<TIn>::C0IN;
    const uint32_t kFull = L.inSize; // == inSize + hid, by construction in PassLayout
    /* Same function, same arguments as the AIVs' FusedKSplit(I, H) at the call site -- L.inSize IS
     * I + H here (PassLayout) and c0 is the same C0IN. The two must agree or the barrier deadlocks. */
    const uint32_t kSplit = PickKSplit(kFull, c0);
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid; // row stride of w, in elements
    const uint32_t nStripe = SingleLayerLstmFwd::NumStripes(mBlk, L.mStripe);
    /* The shared A tile as a layout rather than as an offset expression: the h_0 half starts at
     * column block inSize/c0, and `inSize % c0 == 0` -- which the host checks -- is exactly what
     * makes that a block boundary instead of a collision inside one. Same argument RowStripe makes
     * for two writers sharing an NZ tile by column. */
    const SingleLayerLstmCube::NzLayout aLay(L.m, kFull, c0, L.m);

    /* THE N BLOCK. One pass computes columns [n0, n0+ncNow) of all four gates; at nWide == hid this
     * is one iteration over the whole gate and every expression below is the one that was here.
     * The AIVs derive the same count from the same function at their own call site -- the loop count
     * is a BARRIER ROUND COUNT, so a disagreement is a deadlock, not a wrong number. */
    const uint32_t nChunks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);

    for (uint32_t si = 0; si < nStripe; ++si) {
        /* Rows this pass really carries. THE CUBE STILL COMPUTES L.m OF THEM, for the reason
         * SingleLayerLstmProj::CubeProject states at its own stripe loop: SplitA's geometry follows
         * the `m` it is given, and a short Mmad over a tile laid out for L.m strides wrong. What the
         * tail pass does instead is not LOAD the rows it does not own. */
        const uint32_t rowsNow = SingleLayerLstmFwd::StripeRows(mBlk, L.mStripe, si);
        const uint32_t rowBase = blockBase + si * L.mStripe;

        for (uint32_t ni = 0; ni < nChunks; ++ni) {
            const uint32_t n0 = ni * L.nWide;
            const uint32_t ncNow = SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni);

            /* ONE ROUND PER SLICE, not per stripe. The AIVs ride every one of them (see VectorFused),
             * and the count on the two sides is nStripe * nChunks * kSplit either way -- kSplit and
             * nChunks are both derived from shape on both sides, never passed, so the two cannot
             * disagree. */
            for (uint32_t sp = 0; sp < kSplit; ++sp) {
                const uint32_t kBeg = SplitBegin(sp, kSplit, kFull, c0);
                const uint32_t kEnd = SplitBegin(sp + 1, kSplit, kFull, c0);

                /* FIRST, and on EVERY round including the first: the AIVs lead, so this is answered
                 * immediately at si == 0, and from then on it is what stops this round's drain from
                 * landing on planes the AIVs are still reading. It also ends in a full pipe barrier,
                 * which is what orders the previous stripe's SplitA reads of the A tile before the
                 * reload below. */
                SingleLayerLstmSync::CubeWaitVec();

                /* THE RESIDENT A TILE IS LOADED ONCE PER STRIPE, NOT ONCE PER SLICE AND NOT ONCE PER
                 * N BLOCK -- every slice and every gate reads a column range of the SAME tile, and
                 * nothing between the rounds writes it. Reloading it per round would multiply this
                 * path's GM traffic by kSplit*nChunks for no change in any number.
                 * T == 1, so one batch row's whole input is contiguous in x and consecutive rows are
                 * I apart -- the entire stripe is ONE Nd2Nz, where phase A needs one per row per
                 * chunk. */
                if (L.aStream == 0 && ni == 0 && sp == 0) {
                    SingleLayerLstmCube::CopyInNd2Nz<TIn>(a1, xGM[rowBase * inSize], rowsNow, inSize, inSize, L.m);
                    SingleLayerLstmCube::CopyInNd2Nz<TIn>(a1[aLay.ColBlock(inSize / c0)], h0GM[rowBase * L.hid],
                                                          rowsNow, L.hid, L.hid, L.m);
                    SingleLayerLstmSync::WaitMte2ToMte1();
                }

                for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
                    /* THE BIAS SEEDS SLICE 0 AND NOTHING ELSE. Every later slice starts from its own
                     * product (MmadPlain), and the AIV adds the slices together -- so the bias enters
                     * the sum exactly once. Seeding it per slice would add it kSplit times, which is
                     * a wrong ANSWER rather than a wrong error, and is not caught by any capacity
                     * check. The N block does NOT reopen that: each block's bias is a disjoint column
                     * range of the same row, so every element of `b` still enters exactly once.
                     *
                     * EXACTLY `ncNow` ELEMENTS FROM GM, not BtElems(ncNow): gate g owns only H floats
                     * of `b[4H]`, and the padded count walks off the end for every gate whenever
                     * H < 16. The BT pad beyond the block may hold stale L1 bytes, which is harmless
                     * -- Mmad's n is CeilAlign(ncNow, 16) and the drain is given the real width.
                     * Same arrangement as phase A. */
                    if (sp == 0) {
                        SingleLayerLstmCube::CopyInFlat<float>(bl1, bGM[g * L.hid + n0], ncNow);
                        SingleLayerLstmSync::WaitMte2ToMte1();
                        SingleLayerLstmCube::LoadBiasToBT(bt, bl1, ncNow);
                    }

                    for (uint32_t k0 = kBeg; k0 < kEnd; k0 += L.kChunk) {
                        /* THE LAST BLOCK MAY BE SHORT. Mmad's k is honoured exactly and pad lanes do
                         * not contribute (the K tail note in cube_helper.h), and the B tile is
                         * re-loaded from GM at this block's own height, so its NZ layout and SplitB's
                         * parent stride agree. This is the ragged tail PickProjTiling declines to
                         * carry; it is why the fused K axis does not have to divide anything -- and
                         * now neither does a slice. A slice is a whole number of c0 blocks but need
                         * not be a multiple of kChunk. */
                        const uint32_t kc = (kEnd - k0 < L.kChunk) ? (kEnd - k0) : L.kChunk;

                        /* THE STREAMED A TILE, AND WHY IT IS TWO LOADS RATHER THAN ONE. The fused K
                         * axis is the CONCATENATION of x [B, I] and init_h [B, H], two separate
                         * tensors -- the resident arm hides that by laying both halves into one tile
                         * once, but a per-block tile may straddle the join. `inSize % c0 == 0` (the
                         * host checks it) and every k0 is a multiple of c0, so the join always lands
                         * on a COLUMN BLOCK boundary of this tile and the two halves never write into
                         * the same block. Each half is skipped when this block does not reach it. */
                        if (L.aStream != 0) {
                            if (k0 < inSize) {
                                const uint32_t nx = (inSize - k0 < kc) ? (inSize - k0) : kc;
                                SingleLayerLstmCube::CopyInNd2Nz<TIn>(a1, xGM[rowBase * inSize + k0], rowsNow, nx,
                                                                      inSize, L.m);
                            }
                            if (k0 + kc > inSize) {
                                const uint32_t hBeg = (k0 > inSize) ? k0 : inSize; // first k of the h_0 half
                                SingleLayerLstmCube::CopyInNd2Nz<TIn>(a1[aLay.ColBlock((hBeg - k0) / c0)],
                                                                      h0GM[rowBase * L.hid + (hBeg - inSize)], rowsNow,
                                                                      k0 + kc - hBeg, L.hid, L.m);
                            }
                            SingleLayerLstmSync::WaitMte2ToMte1();
                        }

                        /* w rows [k0, k0+kc), columns [g*H + n0, +ncNow) -- a row range of the fused
                         * [I+H, 4H], cut to this N block. The x half and the h_0 half are the same
                         * matrix here, so no block boundary has to land on I. */
                        SingleLayerLstmCube::CopyInNd2Nz<TIn>(b1, wGM[k0 * gw + g * L.hid + n0], kc, ncNow, gw, kc);
                        SingleLayerLstmSync::WaitMte2ToMte1();
                        /* L.m, not rowsNow: SplitA's srcStride belongs to the PARENT L1 tile, which
                         * is always laid out for L.m rows. Mmad below gets the real extent.
                         * The STREAMED tile holds this block and nothing else, so its slice starts at
                         * offset 0 -- the same reason CubeLoop passes 0 to SplitBK when it streams. */
                        SingleLayerLstmCube::SplitA<TIn>(a2, (L.aStream != 0) ? a1 : a1[aLay.ColBlock(k0 / c0)], L.m,
                                                         kc);
                        SingleLayerLstmCube::SplitB<TIn>(b2, b1, kc, ncNow);
                        SingleLayerLstmSync::WaitMte1ToM();
                        if (k0 != kBeg) {
                            SingleLayerLstmCube::MmadAccum(c, a2, b2, L.m, ncNow, kc);
                        } else if (sp == 0) {
                            SingleLayerLstmCube::MmadBias(c, a2, b2, bt, L.m, ncNow, kc); // bias seeds L0C
                        } else {
                            SingleLayerLstmCube::MmadPlain(c, a2, b2, L.m, ncNow, kc); // this slice alone
                        }
                        /* The next k block reuses L0A/L0B, so its MTE1 loads must not overtake this
                         * Mmad's reads. Without this the last block silently wins parts of the earlier
                         * ones. On the streamed arm it covers the A tile in L1 as well: the next
                         * block's MTE2 must not land on bytes this SplitA is still reading. */
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    SingleLayerLstmSync::WaitMToFix();
                    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, UL.cub[g], UL.cubElems);
                    SingleLayerLstmCube::DrainToUB(cub, c, L.m, ncNow, SingleLayerLstmFwd::SPLIT);
                    /* The NEXT gate re-seeds this same L0C tile. Without this the seed can overtake
                     * the drain's read and gate g comes back holding gate g+1's product. */
                    SingleLayerLstmSync::WaitFixToM();
                }
                SingleLayerLstmSync::CubeSignalVec();
            }
        }
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. One step, so there is no loop over time and no feedback to L1 -- but everything
 * else is VectorLoop's body verbatim, down to which plane holds what, because it IS the same
 * epilogue and the archive it writes is the one lstm_grad reads back.
 *
 * THE GATE PLANES ARRIVE ALREADY SUMMED. The cube accumulated the x half, the h_0 half and the bias
 * into one L0C tile, so there is no igates load and no Add here -- the two lines VectorLoop spends
 * on that are exactly what the fusion removes.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void VectorFused(uint32_t blockBase, uint32_t mBlk, AscendC::GlobalTensor<TIn> h0GM,
                                   AscendC::GlobalTensor<TIn> c0GM, AscendC::GlobalTensor<float> hAllGM,
                                   AscendC::GlobalTensor<float> cAllGM, AscendC::GlobalTensor<float> storeGM,
                                   AscendC::GlobalTensor<TIn> coGM, uint32_t kSplit,
                                   const SingleLayerLstmFwd::Layout& L)
{
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> cc(AscendC::TPosition::VECCALC, L.cc, L.plane);
    AscendC::LocalTensor<float> hh(AscendC::TPosition::VECCALC, L.hh, L.plane);
    AscendC::LocalTensor<float> co(AscendC::TPosition::VECCALC, L.co, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.mskElems);
    AscendC::LocalTensor<TIn> nstage(AscendC::TPosition::VECCALC, L.nbuf, L.plane);
    /* `cubElems` is `plane` on this path -- one chunk per round, folded before the next -- and is
     * read from the Layout rather than assumed, so the drain area has one description. */
    AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.cubElems);
    AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.cubElems);
    AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.cubElems);
    AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.cubElems);

    const uint32_t nStripe = SingleLayerLstmFwd::NumStripes(mBlk, L.m);
    /* Same function, same two extents as CubeFused's own nChunks. It is a BARRIER ROUND COUNT, so
     * the two halves disagreeing is a deadlock rather than a wrong number -- which is why neither
     * side is told it and both derive it. */
    const uint32_t nChunks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);

    for (uint32_t si = 0; si < nStripe; ++si) {
        /* The partition is the FULL L.m -- the drain split by that -- and only the count is cut down
         * to the rows a tail stripe really carries. See DrainStripeClamped. */
        const uint32_t rowsNow = SingleLayerLstmFwd::StripeRows(mBlk, L.m, si);
        const SingleLayerLstmCube::RowStripe stripe =
            SingleLayerLstmCube::DrainStripeClamped(L.m, rowsNow, SingleLayerLstmFwd::SPLIT,
                                                    AscendC::GetSubBlockIdx());
        const uint32_t gRow = blockBase + si * L.m + stripe.base; // GLOBAL row this AIV starts at

        /* THE N BLOCK, AND WHY THE EPILOGUE MAY BE CUT THIS WAY. The cell update is elementwise in
         * the hidden index -- column j of c_t and h_t reads column j of the four gates and nothing
         * else -- so a pass over a COLUMN RANGE produces exactly the columns a full-width pass would,
         * bit for bit. At nWide == hid this is one iteration and every line below is the one that was
         * here. See SingleLayerLstmFwd::Layout::nWide. */
        for (uint32_t ni = 0; ni < nChunks; ++ni) {
            const uint32_t n0 = ni * L.nWide;
            const uint32_t ncNow = SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni);
            const uint32_t work = stripe.count * ncNow;
            /* The block's own corner in every [.., B, H] plane: row gRow, column n0. The planes are
             * H apart per row, so `L.hid` is the PITCH and `ncNow` the width -- two numbers where a
             * full-width pass needed one. */
            const uint32_t rowOff = gRow * L.hid + n0;

            /* ONE ROUND PER K SLICE. The cube hands over slice `sp` of all four gates, this core
             * folds it into the running gate planes, and the next VecSignalCube is what releases the
             * cube to overwrite the drain destinations -- so the fold has to have landed before we
             * get there.
             *
             * THE SEQUENTIAL FOLD IS THE DESIGN, NOT A SHORTCUT. A pairwise tree would round only
             * log2(kSplit) times instead of kSplit-1, but it needs kSplit/2 more planes of this width
             * and SingleLayerLstmFwd::Layout has none to give -- all fifteen are live. The cost is
             * already priced into PickKSplit, which is why P ~ sqrt(K/6) and not larger. */
            for (uint32_t sp = 0; sp < kSplit; ++sp) {
                SingleLayerLstmSync::VecSignalCube();
                SingleLayerLstmSync::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                /* A subcore owning no rows still had to ride EVERY round: the V2C flag is a barrier
                 * and needs both subcores, or the cube waits forever. `continue` here continues the
                 * SLICE loop, so the remaining rounds are still ridden; only the WORK is skipped. */
                if (stripe.count == 0) {
                    continue;
                }
                if (sp == 0) {
                    /* Out of the drain destinations and into the accumulators. */
                    AscendC::DataCopy(gi, u0, work);
                    AscendC::DataCopy(gf, u1, work);
                    AscendC::DataCopy(gg, u2, work);
                    AscendC::DataCopy(go, u3, work);
                } else {
                    AscendC::Add(gi, gi, u0, work);
                    AscendC::Add(gf, gf, u1, work);
                    AscendC::Add(gg, gg, u2, work);
                    AscendC::Add(go, go, u3, work);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* `continue` on the N loop, not a break out of the stripe: the remaining N blocks each
             * carry their own kSplit rounds and this subcore must ride all of them. */
            if (stripe.count == 0) {
                continue;
            }

            /* c_0 and h_0, fp32 from here on whatever the caller's width is. h_0 is read a second
             * time here -- the cube read it as a GEMM operand -- because slot 0 of the [T+1, B, H]
             * history is part of the workspace contract the backward takes h_prev from. */
            SingleLayerLstmVec::WidenRowsFromGm<TIn>(hh, nstage, h0GM[rowOff], stripe.count, ncNow, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            SingleLayerLstmVec::WidenRowsFromGm<TIn>(cc, nstage, c0GM[rowOff], stripe.count, ncNow, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            SingleLayerLstmVec::RowsToGm(hAllGM[rowOff], hh, stripe.count, ncNow, L.hid);
            SingleLayerLstmVec::RowsToGm(cAllGM[rowOff], cc, stripe.count, ncNow, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();

            // c <- f*c + i*j, h <- o*tanhc, co <- tanh(c). The bias is already inside the gate planes.
            SingleLayerLstmVec::SingleLayerLstmGates(gi, gf, gg, go, cc, hh, co, t1, t2, t3, msk, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            const uint32_t sOff = gRow * SingleLayerLstmFwd::GATES * L.hid; // step 0 of igates / store
            const uint32_t oOff = (L.mAll + gRow) * L.hid + n0;             // history slot 1
            SingleLayerLstmVec::RowsToGm(hAllGM[oOff], hh, stripe.count, ncNow, L.hid);
            SingleLayerLstmVec::RowsToGm(cAllGM[oOff], cc, stripe.count, ncNow, L.hid);
            SingleLayerLstmFwd::StoreGatePlane(storeGM[sOff], gi, stripe.count, L.hid, 0, ncNow, n0);
            SingleLayerLstmFwd::StoreGatePlane(storeGM[sOff], gf, stripe.count, L.hid, 1, ncNow, n0);
            SingleLayerLstmFwd::StoreGatePlane(storeGM[sOff], gg, stripe.count, L.hid, 2, ncNow, n0);
            SingleLayerLstmFwd::StoreGatePlane(storeGM[sOff], go, stripe.count, L.hid, 3, ncNow, n0);
            /* `tanhc` goes straight to its output, as it does on the persistent path; phase C's
             * ClearTanhcTail is what zeroes it when seq_length is 0. The narrowing happens INSIDE
             * NarrowRowsToGm rather than before it, so that a chunked pass casts one row at a time
             * into a staging plane at offset 0 -- see the alignment note in vec_helper.h. */
            SingleLayerLstmVec::NarrowRowsToGm<TIn>(coGM[rowOff], nstage, co, stripe.count, ncNow, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace SingleLayerLstmFused

#endif // OPS_RNN_SINGLE_LAYER_LSTM_FUSED_IMPL_H
