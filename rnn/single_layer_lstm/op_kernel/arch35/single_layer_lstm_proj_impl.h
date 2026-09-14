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
 * AND STRIPED THE SAME WAY. A cluster that owns more rows than it can hold on chip runs them in
 * passes of `mStripe`, here as in phase B -- the same number, from the same TilingData field. Phase
 * A striping on a different figure would either count its budget against rows phase B never holds,
 * or hand phase B a projection for rows it is not about to recur over.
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
 * L0B's 64 KB. `kChunk` steps by C0 and NEED NOT DIVIDE I: the last block is short, and every extent
 * downstream reads that block's own `kc` rather than `kChunk` -- see the loop below and
 * op_host/arch35/single_layer_lstm_budget.h.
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
template <typename TIn>
struct Layout {
    static constexpr uint32_t C0IN = SingleLayerLstmCube::C0<TIn>();

    uint32_t mStripe, tChunk, kChunk, inSize, hid, batch, steps;
    uint32_t m; // rows in one chunk = tChunk * mStripe
    /* THE N BLOCK: columns of ONE gate this pass computes. `hid` on phase A and on every fused shape
     * whose whole gate fits, which is what keeps this field inert -- see SingleLayerLstmFwd::Layout,
     * where the same number sizes the epilogue's planes, and SingleLayerLstmBudget::PickFusedNWide,
     * which is the one place it is chosen. It moves `bElems`, `cElems`, `plane` and the bias table,
     * i.e. every extent whose N axis is the gate's width. */
    uint32_t nWide;
    /* 1 when the A tile is NOT resident in L1 for the whole pass: it holds ONE k block and is
     * re-read per block. The fused K axis is I+H, which reaches 32768 -- and at the floor stripe
     * (CeilAlign(m, 16) == 16) a whole fp32 A tile is then 2 MB against L1's 512 KB, so a shape that
     * big has no resident arm at any stripe. Zero on phase A and on every shape whose tile fits,
     * where the load stays hoisted out of the k loop exactly as it was. */
    uint32_t aStream;
    uint32_t a1Elems, bElems, cElems;
    uint32_t rowsMax, plane;
    uint32_t bOff, biasL1Off, btOff; // L1 / BT offsets
    uint32_t cubOff;                 // UB
    uint32_t l1Bytes, ubBytes;

    /* `mStripeIn` is the rows the cluster holds ON CHIP at once, not the rows it owns: phase A is
     * chunked the same way phase B is, or the two would disagree about how much of the batch is
     * resident and the budget would be counted against the wrong M. See
     * single_layer_lstm_layout.h. */
    __aicore__ inline Layout(uint32_t mStripeIn, uint32_t tcIn, uint32_t kcIn, uint32_t iIn, uint32_t hIn,
                             uint32_t bIn, uint32_t tIn, uint32_t nWideIn = 0, uint32_t aStreamIn = 0)
        : mStripe(mStripeIn), tChunk(tcIn), kChunk(kcIn), inSize(iIn), hid(hIn), batch(bIn), steps(tIn),
          m(tcIn * mStripeIn), nWide((nWideIn == 0 || nWideIn > hIn) ? hIn : nWideIn), aStream(aStreamIn)
    {
        const uint32_t c0 = C0IN;
        /* [m, I] whole, or [m, kChunk] when the tile is streamed a block at a time. The STREAMED
         * extent is also the L0A slice's, which is why the streamed arm needs no second number. */
        a1Elems = SingleLayerLstmCube::CeilDiv(aStream ? kChunk : inSize, c0) *
                  SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        bElems = SingleLayerLstmCube::CeilDiv(nWide, c0) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * c0; // [kChunk, nWide]
        /* L0C is fp32 whatever the operands are, so its extent is aligned to CUBE_BLOCK on both
         * axes and does NOT follow C0IN. */
        cElems = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(nWide, SingleLayerLstmCube::CUBE_BLOCK);
        rowsMax = SingleLayerLstmCube::DrainRowsMax(m, SingleLayerLstmFwd::SPLIT);
        plane = rowsMax * nWide;

        SingleLayerLstmCube::Bump l1;
        l1.TakeT<TIn>(a1Elems); // A tile at offset 0
        bOff = l1.TakeT<TIn>(bElems);
        /* The bias is fp32 in the operator's own signature, not the caller's width. The bias table
         * takes fp32 and nothing else (SingleLayerLstmCube::LoadBiasToBT), and `b` is [4H] -- small
         * enough that converting it once at the aclnn level costs less than a cross-core widening
         * round inside the phase A handshake would. See the note on `b` in single_layer_lstm_def.cpp.
         * ITS WIDTH IS `nWide`, NOT `hid`: the table is 4 KB and holds one gate's row, so a gate
         * wider than 1024 floats does not fit one -- and the N block is what makes the SLICE fit
         * (SingleLayerLstmCube::BtFits carries the sweep that measured that boundary). */
        biasL1Off = l1.TakeT<float>(SingleLayerLstmCube::BtElems(nWide));
        l1Bytes = l1.cur;

        SingleLayerLstmCube::Bump bt;
        btOff = bt.TakeT<float>(SingleLayerLstmCube::BtElems(nWide));

        SingleLayerLstmCube::Bump ub;
        cubOff = ub.TakeT<float>(plane);
        ubBytes = ub.cur;
    }
};

/* Cube half. `xGM` is [T, B, I] and `wGM` the fused [I+H, 4H], both at the caller's width, of which
 * only the first I rows of w are ours. `bGM` is [4H] and is fp32 whatever the caller's width is. */
template <typename TIn>
__aicore__ inline void CubeProject(AscendC::GlobalTensor<TIn> xGM, AscendC::GlobalTensor<TIn> wGM,
                                   AscendC::GlobalTensor<float> bGM, uint32_t blockBase, uint32_t mBlk,
                                   const Layout<TIn>& L)
{
    AscendC::LocalTensor<TIn> a1(AscendC::TPosition::A1, 0, L.a1Elems);
    AscendC::LocalTensor<TIn> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasL1Off, SingleLayerLstmCube::BtElems(L.nWide));
    AscendC::LocalTensor<TIn> a2(AscendC::TPosition::A2, 0, L.a1Elems);
    AscendC::LocalTensor<TIn> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, L.btOff, SingleLayerLstmCube::BtElems(L.nWide));
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = SingleLayerLstmCube::CeilDiv(L.steps, L.tChunk);
    /* CeilDiv, NOT `inSize / kChunk`. The K block no longer has to divide input_size -- see
     * SingleLayerLstmBudget::PickProjTiling -- and an exact division there would SILENTLY DROP the
     * last, short block's columns: the loop would run one block too few, every element of igates
     * would be missing that block's contribution, and nothing would report it. */
    const uint32_t kBlocks = SingleLayerLstmCube::CeilDiv(L.inSize, L.kChunk);
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid; // row stride of w, in elements
    const uint32_t nStripe = SingleLayerLstmFwd::NumStripes(mBlk, L.mStripe);
    /* THE N BLOCK. One pass computes columns [n0, n0+ncNow) of one gate, and it is the N extent of
     * the bias table, the L0B tile, the L0C tile and the drained UB plane at once. At
     * nWide == hid this runs once at the full width and every line below is the line that was here.
     * The vector half derives the same count from the same two extents at its own call site -- the
     * round count is a BARRIER count, so a disagreement is a deadlock, not a wrong number. */
    const uint32_t nBlocks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);

    for (uint32_t si = 0; si < nStripe; ++si) {
        /* Rows this pass really carries. THE CUBE STILL COMPUTES L.m OF THEM: Mmad's L0A geometry is
         * derived from the `m` it is handed, so a short Mmad over a tile SplitA laid out for L.m would
         * stride by the wrong number of fractals and return wrong numbers silently. What the tail pass
         * does instead is not LOAD the rows it does not own -- reading x past the batch would be a real
         * out-of-bounds GM access at the end of the last cluster -- and leave the pad rows holding the
         * previous stripe's x. Their products are computed and never drained: VectorProject skips them
         * by this same `rowsNow`. */
        const uint32_t rowsNow = SingleLayerLstmFwd::StripeRows(mBlk, L.mStripe, si);
        const uint32_t rowBase = blockBase + si * L.mStripe;
        for (uint32_t ci = 0; ci < nChunk; ++ci) {
            const uint32_t t0 = ci * L.tChunk;
            const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
            const uint32_t mNow = tc * L.mStripe;

            /* A tile: one CopyInNd2Nz per batch row, laying that row's `tc` timesteps contiguously at
             * NZ row offset r*tChunk. Consecutive timesteps of one row are B*I apart in x. */
            for (uint32_t r = 0; r < rowsNow; ++r) {
                /* THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM. Inside a C0 block, row i
                 * sits at i*c0 -- which is why SingleLayerLstmCube::NzLayout::ColBlock multiplies by c0 as well. Writing
                 * r*tChunk here (a ROW count used as an ELEMENT offset) overlaps every batch row onto
                 * the first 1/c0 of its slot: it builds fine, runs fine, and the projection comes out
                 * wrong by O(1). */
                SingleLayerLstmCube::CopyInNd2Nz<TIn>(a1[r * L.tChunk * Layout<TIn>::C0IN], xGM[(t0 * L.batch + rowBase + r) * L.inSize], tc,
                                       L.inSize, L.batch * L.inSize, L.m);
            }
            SingleLayerLstmSync::WaitMte2ToMte1();

            for (uint32_t ni = 0; ni < nBlocks; ++ni) {
                const uint32_t n0 = ni * L.nWide;
                const uint32_t ncNow = SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni);
                for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
                    /* EXACTLY `ncNow` ELEMENTS FROM GM, NOT SingleLayerLstmCube::BtElems(L.nWide). The
                     * bias-table burst is 64-byte granular, so the L1 tile and the BT slot are both
                     * allocated at BtElems(nWide) -- but the SOURCE is `b[4H]`, where gate g owns only H
                     * floats. Using the padded count as the read length walks off the end of `b` for
                     * every gate whenever H*4 < 64, i.e. H < 16: at H = 8 each gate reads 8 floats past
                     * its slice, and gate 3 reads past the tensor. H and every block width are multiples
                     * of 8, so the exact length is always a whole number of 32-byte blocks.
                     * The BT pad beyond the block may then hold stale L1 bytes. That is harmless and not
                     * an oversight: Mmad's n is CeilAlign(ncNow, 16) to match the L0C footprint, so the
                     * pad columns are computed but the drain is given the REAL width and never reads
                     * them -- the same arrangement as the M pad row that MmadM's floor of 2 produces. */
                    SingleLayerLstmCube::CopyInFlat<float>(bl1, bGM[g * L.hid + n0], ncNow);
                    SingleLayerLstmSync::WaitMte2ToMte1();
                    SingleLayerLstmCube::LoadBiasToBT(bt, bl1, ncNow);

                    for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                        const uint32_t k0 = kb * L.kChunk;
                        /* THE LAST BLOCK MAY BE SHORT, and `kc` rather than L.kChunk is what every
                         * extent below is then given. Mmad's k is honoured exactly and pad lanes do not
                         * contribute (the K tail note in cube_helper.h), and the B tile is re-loaded
                         * from GM at this block's own height so its NZ layout and SplitB's parent stride
                         * agree -- the same arrangement the fused path already runs on. Leaving
                         * L.kChunk here instead would read `kChunk - kc` columns of w PAST input_size,
                         * i.e. the first rows of the HIDDEN half of the fused weight, and add them into
                         * igates. */
                        const uint32_t kc = (L.inSize - k0 < L.kChunk) ? (L.inSize - k0) : L.kChunk;
                        /* w rows [k0, k0+kc), columns [g*H + n0, +ncNow). A row range of an [I+H, 4H]
                         * matrix -- contiguous rows, stride 4H. */
                        SingleLayerLstmCube::CopyInNd2Nz<TIn>(b1, wGM[k0 * gw + g * L.hid + n0], kc, ncNow, gw, kc);
                        SingleLayerLstmSync::WaitMte2ToMte1();
                        /* L.m, not mNow: SplitA derives its srcStride from the `m` it is given, and that
                         * stride belongs to the PARENT L1 tile, which is always allocated for L.m rows.
                         * Handing it a smaller m makes it stride by the wrong amount and read the wrong
                         * rows -- silently. Mmad below is the one that gets the real extent. */
                        SingleLayerLstmCube::SplitA<TIn>(
                            a2, a1[SingleLayerLstmCube::CeilAlign(L.m, SingleLayerLstmCube::CUBE_BLOCK) * k0], L.m, kc);
                        SingleLayerLstmCube::SplitB<TIn>(b2, b1, kc, ncNow);
                        SingleLayerLstmSync::WaitMte1ToM();
                        if (kb == 0) {
                            SingleLayerLstmCube::MmadBias(c, a2, b2, bt, mNow, ncNow, kc); // bias seeds L0C
                        } else {
                            SingleLayerLstmCube::MmadAccum(c, a2, b2, mNow, ncNow, kc);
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
                     * much as a data-ready signal.
                     * "FIRST OF ALL" IS ACROSS THE STRIPE LOOP TOO. Making it per-stripe balances the
                     * round count just as well and is still wrong: stripe si+1's opening drain would
                     * land on the tile stripe si's last round left the AIVs reading, because that round
                     * is exactly the one whose signal is skipped below. */
                    if (!(si == 0 && ci == 0 && ni == 0 && g == 0)) {
                        SingleLayerLstmSync::CubeWaitVec();
                    }
                    SingleLayerLstmCube::DrainToUB(cub, c, mNow, ncNow, SingleLayerLstmFwd::SPLIT);
                    SingleLayerLstmSync::CubeSignalVec();
                }
            }
        }
    }
}

/* Vector half: take each drained gate plane and scatter it into igates[t, row, g*H : (g+1)*H]. */
template <typename TIn>
__aicore__ inline void VectorProject(AscendC::GlobalTensor<float> igGM, uint32_t blockBase, uint32_t mBlk,
                                     const Layout<TIn>& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = SingleLayerLstmCube::CeilDiv(L.steps, L.tChunk);
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid;
    const uint32_t nStripe = SingleLayerLstmFwd::NumStripes(mBlk, L.mStripe);
    /* Same function, same two extents as CubeProject's own `nBlocks`. It is a BARRIER ROUND COUNT,
     * so neither side is told it and both derive it -- a disagreement here is a deadlock, not a
     * wrong number. */
    const uint32_t nBlocks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);

    for (uint32_t si = 0; si < nStripe; ++si) {
        const uint32_t rowsNow = SingleLayerLstmFwd::StripeRows(mBlk, L.mStripe, si);
        const uint32_t rowBase = blockBase + si * L.mStripe;
        for (uint32_t ci = 0; ci < nChunk; ++ci) {
            const uint32_t t0 = ci * L.tChunk;
            const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
            const uint32_t mNow = tc * L.mStripe;
            /* mNow, NOT the rows this stripe carries. The drain partitioned the tile by mNow, so
             * re-deriving the base from a smaller count would point this AIV at rows the drain gave
             * to the other one. The rows a tail stripe does not own are dropped by the
             * `r >= rowsNow` test below instead -- a count, never a base. */
            const SingleLayerLstmCube::RowStripe stripe = SingleLayerLstmCube::DrainStripe(mNow, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());

            for (uint32_t ni = 0; ni < nBlocks; ++ni) {
                const uint32_t n0 = ni * L.nWide;
                const uint32_t ncNow = SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni);
                for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
                    SingleLayerLstmSync::VecWaitCube();
                    AscendC::PipeBarrier<PIPE_ALL>();
                    /* A subcore owning no rows still rides EVERY round: the V2C flag is a barrier and
                     * needs both subcores, or the cube waits forever. */
                    for (uint32_t i = 0; i < stripe.count; ++i) {
                        const uint32_t row = stripe.base + i; // (r, t) flattened, r-major
                        const uint32_t r = row / L.tChunk;
                        const uint32_t t = row % L.tChunk;
                        if (t >= tc || r >= rowsNow) {
                            continue; // L0C padding at odd m, and the tail stripe's unowned rows
                        }
                        /* The drained plane is COMPACT at this block's width, so row i starts at
                         * i*ncNow; its destination is the column range [n0, n0+ncNow) of gate g's
                         * slice of igates, whose row pitch is 4H. At ncNow == hid both collapse to the
                         * expression that was here. */
                        AscendC::DataCopy(igGM[((t0 + t) * L.batch + rowBase + r) * gw + g * L.hid + n0],
                                          cub[i * ncNow], ncNow);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (!(si == nStripe - 1 && ci == nChunk - 1 && ni == nBlocks - 1 &&
                          g == SingleLayerLstmFwd::GATES - 1)) {
                        SingleLayerLstmSync::VecSignalCube();
                    }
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
 * because phase A splits M by (r, t) while phase B splits by r, and at mStripe == 1 those differ. */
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
