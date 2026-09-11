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
 * \file single_layer_lstm_loop_impl.h
 * \brief Phase B of the SingleLayerLstm kernel: the persistent T-step forward recurrence, in ONE launch.
 *
 * WHY PERSISTENCE
 * ---------------
 * Measured device-time attribution of a whole forward+backward (T=32 B=64 I=128 H=128): a
 * persistent BACKWARD does more arithmetic than the forward and costs 176.7 us in ONE launch, while
 * a per-timestep forward costs ~248 us in 64 launches (a projection plus a cell kernel per step).
 * The only structural difference between the two halves of that profile is persistence.
 *
 * So: W_hh^T resident in L1 for the whole sequence, c and h resident in UB, and h_t drained
 * L0C->UB then fed back UB->L1 without ever reaching GM. 2T launches become 1.
 *
 * It is only LEGAL to do this because the recurrence is per-row independent: h_t[b] depends only on
 * h_{t-1}[b], and W_hh is read-only and shared. No cross-block barrier is ever needed. AscendC's
 * SyncAll() is a real grid barrier (~0.30 us), so the argument is not that it does not work -- it is
 * that any other partitioning would need one PER TIMESTEP, so its cost would scale with T. Batch
 * rows are therefore the ONLY partitioning axis this kernel can use.
 *
 * THE HISTORY BUFFERS ARE [T+1, B, H], AND THAT IS THE POINT OF THE SHAPE
 * Slot 0 holds h_0 / c_0 and slot t+1 holds h_t / c_t. The backward wants h_prev and c_prev as well
 * as h and c, and all four are then contiguous SLICES of these two:
 *     output_h = hAll[1:]      h_prev = hAll[:-1]
 *     output_c = cAll[1:]      c_prev = cAll[:-1]
 * No concatenation and no copy.
 *
 * SHAPE, AND WHY N IS TILED BY GATE
 * The GEMM is h[B, H] @ W_hh^T[H, 4H]: M=B, K=H, N=4H. At fp32 L0B would need H*4H*4 = 256 KB
 * against a 64 KB cap, so N is tiled, and the natural tile is ONE GATE (N=H): four independent
 * [m,H] products, one per gate, each into its own L0C tile and drained to its own UB plane. A is the
 * SAME for all four gates, so SplitA is issued ONCE per timestep rather than four times -- and it
 * hands the vector half four separate gate planes, which is exactly the layout the elementwise
 * epilogue wants.
 *
 * THE OPERAND IS W_hh TRANSPOSED, AND IT COSTS NOTHING HERE. Gate g of `hgates = h @ W_hh^T` needs
 * B[k][n] = W_hh[g*H+n][k], i.e. a COLUMN range of [H, 4H]. The fused weight `w [I+H, 4H]` this
 * operator takes has rows [I, I+H) equal to exactly that matrix, so it is a pointer offset -- no
 * transpose, no copy, no workspace. (A caller holding a PyTorch-style `weight_hh [4H, H]` must
 * transpose once per layer per forward, which is 4H^2 elements, about 1.5% of the work of ONE of the
 * T steps it feeds.)
 *
 * SYNC (the AIV leads)
 *   AIV   feed h_{t-1} to L1 -> VecSignalCube -> VecWaitCube -> read 4 gate planes from UB
 *   AIC   CubeWaitVec -> SplitA once, SplitB/Mmad x4 -> drain L0C->UB x4 -> CubeSignalVec
 * Both AIVs must set the V2C flag (it is a barrier, not a counter) and the cube consumes it once. A
 * subcore owning no rows still rides every round.
 *
 * THIS PHASE IS FP32 WHATEVER THE OPERATOR'S DTYPE IS -- a deliberate choice, argued in
 * single_layer_lstm_layout.h. WHO LOADS W_hh^T THEREFORE DEPENDS ON THE DTYPE. At fp32 the cube reads it straight from GM into
 * L1, exactly as before. At fp16 and bf16 it has to be widened first, and only the AIVs can convert
 * -- so AIV0 stages it through UB and lays the fp32 image into L1 itself, before the first
 * VecSignalCube of the sweep. The cube's existing CubeWaitVec at the top of the loop is what makes
 * that safe; no new handshake is added. AIV0 is chosen rather than "both, split by gate" because
 * DrainStripe gives subcore 0 at least one row for every m >= 1, so it is the one subcore
 * guaranteed not to be on the count == 0 path.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_LOOP_IMPL_H
#define OPS_RNN_SINGLE_LAYER_LSTM_LOOP_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "vec_helper.h"
#include "sync_helper.h"
#include "single_layer_lstm_layout.h"

/* Its own namespace. lstm_grad_impl.h defines its own Layout / cube / vector entry points with
 * different bodies; unqualified names would let the linker silently pick one.
 * SPLIT / GATES / C0F / PickRowsPerBlock / Layout are in single_layer_lstm_layout.h -- op_host needs them. */
namespace SingleLayerLstmFwd {

/* One [rows, H] plane of a gate-minor [rows, GATES*H] block in GM, and its inverse. Strided rather
 * than "load the whole [rows, 4H] then gather": the interleaved staging buffer would cost four extra
 * planes of UB in each direction, and the budget has no room for eight. */
__aicore__ inline void LoadGatePlane(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& gm,
                                     uint32_t rows, uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(hid * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = static_cast<uint16_t>((GATES * hid - hid) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm[g * hid], cp);
}

__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<float>& gm, const AscendC::LocalTensor<float>& src,
                                      uint32_t rows, uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(hid * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = static_cast<uint16_t>((GATES * hid - hid) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid], src, cp);
}

/* The L1 A-tile, [mBlk, H] NZ, compact -- so `rowsAligned` is its own aligned row count.
 * H must be a multiple of C0F or the feedback's column blocks do not line up. */
__aicore__ inline SingleLayerLstmCube::NzLayout ATileLayout(const Layout& L) { return SingleLayerLstmCube::NzLayout(L.m, L.hid, C0F, L.m); }

/* The L1 tile W_hh^T gate g occupies: [k=H, n=H] NZ, compact, fp32. Shared by the cube's own fp32
 * load and by the AIV widening, so the two cannot disagree about where a gate starts. */
__aicore__ inline SingleLayerLstmCube::NzLayout BTileLayout(const Layout& L) { return SingleLayerLstmCube::NzLayout(L.hid, L.n, C0F, L.hid); }

/* ---------------------------------------------------------------------------------------------
 * The narrow-dtype prologue, on AIV0: W_hh^T [H, 4H] at the caller's width -> fp32 in L1.
 *
 * READ AS A FLAT SLAB, ALL FOUR GATES AT ONCE. Rows of the fused weight are contiguous in GM, so
 * `wRows` rows are one unbroken run of wRows*4H elements and the narrow side never needs a strided
 * copy. That is what keeps hidden_size on its multiple-of-8 rule: a strided narrow read would state
 * its row length in 32-byte blocks and would therefore demand H % 16 at fp16 and bf16.
 *
 * The gate split happens on the way OUT, in UB, where gate g is the column range [g*H, (g+1)*H) of
 * a [rows, 4H] plane -- width H against pitch 4H, which is why FeedbackToL1 takes those two
 * separately. Deriving one from the other here would stride by a quarter of a row.
 *
 * `wRows` is a chunk size, not a divisor of H: the row axis of FeedbackToL1 is a blockCount with no
 * alignment rule (the tail contract in cube_helper.h), so the last chunk is simply shorter.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void WidenHiddenWeightToL1(AscendC::GlobalTensor<TIn> wtGM, const Layout& L)
{
    AscendC::LocalTensor<TIn> raw(AscendC::TPosition::VECCALC, L.wraw, L.wStageElems);
    AscendC::LocalTensor<float> cvt(AscendC::TPosition::VECCALC, L.wcvt, L.wStageElems);
    const uint32_t gw = GATES * L.hid;
    const SingleLayerLstmCube::NzLayout bLay = BTileLayout(L);

    for (uint32_t r0 = 0; r0 < L.hid; r0 += L.wRows) {
        const uint32_t rows = (L.hid - r0 < L.wRows) ? (L.hid - r0) : L.wRows;
        const uint32_t elems = rows * gw;
        AscendC::DataCopyExtParams cp(1, elems * static_cast<uint32_t>(sizeof(TIn)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<TIn> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(raw, wtGM[r0 * gw], cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(cvt, raw, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::PipeBarrier<PIPE_ALL>();

        const SingleLayerLstmCube::RowStripe chunk = {r0, rows};
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            SingleLayerLstmVec::FeedbackToL1<float>(b1, cvt[g * L.hid], bLay, L.hid, 0, chunk, gw);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<TIn> wtGM, const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bElems);

    /* Hoisted out of the timestep loop: W_hh^T reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Gate g is the column range [g*H, (g+1)*H) of
     * [H, 4H], so each tile is a compact [k=H, n=H] load carrying the parent's row stride.
     *
     * ONLY AT FP32. At fp16 and bf16 the tile has to be WIDENED on its way to L1 and the cube
     * cannot convert, so AIV0 has already laid the same tiles down through
     * WidenHiddenWeightToL1 -- see the note at the top of this file. The fp32 arm is left exactly
     * as it was rather than routed through the AIV path as well: it is the arm that ships today,
     * and a shared path would make every narrow-dtype change a change to it. */
    if constexpr (sizeof(TIn) == sizeof(float)) {
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            SingleLayerLstmCube::CopyInNd2Nz<float>(b1, wtGM[g * L.hid], L.hid, L.n, GATES * L.hid, L.hid);
        }
        SingleLayerLstmSync::WaitMte2ToMte1();
    }

    for (uint32_t s = 0; s < L.steps; ++s) {
        SingleLayerLstmSync::CubeWaitVec(); // h_{t-1} has landed in L1 (and the AIVs are done reading the drain)

        /* ONCE, not per gate: all four gates share the same A. */
        SingleLayerLstmCube::SplitA<float>(a2, a1, L.m, L.hid);

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            SingleLayerLstmCube::SplitB<float>(b2, b1, L.hid, L.n);
            SingleLayerLstmSync::WaitMte1ToM();
            SingleLayerLstmCube::MmadPlain(c, a2, b2, L.m, L.n, L.hid);
            /* The next gate reuses L0B, so its MTE1 load must not overtake this Mmad's reads.
             * Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        SingleLayerLstmSync::WaitMToFix();
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.cub[g], L.plane);
            SingleLayerLstmCube::DrainToUB(cUB, c, L.m, L.n, SPLIT);
        }
        SingleLayerLstmSync::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is i, f, j, o (ops-nn `gate_order` "ifjo"); `store` holds them
 * POST-activation, which is exactly what lstm_grad reads back.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void VectorLoop(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase, AscendC::GlobalTensor<float> igGM,
                                  AscendC::GlobalTensor<TIn> wtGM, AscendC::GlobalTensor<TIn> h0GM,
                                  AscendC::GlobalTensor<TIn> c0GM, AscendC::GlobalTensor<float> hAllGM,
                                  AscendC::GlobalTensor<float> cAllGM, AscendC::GlobalTensor<float> storeGM,
                                  AscendC::GlobalTensor<TIn> coGM, uint32_t wantCo, const Layout& L)
{
    /* BEFORE ANYTHING ELSE, INCLUDING THE count == 0 EARLY RETURN. At fp16 and bf16 the cube's
     * resident W_hh^T has to be widened into L1 and only a vector core can convert; the cube is
     * already blocked on this sweep's first VecSignalCube, so no new handshake is needed, but it
     * does mean the widening has to be finished before this core reaches one.
     *
     * AIV0 alone. L1 has no write arbitration, so the two subcores must not both write these tiles,
     * and subcore 0 is the one DrainStripe never leaves empty. The widening writes on MTE3, the
     * same pipe VecSignalCube is raised from, so program order is the ordering -- the same argument
     * the h_t feedback at the bottom of the loop rests on. */
    if constexpr (sizeof(TIn) != sizeof(float)) {
        if (AscendC::GetSubBlockIdx() == 0) {
            WidenHiddenWeightToL1<TIn>(wtGM, L);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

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
    AscendC::LocalTensor<float> t4(AscendC::TPosition::VECCALC, L.t4, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.mskElems);
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.aElems);
    /* One staging plane serves both directions of the dtype boundary here, because they never
     * overlap: init_h / init_c are widened once before the sweep, and tanhc is narrowed inside it.
     * Unread at fp32. */
    AscendC::LocalTensor<TIn> nstage(AscendC::TPosition::VECCALC, L.nbuf, L.plane);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base; // GLOBAL row this AIV starts at
    const uint32_t rowOff = gRow * L.hid;
    const SingleLayerLstmCube::NzLayout aLay = ATileLayout(L);

    /* A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and needs
     * both subcores, or the cube waits forever. */
    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            SingleLayerLstmSync::VecSignalCube();
            SingleLayerLstmSync::VecWaitCube();
        }
        return;
    }

    /* h and c are seeded once and then carried in UB for the whole sweep -- no GM round trip. They
     * are fp32 from here on whatever the caller's width is, which is what keeps the recurrence
     * state exact across all T steps. */
    SingleLayerLstmVec::WidenFromGm<TIn>(hh, nstage, h0GM[rowOff], work);
    AscendC::PipeBarrier<PIPE_ALL>();
    SingleLayerLstmVec::WidenFromGm<TIn>(cc, nstage, c0GM[rowOff], work);
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Slot 0 of the [T+1, B, H] histories IS h_0 / c_0. Writing it here is what lets the backward
     * take h_prev / c_prev as [:-1] and output_h / output_c as [1:] -- views, not copies. */
    AscendC::DataCopy(hAllGM[rowOff], hh, work);
    AscendC::DataCopy(cAllGM[rowOff], cc, work);
    /* The SAME stripe the drain will hand back -- L1 has no write arbitration, so that identity is
     * the only thing keeping the two AIVs off each other's bytes (SingleLayerLstmCube::RowStripe). */
    SingleLayerLstmVec::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t t = 0; t < L.steps; ++t) {
        SingleLayerLstmSync::VecSignalCube();
        SingleLayerLstmSync::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid; // igates / store, step t
        const uint32_t oOff = ((t + 1) * L.mAll + gRow) * L.hid;   // history slot t+1
        const uint32_t cOff = (t * L.mAll + gRow) * L.hid;         // tanhc is [T,B,H]: no slot 0

        AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.plane);
        AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.plane);
        AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.plane);
        AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.plane);
        AscendC::DataCopy(gi, u0, work);
        AscendC::DataCopy(gf, u1, work);
        AscendC::DataCopy(gg, u2, work);
        AscendC::DataCopy(go, u3, work);
        LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
        LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 1);
        LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 2);
        LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* pre-activation gate = hgates + igates. The bias is already inside igates, seeded there by
         * phase A's bias table, so nothing here reads a bias. */
        AscendC::Add(gi, gi, t1, work);
        AscendC::Add(gf, gf, t2, work);
        AscendC::Add(gg, gg, t3, work);
        AscendC::Add(go, go, t4, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        // c <- f*c + i*j, h <- o*tanhc, tanhc <- tanh(c); c and h stay in UB across the whole sweep
        SingleLayerLstmVec::SingleLayerLstmGates(gi, gf, gg, go, cc, hh, co, t1, t2, t3, msk, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopy(hAllGM[oOff], hh, work);
        AscendC::DataCopy(cAllGM[oOff], cc, work);
        StoreGatePlane(storeGM[sOff], gi, stripe.count, L.hid, 0);
        StoreGatePlane(storeGM[sOff], gf, stripe.count, L.hid, 1);
        StoreGatePlane(storeGM[sOff], gg, stripe.count, L.hid, 2);
        StoreGatePlane(storeGM[sOff], go, stripe.count, L.hid, 3);
        /* Opt-in, and the branch is the point. `tanhc` is an archive output the backward can also
         * recompute; paying an unconditional [rows,H] store per step for a plane one caller uses is
         * a cost that should be asked for. The scalar branch is free next to the store it guards. */
        if (wantCo != 0) {
            const AscendC::LocalTensor<TIn> nco = SingleLayerLstmVec::Narrowed<TIn>(nstage, co, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            SingleLayerLstmVec::StoreToGm<TIn>(coGM[cOff], nco, work);
        }

        /* h_t for the NEXT round's cube. On the last round nobody consumes it, which is harmless.
         * It rides the same MTE3 pipe as VecSignalCube, so program order is the ordering. */
        SingleLayerLstmVec::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
    }
}

} // namespace SingleLayerLstmFwd

#endif // OPS_RNN_SINGLE_LAYER_LSTM_LOOP_IMPL_H
