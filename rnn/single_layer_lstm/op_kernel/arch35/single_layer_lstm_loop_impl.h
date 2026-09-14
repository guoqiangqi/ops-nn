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
 * WHAT PERSISTENCE SURVIVES WHEN W_hh^T DOES NOT FIT. Four gates' [H, H] fp32 tiles are 16*H^2
 * bytes, so L1's 512 KB puts hidden_size at 176 -- and above that the residency has to go. It is the
 * ONLY thing that goes: c and h stay in UB across the whole sweep, the feedback still never reaches
 * GM, and it is still one launch. The weight is re-read from GM one k block at a time, every
 * timestep, into a [kChunk, H] L1 tile -- the same tile and the same load phase A has always used
 * for its own B operand. `SingleLayerLstmFwd::Layout::stream` decides, from the residency's own
 * capacity test, so a shape whose weight fits takes the resident arm verbatim and pays nothing.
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
 * SAME for all four gates, so SplitA is issued ONCE per k block rather than four times -- and it
 * hands the vector half four separate gate planes, which is exactly the layout the elementwise
 * epilogue wants.
 *
 * K IS BLOCKED TOO, ON BOTH OPERANDS. One gate's tile is still [H, H] fp32, which at H > 128 is over
 * L0B's 64 KB on its own -- so the L1 tiles stay whole and resident and L0A / L0B take one `kChunk`
 * slice of each at a time, accumulating the blocks in L0C. That is what phase A has always done with
 * its own K axis (single_layer_lstm_proj_impl.h); this phase not doing it was an implementation
 * asymmetry, and the hidden_size ceiling of 128 it produced was an artefact of that, not a bound the
 * hardware imposes. The block is picked by SingleLayerLstmFwd::PickKChunk, and it is H -- one block,
 * one Mmad, the arrangement that predates this -- for every shape that already fitted.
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
 *   AIC   CubeWaitVec -> per k block: SplitA once, SplitBK/Mmad x4 -> drain L0C->UB x4 -> CubeSignalVec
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
 * planes of UB in each direction, and the budget has no room for eight.
 *
 * `width` AND `n0` CUT A COLUMN RANGE OUT OF THE GATE, and they default to the whole of it -- so
 * every call that predates the N block (SingleLayerLstmFwd::VectorLoop, phase C) is the copy it was,
 * to the parameter. A chunked caller passes the block's width and its first column; the GM row
 * pitch is GATES*hid either way, because it is the ARCHIVE's pitch and the archive is always full
 * width. Both extents are multiples of 8 floats (hidden_size's own rule), so every length and
 * stride below is a whole number of 32-byte blocks. */
__aicore__ inline void LoadGatePlane(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& gm,
                                     uint32_t rows, uint32_t hid, uint32_t g, uint32_t width = 0, uint32_t n0 = 0)
{
    const uint32_t w = (width == 0) ? hid : width;
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(w * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = static_cast<uint16_t>((GATES * hid - w) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm[g * hid + n0], cp);
}

__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<float>& gm, const AscendC::LocalTensor<float>& src,
                                      uint32_t rows, uint32_t hid, uint32_t g, uint32_t width = 0, uint32_t n0 = 0)
{
    const uint32_t w = (width == 0) ? hid : width;
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(w * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = static_cast<uint16_t>((GATES * hid - w) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid + n0], src, cp);
}

/* The L1 A-tile, [mBlk, H] NZ, compact -- so `rowsAligned` is its own aligned row count.
 * H must be a multiple of C0F or the feedback's column blocks do not line up. */
__aicore__ inline SingleLayerLstmCube::NzLayout ATileLayout(const Layout& L) { return SingleLayerLstmCube::NzLayout(L.m, L.hid, C0F, L.m); }

/* The four gate planes out of the drain area the cube just filled.
 *
 * THE CUBE FILLED IT ONE N CHUNK AT A TIME and the epilogue wants one row-major [rows, H] plane, so
 * this is a gather: chunk ni is a COMPACT [rowsMax, ncNow] block at `ni * rowsMax * nRec`, and it
 * belongs at column `ni * nRec` of a plane whose row pitch is H. Both extents are multiples of C0F
 * (hidden_size's own rule, which every chunk width inherits), so every length and stride below is a
 * whole number of 32-byte blocks.
 *
 * AT recChunks == 1 IT IS THE CONTIGUOUS DataCopy THAT WAS AT THE CALL SITE, character for
 * character -- one chunk at the full width, whose source and destination are both compact. */
__aicore__ inline void GatherDrain(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                                   uint32_t rows, const Layout& L)
{
    if (L.recChunks == 1) {
        AscendC::DataCopy(dst, src, rows * L.hid);
        return;
    }
    for (uint32_t ni = 0; ni < L.recChunks; ++ni) {
        const uint32_t nc = ChunkWidth(L.hid, L.nRec, ni);
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(rows);
        cp.blockLen = static_cast<uint16_t>(nc * sizeof(float) / AscendC::ONE_BLK_SIZE);
        cp.srcStride = 0;
        cp.dstStride = static_cast<uint16_t>((L.hid - nc) * sizeof(float) / AscendC::ONE_BLK_SIZE);
        AscendC::DataCopy(dst[ni * L.nRec], src[ni * L.rowsMax * L.nRec], cp);
    }
}

/* The L1 tile W_hh^T gate g occupies: [k=L.bTileK, n=H] NZ, compact, fp32. Shared by the cube's own
 * fp32 load and by the AIV widening, so the two cannot disagree about where a gate starts.
 *
 * `bTileK` IS `hid` ONLY ON THE RESIDENT ARM. When the weight is streamed the tile holds one k block
 * and this layout describes that block; the AIV widening below is not used on that arm at all (it
 * writes a whole [H, 4H] image to GM instead), so no caller of this function ever sees the streamed
 * height. It is written from L.bTileK all the same, because a layout that silently means one of two
 * things depending on the caller is the kind of asymmetry this file keeps out. */
__aicore__ inline SingleLayerLstmCube::NzLayout BTileLayout(const Layout& L) { return SingleLayerLstmCube::NzLayout(L.bTileK, L.n, C0F, L.bTileK); }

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
 * The narrow-dtype prologue of the STREAMED arm, on AIV0: W_hh^T [H, 4H] at the caller's width ->
 * an fp32 image in the GM workspace.
 *
 * WHY GM AND NOT L1, WHICH IS WHAT THE RESIDENT ARM DOES. On the streamed arm the cube re-reads the
 * weight every timestep, and only a vector core can convert -- so a widening that stopped at L1
 * would have to run once per k block per timestep, i.e. a new AIV <-> AIC handshake inside the
 * innermost loop and the conversion itself repeated T times. Widening ONCE into GM costs 16*H^2
 * bytes of workspace, leaves the sweep's handshake exactly as it is, and lets the cube's load be the
 * same fp32 CopyInNd2Nz the fp32 dtype already uses. `whfGM` is then the ONE source both dtypes
 * stream from, which is why CubeLoop below has no dtype branch in its loop at all.
 *
 * EVERY CLUSTER WRITES THE WHOLE IMAGE, AND THAT IS DELIBERATE RATHER THAN A RACE LEFT IN. The
 * alternative -- each cluster widening a slice -- needs a grid barrier before the first read, and
 * this kernel's whole argument for being one launch is that no cross-cluster barrier is ever needed
 * (see the head of this file). The clusters write IDENTICAL bytes, and a cluster only ever reads
 * after its OWN write and its own cache flush, so the value it reads is either the one it wrote or
 * the same one another cluster wrote. There is no interleaving that can produce a byte neither of
 * them wrote, and no read can reach the workspace before it has been written at least once.
 *
 * `wRows` is a chunk size, not a divisor of H: the last chunk is simply shorter. `elems` is a whole
 * number of 32-byte blocks for free -- hidden_size is a multiple of 8, so 4H floats is a multiple of
 * 128 bytes -- which is what lets the store be a plain DataCopy.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void WidenHiddenWeightToGm(AscendC::GlobalTensor<TIn> wtGM, AscendC::GlobalTensor<float> whfGM,
                                             const Layout& L)
{
    AscendC::LocalTensor<TIn> raw(AscendC::TPosition::VECCALC, L.wraw, L.wStageElems);
    AscendC::LocalTensor<float> cvt(AscendC::TPosition::VECCALC, L.wcvt, L.wStageElems);
    const uint32_t gw = GATES * L.hid;

    for (uint32_t r0 = 0; r0 < L.hid; r0 += L.wRows) {
        const uint32_t rows = (L.hid - r0 < L.wRows) ? (L.hid - r0) : L.wRows;
        const uint32_t elems = rows * gw;
        AscendC::DataCopyExtParams cp(1, elems * static_cast<uint32_t>(sizeof(TIn)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<TIn> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(raw, wtGM[r0 * gw], cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(cvt, raw, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(whfGM[r0 * gw], cvt, elems);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    /* Flush on the PRODUCER, as phase A does for igates. The cube's first read of this buffer is
     * behind its CubeWaitVec, and VecSignalCube is raised from PIPE_MTE3 -- the pipe these stores
     * ride -- so program order is the ordering; the flush is what makes the bytes visible off this
     * core's data cache, not what orders them. */
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(whfGM);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 *
 * `whfGM` IS THE FP32 W_hh^T AND IT IS READ ONLY ON THE STREAMED ARM. At fp32 it aliases the
 * caller's own weight (a pointer offset, no copy); at fp16 and bf16 it is the workspace image AIV0
 * laid down in WidenHiddenWeightToGm. The resident arm never touches it.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<TIn> wtGM, AscendC::GlobalTensor<float> whfGM, uint32_t mBlk,
                                const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.aElems);
    /* THE L0 OPERANDS ARE ONE K SLICE; THE L1 TILES STAY WHOLE. That is all the K blocking is: the
     * [m, H] feedback and the resident [H, H] weight are entire in L1, and only a `kChunk`-wide cut
     * of each is in L0A / L0B at a time. At kChunk == H -- every shape that ran before K was blocked
     * -- these extents coincide with aElems / bElems and this is the same pair of tensors it was. */
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.aL0Elems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bL0Elems);

    /* Hoisted out of the timestep loop: W_hh^T reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Gate g is the column range [g*H, (g+1)*H) of
     * [H, 4H], so each tile is a compact [k=H, n=H] load carrying the parent's row stride.
     *
     * ONLY AT FP32. At fp16 and bf16 the tile has to be WIDENED on its way to L1 and the cube
     * cannot convert, so AIV0 has already laid the same tiles down through
     * WidenHiddenWeightToL1 -- see the note at the top of this file. The fp32 arm is left exactly
     * as it was rather than routed through the AIV path as well: it is the arm that ships today,
     * and a shared path would make every narrow-dtype change a change to it.
     *
     * NOT AT ALL WHEN THE WEIGHT IS STREAMED. `L.stream` says the four [H, H] tiles do not fit L1,
     * so there is nothing to hoist: the load moves inside the k loop below and the tile at bOff[g]
     * holds one block. See SingleLayerLstmFwd::Layout for when that happens and what it costs. */
    if (L.stream == 0) {
        if constexpr (sizeof(TIn) == sizeof(float)) {
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
                SingleLayerLstmCube::CopyInNd2Nz<float>(b1, wtGM[g * L.hid], L.hid, L.n, GATES * L.hid, L.hid);
            }
            SingleLayerLstmSync::WaitMte2ToMte1();
        }
    }

    /* ONE SWEEP PER STRIPE, and W_hh^T above is loaded outside this loop because it does not depend
     * on which rows are running -- that is the whole reason the stripe axis is affordable. The cube
     * runs the FULL L.m rows on every stripe including a short tail one: see StripeRows. */
    const uint32_t nStripe = NumStripes(mBlk, L.m);
    const SingleLayerLstmCube::NzLayout bLay = BTileLayout(L);
    for (uint32_t si = 0; si < nStripe; ++si) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            SingleLayerLstmSync::CubeWaitVec(); // h_{t-1} has landed in L1 (and the AIVs are done reading the drain)

            /* THE N BLOCK, AND IT IS ENTIRELY INSIDE THE ROUND. Every chunk of this timestep is
             * computed and drained between the CubeWaitVec above and the single CubeSignalVec below,
             * so the timestep still costs ONE handshake and the vector half still writes h_t back to
             * L1 exactly once, after that one signal. That ordering is what keeps the A tile constant
             * for the whole step: a handshake PER CHUNK would let the vector half write h_t's first
             * columns into the same L1 tile the next chunk's SplitA is about to re-read.
             *
             * At L.recChunks == 1 this loop runs once with n0 == 0 and ncNow == L.n, and every line
             * below is the line that was here. */
            const uint32_t aStride = SingleLayerLstmCube::CeilAlign(L.m, SingleLayerLstmCube::CUBE_BLOCK);
            for (uint32_t ni = 0; ni < L.recChunks; ++ni) {
                const uint32_t n0 = ni * L.nRec;
                const uint32_t ncNow = ChunkWidth(L.hid, L.nRec, ni);

                /* K OUTSIDE, GATE INSIDE, AND THE ORDER IS THE POINT. A is the SAME for all four
                 * gates and depends only on the k block, so this nesting issues SplitA once per k
                 * block -- which at kBlocks == 1 is once per timestep, the "ONCE, not per gate" this
                 * loop has always had. Gate outside would issue it GATES times per block for
                 * nothing. (The N block is OUTSIDE k rather than inside for the opposite reason: the
                 * four L0C tiles hold one chunk between them, so a chunk has to be finished and
                 * drained before the next one may seed them.)
                 *
                 * The four L0C tiles are separate and all four stay live across the k loop, so each
                 * gate accumulates its own k blocks in place: block 0 SEEDS (MmadPlain) and every
                 * later block ADDS (MmadAccum). Picking MmadPlain for a later block is not a build
                 * error -- it silently keeps only the last block. */
                for (uint32_t kb = 0; kb < L.kBlocks; ++kb) {
                    const uint32_t k0 = kb * L.kChunk;
                    const uint32_t kc = (L.hid - k0 < L.kChunk) ? (L.hid - k0) : L.kChunk;

                    /* THE STREAMED ARM'S ONE EXTRA INSTRUCTION. Rows [k0, k0+kc) of W_hh^T, columns
                     * [g*H + n0, +ncNow), straight into the tile at bOff[g] -- the SAME call phase A
                     * makes for its own B operand, at the same shape (whfGM is already offset to row
                     * I). Four loads rather than one over [kc, 4H] because this shape is the one
                     * that is already proven on device.
                     *
                     * `L.bTileK` IS THE PARENT HEIGHT AND `kc` IS WHAT IS LOADED, and the last block
                     * is where those differ: the tile is allocated for a full kChunk so its
                     * column-block stride never moves, and a short last block simply leaves the far
                     * rows stale. Mmad honours `kc` exactly and pad lanes do not contribute (the K
                     * tail note in cube_helper.h) -- the same licence the resident arm's own ragged
                     * tail runs on. The N chunk is cut on the GM side here, so the tile holds this
                     * block's columns and nothing else. */
                    if (L.stream != 0) {
                        for (uint32_t g = 0; g < GATES; ++g) {
                            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
                            SingleLayerLstmCube::CopyInNd2Nz<float>(b1, whfGM[k0 * GATES * L.hid + g * L.hid + n0], kc,
                                                                    ncNow, GATES * L.hid, L.bTileK);
                        }
                        SingleLayerLstmSync::WaitMte2ToMte1();
                    }

                    /* The A slice is column block k0/C0F of the NZ tile, i.e. k0 * rowsAligned
                     * elements in. L.m, not the slice, sets SplitA's stride: that stride belongs to
                     * the PARENT L1 tile. Same arithmetic phase A does at its own kb. The A tile has
                     * no N axis at all, so this is re-issued per chunk unchanged. */
                    SingleLayerLstmCube::SplitA<float>(a2, a1[k0 * aStride], L.m, kc);

                    for (uint32_t g = 0; g < GATES; ++g) {
                        AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
                        AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
                        /* L.bTileK is the PARENT's K extent -- the row height of the L1 tile these
                         * `kc` rows are cut from -- and it is what the source strides are derived
                         * from. Passing kc there would step by the slice and read the wrong column
                         * block. `k0` is the slice's row offset INSIDE that parent, which is k0
                         * while the whole gate is resident and 0 once the tile holds this block and
                         * nothing else.
                         *
                         * AND THE SAME SPLIT APPLIES TO THE N OFFSET. The resident tile is the whole
                         * [H, H] gate, so this chunk is the column-block range starting at n0 --
                         * which is why `nRec` is a multiple of CUBE_BLOCK and not merely of C0F: at
                         * fp32 one LoadDataWithTranspose repeat eats TWO C0F column blocks, so a
                         * base that is not on a 16-column boundary is not a repeat boundary. The
                         * streamed tile already holds only this chunk, so its base is 0. */
                        const uint32_t bBase = (L.stream != 0) ? 0U : bLay.ColBlock(n0 / C0F);
                        SingleLayerLstmCube::SplitBK<float>(b2, b1[bBase], kc, ncNow, L.bTileK,
                                                            (L.stream != 0) ? 0U : k0);
                        SingleLayerLstmSync::WaitMte1ToM();
                        if (kb == 0) {
                            SingleLayerLstmCube::MmadPlain(c, a2, b2, L.m, ncNow, kc);
                        } else {
                            SingleLayerLstmCube::MmadAccum(c, a2, b2, L.m, ncNow, kc);
                        }
                        /* The next gate -- and the next k block -- reuse L0A/L0B, so their MTE1 loads
                         * must not overtake this Mmad's reads. Without this the last one silently
                         * wins parts of the earlier ones. */
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }

                SingleLayerLstmSync::WaitMToFix();
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
                    /* Chunk ni's own compact region of gate g's drain area -- `plane` and offset 0
                     * when there is one chunk. GatherDrain reads back with exactly this arithmetic. */
                    AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT,
                                                    L.cub[g] + ni * L.rowsMax * L.nRec *
                                                                   static_cast<uint32_t>(sizeof(float)),
                                                    L.rowsMax * L.nRec);
                    SingleLayerLstmCube::DrainToUB(cUB, c, L.m, ncNow, SPLIT);
                }
                /* The NEXT chunk re-seeds these same four L0C tiles. Without this the seed can
                 * overtake the drain's read and chunk ni comes back holding chunk ni+1's product --
                 * the same hazard the fused path's per-gate serialisation carries. */
                if (ni + 1 < L.recChunks) {
                    SingleLayerLstmSync::WaitFixToM();
                }
            }
            SingleLayerLstmSync::CubeSignalVec();
        }
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is i, f, j, o (ops-nn `gate_order` "ifjo"); `store` holds them
 * POST-activation, which is exactly what lstm_grad reads back.
 * ------------------------------------------------------------------------------------------- */
template <typename TIn>
__aicore__ inline void VectorLoop(uint32_t blockBase, uint32_t mBlk, AscendC::GlobalTensor<float> igGM,
                                  AscendC::GlobalTensor<TIn> wtGM, AscendC::GlobalTensor<float> whfGM,
                                  AscendC::GlobalTensor<TIn> h0GM,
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
     * the h_t feedback at the bottom of the loop rests on.
     *
     * WHERE IT LANDS DEPENDS ON `L.stream`, AND ONLY ON THAT. With the weight resident the image
     * goes straight into the L1 tiles the cube will read all sweep; with it streamed those tiles are
     * one k block wide and are overwritten every block, so the image goes to the GM workspace and
     * the cube re-reads it from there. Both run at the same point, on the same subcore, under the
     * same handshake -- the destination is the whole difference. */
    if constexpr (sizeof(TIn) != sizeof(float)) {
        if (AscendC::GetSubBlockIdx() == 0) {
            if (L.stream != 0) {
                WidenHiddenWeightToGm<TIn>(wtGM, whfGM, L);
            } else {
                WidenHiddenWeightToL1<TIn>(wtGM, L);
            }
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

    const SingleLayerLstmCube::NzLayout aLay = ATileLayout(L);
    const uint32_t nStripe = NumStripes(mBlk, L.m);

    /* ONE SWEEP PER STRIPE. Rows are independent, so a stripe is a complete problem: seed h and c
     * from init_h / init_c, run all T steps, move on. Nothing carries across the boundary -- W_hh^T
     * is resident and row-independent, igates is in the GM workspace, and the histories are written
     * per row. The count of rounds is nStripe * T on BOTH sides, which is what keeps the barrier
     * balanced without any new handshake. */
    for (uint32_t si = 0; si < nStripe; ++si) {
        const uint32_t rowsNow = StripeRows(mBlk, L.m, si);
        /* The partition is the FULL L.m -- the drain split by that -- and only the count is cut down
         * to the rows the tail stripe really carries. See DrainStripeClamped. */
        const SingleLayerLstmCube::RowStripe stripe =
            SingleLayerLstmCube::DrainStripeClamped(L.m, rowsNow, SPLIT, AscendC::GetSubBlockIdx());
        const uint32_t work = stripe.count * L.hid;
        const uint32_t gRow = blockBase + si * L.m + stripe.base; // GLOBAL row this AIV starts at
        const uint32_t rowOff = gRow * L.hid;

        /* A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and
         * needs both subcores, or the cube waits forever. */
        if (stripe.count == 0) {
            for (uint32_t s = 0; s < L.steps; ++s) {
                SingleLayerLstmSync::VecSignalCube();
                SingleLayerLstmSync::VecWaitCube();
            }
            continue;
        }

        /* h and c are seeded once per stripe and then carried in UB for the whole sweep -- no GM
         * round trip. They are fp32 from here on whatever the caller's width is, which is what keeps
         * the recurrence state exact across all T steps. */
        SingleLayerLstmVec::WidenFromGm<TIn>(hh, nstage, h0GM[rowOff], work);
        AscendC::PipeBarrier<PIPE_ALL>();
        SingleLayerLstmVec::WidenFromGm<TIn>(cc, nstage, c0GM[rowOff], work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* Slot 0 of the [T+1, B, H] histories IS h_0 / c_0. Writing it here is what lets the backward
         * take h_prev / c_prev as [:-1] and output_h / output_c as [1:] -- views, not copies. */
        AscendC::DataCopy(hAllGM[rowOff], hh, work);
        AscendC::DataCopy(cAllGM[rowOff], cc, work);
        /* The SAME stripe the drain will hand back -- L1 has no write arbitration, so that identity
         * is the only thing keeping the two AIVs off each other's bytes
         * (SingleLayerLstmCube::RowStripe). */
        SingleLayerLstmVec::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t t = 0; t < L.steps; ++t) {
            SingleLayerLstmSync::VecSignalCube();
            SingleLayerLstmSync::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();

            const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid; // igates / store, step t
            const uint32_t oOff = ((t + 1) * L.mAll + gRow) * L.hid;   // history slot t+1
            const uint32_t cOff = (t * L.mAll + gRow) * L.hid;         // tanhc is [T,B,H]: no slot 0

            AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.cubElems);
            AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.cubElems);
            AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.cubElems);
            AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.cubElems);
            /* The cube delivered this timestep's gates as L.recChunks compact column blocks; these
             * four calls are the plain contiguous copies they were whenever there is one of them. */
            GatherDrain(gi, u0, stripe.count, L);
            GatherDrain(gf, u1, stripe.count, L);
            GatherDrain(gg, u2, stripe.count, L);
            GatherDrain(go, u3, stripe.count, L);
            LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
            LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 1);
            LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 2);
            LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
            AscendC::PipeBarrier<PIPE_ALL>();

            /* pre-activation gate = hgates + igates. The bias is already inside igates, seeded there
             * by phase A's bias table, so nothing here reads a bias. */
            AscendC::Add(gi, gi, t1, work);
            AscendC::Add(gf, gf, t2, work);
            AscendC::Add(gg, gg, t3, work);
            AscendC::Add(go, go, t4, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            // c <- f*c + i*j, h <- o*tanhc, tanhc <- tanh(c); c and h stay in UB across the sweep
            SingleLayerLstmVec::SingleLayerLstmGates(gi, gf, gg, go, cc, hh, co, t1, t2, t3, msk, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopy(hAllGM[oOff], hh, work);
            AscendC::DataCopy(cAllGM[oOff], cc, work);
            StoreGatePlane(storeGM[sOff], gi, stripe.count, L.hid, 0);
            StoreGatePlane(storeGM[sOff], gf, stripe.count, L.hid, 1);
            StoreGatePlane(storeGM[sOff], gg, stripe.count, L.hid, 2);
            StoreGatePlane(storeGM[sOff], go, stripe.count, L.hid, 3);
            /* Opt-in, and the branch is the point. `tanhc` is an archive output the backward can
             * also recompute; paying an unconditional [rows,H] store per step for a plane one caller
             * uses is a cost that should be asked for. The scalar branch is free next to the store
             * it guards. */
            if (wantCo != 0) {
                const AscendC::LocalTensor<TIn> nco = SingleLayerLstmVec::Narrowed<TIn>(nstage, co, work);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreToGm<TIn>(coGM[cOff], nco, work);
            }

            /* h_t for the NEXT round's cube. On the last round nobody consumes it, which is
             * harmless. It rides the same MTE3 pipe as VecSignalCube, so program order is the
             * ordering. */
            SingleLayerLstmVec::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
        }
    }
}

} // namespace SingleLayerLstmFwd

#endif // OPS_RNN_SINGLE_LAYER_LSTM_LOOP_IMPL_H
