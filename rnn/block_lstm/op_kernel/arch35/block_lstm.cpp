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
 * \file block_lstm.cpp
 * \brief Kernel entry for unified TF BlockLSTM (V1+V2) -- forward, one launch.
 *
 *   phase 0   pad restage: x/w/b -> zero-padded workspace copies (any I/H)
 *   phase A   igates = x @ w[0:I] + b            (input projection)
 *   phase B   the whole T-step recurrence        (forward loop)
 *   phase C   scatter into the seven TF planes
 *
 * V1+V2 unified via gate_order attribute: "icfo" (V1) / "ifco" (V2).
 * Supports peephole, forget_bias, cell_clip.
 *
 * ⚠ ONE DTYPE PER BINARY, COMPILE-TIME -- the scatter_max_with_argmax style. The
 * binary pipeline builds one .o per dtype variant and injects each variant's input
 * types as DTYPE_<NAME> defines (DTYPE_X = float / half); this entry instantiates
 * block_lstm_impl<DTYPE_X> exactly once. No runtime dtype in TilingData.
 *
 * ⚠ WORKSPACE OFFSETS ARE BYTES, and the igates region is ALWAYS fp32 (no fp16
 * round-trip of the x-side pre-activations). See TilingFunc.
 *
 * ⚠ ODD-SHAPE GM ACCESS (Scheme A): every MTE burst's GM start must be 32B-aligned,
 * and every VECTOR instruction's operand base must be 32B-aligned. Odd I/H break both
 * rules for naive per-row access, so phase 0 reads via aligned chunks + scalar slides
 * (odda::ReadRowUnaligned) and phase C writes via a global 32B-segment scatter whose
 * sources are the aligned WS planes (odda / ScatterPlanes below). Aligned shapes take
 * the historical fast paths unchanged.
 */
#include "block_lstm_impl.h"

namespace {

template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ uint8_t* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps);

template <typename T>
__aicore__ inline void ScatterPlanes(uint32_t workerId, uint32_t workers,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<float> storeGM,
                                     AscendC::GlobalTensor<T> coAllGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi,
                                     AscendC::GlobalTensor<T> outCo,
                                     AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax,
                                     uint32_t hidReal, uint32_t blockDim,
                                     uint32_t blockBase, uint32_t blockRows);

/* Phase 0: restage x [T,B,I] -> ws[offPadX] as [T,B,padI], w [I+H,4H] -> ws[offPadW] as.
 * ⚠ ODD I / ODD 4H: per-row GM reads would base at (t*B+r)*I*esz / row*4H*esz -- NOT
 */
template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ uint8_t* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps)
{
    const uint32_t sub = AscendC::GetSubBlockIdx();
    const uint32_t xRow = padI;
    const uint32_t wRow = fwd::GATES * padH;
    const uint32_t bAll = fwd::GATES * padH;
    uint32_t stageElems = xRow;
    if (wRow > stageElems) { stageElems = wRow; }
    if (bAll > stageElems) { stageElems = bAll; }
    /* Staging regions, every base 32B-ALIGNED IN BYTES (vector-op rule; the old fixed
     * +8/+16 element offsets were aligned at fp32 but NOT at fp16 -- stageZero=136
     * elems = 272B -> the zero-plane Duplicate base was unaligned -> AIV exception on
     * every odd-I fp16 case). Chunk region needs rowElems+16 elems of overshoot. */
    const uint32_t al = 32 / sizeof(T);
    const uint32_t rgnChunk = 0;
    const uint32_t rgnDst = ch::CeilAlign(stageElems + 16, al);
    const uint32_t rgnZero = ch::CeilAlign(rgnDst + stageElems + 16, al);
    const uint32_t stageOdd = ch::CeilAlign(rgnZero + stageElems + 16 + wRow, al);
    AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0, stageOdd);
    /* ---- x: this cluster's batch stripe, all t, split by subcore parity of t ---- */
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    const bool oddI = !odda::RowsAligned(I, sizeof(T));
    const uint64_t xTensEnd = static_cast<uint64_t>(Tsteps) * B * I * sizeof(T);
    const uint32_t stageZero = rgnZero;
    const uint32_t stageDst = rgnDst;
    for (uint32_t t = sub; t < Tsteps; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            if (I > 0) {   /* I == 0: skip the empty read; the tail-zero below fills padI */
                if (oddI) {
                    odda::ReadRowUnaligned<T>(xGM, static_cast<uint64_t>(t) * B * r * 0 + static_cast<uint64_t>(t * B + r) * I * sizeof(T),
                                              I, xTensEnd, stage[stageDst],
                                              stage[rgnChunk],
                                              stage[stageZero]);
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = I * sizeof(T);      // REAL row length, bytes
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(stage, xGM[(size_t)(t * B + r) * I], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            const uint32_t rowBase = oddI ? stageDst : 0;
            if (padI > I) {
                /* scalar tail-zero: the base stage[rowBase + I] is unaligned for odd I */
                for (uint32_t e = I; e < padI; ++e) {
                    stage.SetValue(rowBase + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyExtParams pw;
            pw.blockCount = 1;
            pw.blockLen = padI * sizeof(T);       // padded row length, bytes
            pw.srcStride = 0;
            pw.dstStride = 0;
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
            AscendC::DataCopyPad(padXGM[(size_t)(t * B + r) * padI], stage[rowBase], pw);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (blockBase == 0 && !tdp.wDirect) {
        /* ---- w: [I+H, 4H] -> [padI+padH, 4*padH]. ROW MAPPING: real Wx row r (< I)
         * -> padW row r; real Whh row q (= real row I+q) -> padW row padI+q (the K axis
         * carries an I->padI row GAP; mapping r->r would misplace Whh and leave the gap
         * rows unwritten). ---- */
        if (sub == 0) {
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            AscendC::GlobalTensor<T> padWGM;
            padWGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW));
            const bool oddW = !odda::RowsAligned(fwd::GATES * H, sizeof(T));
            const uint64_t wTensEnd =
                static_cast<uint64_t>(rowsReal) * fwd::GATES * H * sizeof(T);
            const uint32_t stageZeroW = rgnZero;
            const uint32_t stageDstW = rgnDst;
            for (uint32_t row = 0; row < rowsReal; ++row) {
                const uint32_t dstRow = (row < I) ? row : (padI + (row - I));
                if (oddW) {
                    odda::ReadRowUnaligned<T>(
                        wGM, static_cast<uint64_t>(row) * fwd::GATES * H * sizeof(T),
                        fwd::GATES * H, wTensEnd, stage[stageDstW],
                        stage[rgnChunk],
                        stage[stageZeroW]);
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = (fwd::GATES * H) * sizeof(T);   // real row: 4*H bytes
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(stage, wGM[(size_t)row * fwd::GATES * H], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                /* ⚠⚠ PER-GATE REPACK WHEN padH > H.
                 * ⚠⚠ PER-GATE REPACK WHEN padH > H. The cube reads gate g's columns at
                 */
                const uint32_t srcBase = oddW ? stageDstW : rgnChunk;
                const uint32_t dstBase = oddW ? rgnChunk : stageDstW;
                if (padH > H) {
                    for (uint32_t g = 0; g < fwd::GATES; ++g) {
                        for (uint32_t j = 0; j < H; ++j) {
                            stage.SetValue(dstBase + g * padH + j,
                                           stage.GetValue(srcBase + g * H + j));
                        }
                        for (uint32_t j = H; j < padH; ++j) {
                            stage.SetValue(dstBase + g * padH + j, static_cast<T>(0));
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = wRow * sizeof(T);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)dstRow * wRow],
                                     stage[padH > H ? dstBase : srcBase], pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* zero-fill BOTH gaps: rows [I, padI) and the tail [padI+H, padI+padH) */
            AscendC::Duplicate<T>(stage, static_cast<T>(0), wRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t row = I; row < padI; ++row) {
                AscendC::DataCopyExtParams pwz;
                pwz.blockCount = 1;
                pwz.blockLen = wRow * sizeof(T);
                pwz.srcStride = 0;
                pwz.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pwz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t row = padI + H; row < rowsPad; ++row) {
                AscendC::DataCopyExtParams pwz;
                pwz.blockCount = 1;
                pwz.blockLen = wRow * sizeof(T);
                pwz.srcStride = 0;
                pwz.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pwz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        } else if (!tdp.bDirect) {
            /* b: [4H] -> [4*padH], gate by gate. (sub0 copies W above; sub1 copies
             * b here -- a parallel restage, NOT a skipped one.) */
            AscendC::GlobalTensor<T> padBGM;
            padBGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadB));
            const uint32_t bDst = ch::CeilAlign(H + 16, al);      // dst row, past the chunk
            const uint32_t bTensEnd = (uint32_t)((size_t)fwd::GATES * H * sizeof(T));
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                odda::ReadRowUnaligned<T>(bGM,
                                          (uint32_t)((size_t)g * H * sizeof(T)),
                                          H, bTensEnd, stage[bDst], stage[rgnChunk],
                                          stage[rgnZero]);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t e = H; e < padH; ++e) {
                    stage.SetValue(bDst + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = padH * sizeof(T);   // whole padded row, aligned both sides
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padBGM[g * padH], stage[bDst], pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

/* Phase C: the seven TF outputs [T, B, H]. */
template <typename T>
__aicore__ inline void ScatterPlanes(uint32_t workerId, uint32_t workers,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<float> storeGM,
                                     AscendC::GlobalTensor<T> coAllGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi,
                                     AscendC::GlobalTensor<T> outCo,
                                     AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax,
                                     uint32_t hidReal, uint32_t blockDim,
                                     uint32_t blockBase, uint32_t blockRows)
{
    (void)blockDim;
    /* ⚠ v1.2: the staging lived at L.t1 -- the RESIDENT Layout's byte offset, which.
     * ⚠ v1.2: the staging lived at L.t1 -- the RESIDENT Layout's byte offset, which
     */
    AscendC::LocalTensor<T> buf(AscendC::TPosition::VECCALC, 0, L.plane);

    const uint32_t esz = sizeof(T);
    const bool oddH = !odda::RowsAligned(hidReal, esz);
    const uint32_t rowsAll = L.steps * L.mAll;             // T*B rows in every plane
    const uint32_t hid = L.hid;

    AscendC::GlobalTensor<T> gate[4] = {outI, outF, outCi, outO};

    if (!oddH) {
        /* FAST PATH: fully-live output (seqLenMax >= steps). */
        if (seqLenMax >= L.steps) {
            /* FAST PATH, owner-local sharded: per timestep, each cluster scatters
             * only the batch rows it WROTE, split between the two subcores (a
             * global flat split had worker N+1 read a row another cluster
             * produced -- cross-cluster MTE read misses a still-dirty L2). */
            (void)workers;
            const uint32_t sub2 = workerId % 2;
            const uint32_t rowsPer2 = (blockRows + 1) / 2;
            /* ⚠ v1.2: the stage holds [chunkRows, hid] and MUST be bounded -- the old.
             * ⚠ v1.2: the stage holds [chunkRows, hid] and MUST be bounded -- the old
             */
            const uint32_t rowsMax2 = (L.plane / L.hid > 0) ? (L.plane / L.hid) : 1;
            /* fp16 cs staging carries BOTH a T plane and a float widen plane
             * (esz + 4 bytes per element); fp32 only the float plane. */
            const uint32_t capRows = ((160 * 1024) / (esz + 4)) / hid;
            const uint32_t chunkRows = (capRows < rowsMax2) ? capRows : rowsMax2;
            AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0,
                                          (chunkRows > 0) ? chunkRows * hid : hid);
            /* gate slices via the PROVEN LoadGatePlane form (strided GM->UB read,. */
            for (uint32_t t = 0; t < L.steps; ++t) {
                const uint32_t rBeg2 = t * L.mAll + blockBase + sub2 * rowsPer2;
                const uint32_t rEnd2 =
                    (rBeg2 + rowsPer2 < t * L.mAll + blockBase + blockRows)
                        ? (rBeg2 + rowsPer2)
                        : (t * L.mAll + blockBase + blockRows);
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                for (uint32_t base = rBeg2; base < rEnd2; base += chunkRows) {
                    const uint32_t cnt = (base + chunkRows < rEnd2) ? chunkRows : (rEnd2 - base);
                    if constexpr (sizeof(T) == 2) {
                        AscendC::LocalTensor<float> stageG(
                            AscendC::TPosition::VECCALC,
                            ch::CeilAlign(chunkRows * hid * sizeof(T), 256),
                            chunkRows * hid);
                        fwd::LoadGatePlane<float>(
                            stageG, storeGM[base * fwd::GATES * hid], cnt, hid, g);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(stage, stageG, AscendC::RoundMode::CAST_RINT,
                                      cnt * hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        fwd::LoadGatePlane(stage, storeGM[base * fwd::GATES * hid], cnt, hid, g);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyParams po;
                    po.blockCount = (uint16_t)cnt;
                    po.blockLen = (uint16_t)(hidReal * esz / AscendC::ONE_BLK_SIZE);
                    po.srcStride = 0;
                    po.dstStride = 0;
                    AscendC::DataCopy(gate[g][static_cast<uint64_t>(base) * hidReal], stage, po);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            for (uint32_t p = 0; p < 3; ++p) {
                AscendC::GlobalTensor<T> dstP =
                    (p == 0) ? outCs : ((p == 1) ? outH : outCo);
                for (uint32_t base = rBeg2; base < rEnd2; base += chunkRows) {
                    const uint32_t cnt = (base + chunkRows < rEnd2) ? chunkRows : (rEnd2 - base);
                    AscendC::DataCopyParams po;
                    po.blockCount = (uint16_t)cnt;
                    po.blockLen = (uint16_t)(hidReal * esz / AscendC::ONE_BLK_SIZE);
                    po.srcStride = 0;
                    po.dstStride = 0;
                    if (p == 0) {
                        /* cs: the cAll source plane is ALWAYS fp32. fp32 outputs copy
                         * straight; fp16 outputs widen through a float staging placed
                         * right after the T staging (chunk budget above covers both). */
                        AscendC::DataCopyParams psF;
                        psF.blockCount = (uint16_t)cnt;
                        psF.blockLen = (uint16_t)(hid * 4 / AscendC::ONE_BLK_SIZE);
                        psF.srcStride = 0;
                        psF.dstStride = 0;
                        if constexpr (sizeof(T) == 2) {
                            AscendC::LocalTensor<float> stageF(
                                AscendC::TPosition::VECCALC,
                                chunkRows * hid * sizeof(T), chunkRows * hid);
                            AscendC::DataCopy(stageF, cAllGM[static_cast<uint64_t>(base + L.mAll) * hid], psF);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Cast(stage, stageF, AscendC::RoundMode::CAST_RINT,
                                          cnt * hid);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        } else {
                            AscendC::DataCopy(stage, cAllGM[static_cast<uint64_t>(base + L.mAll) * hid], psF);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    } else {
                        AscendC::GlobalTensor<T> srcP = (p == 1) ? hAllGM : coAllGM;
                        AscendC::DataCopy(stage, srcP[static_cast<uint64_t>(base + L.mAll) * hid], po);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::DataCopy(dstP[static_cast<uint64_t>(base) * hidReal], stage, po);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            }
            return;
        }
        const uint32_t rowsPer = (rowsAll + workers - 1) / workers;
        const uint32_t rBeg = workerId * rowsPer;
        const uint32_t rEnd = (rBeg + rowsPer < rowsAll) ? (rBeg + rowsPer) : rowsAll;
        AscendC::DataCopyExtParams pg;
        pg.blockCount = 1;
        pg.blockLen = hidReal * esz;
        pg.srcStride = 0;
        pg.dstStride = 0;
        for (uint32_t row = rBeg; row < rEnd; ++row) {
            const uint32_t t = row / L.mAll;
            const uint32_t rowInB = row - t * L.mAll;
            const uint32_t live = (t < seqLenMax) ? 1u : 0u;
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                if (live) {
                    if constexpr (sizeof(T) == 2) {
                        AscendC::LocalTensor<float> bufG(
                            AscendC::TPosition::VECCALC,
                            ch::CeilAlign(L.plane * sizeof(T) + 256, 256), L.plane);
                        fwd::LoadGatePlane<float>(
                            bufG, storeGM[(t * L.mAll + rowInB) * fwd::GATES * hid],
                            1, hid, g);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(buf, bufG, AscendC::RoundMode::CAST_RINT, hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        fwd::LoadGatePlane(buf, storeGM[(t * L.mAll + rowInB) *
                                                        fwd::GATES * hid],
                                           1, hid, g);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyPad(gate[g][row * hidReal], buf, pg);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            const uint32_t slot = (t + 1) * L.mAll + rowInB;
            if (live) {
                /* cAll is fp32: fp16 outputs widen through a float row staging. */
                if constexpr (sizeof(T) == 2) {
                    AscendC::LocalTensor<float> bufF(
                        AscendC::TPosition::VECCALC, hid * sizeof(T), hid);
                    AscendC::DataCopy(bufF, cAllGM[static_cast<uint64_t>(slot) * hid], hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(buf, bufF, AscendC::RoundMode::CAST_RINT, hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::DataCopy(buf, cAllGM[static_cast<uint64_t>(slot) * hid], hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outCs[static_cast<uint64_t>(row) * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (live) {
                AscendC::DataCopy(buf, hAllGM[static_cast<uint64_t>(slot) * hid], hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outH[static_cast<uint64_t>(row) * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (live) {
                AscendC::DataCopy(buf, coAllGM[static_cast<uint64_t>(slot) * hid], hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outCo[static_cast<uint64_t>(row) * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    /* ODD-H: owner-local RANGE scatter. Within one (t, plane) a cluster's owned
     * batch rows [blockBase, blockRows) form ONE contiguous run of output rows,
     * so scatter it range-wise exactly like the fast path. Writes respect the
     * 32B MTE rule on BOTH edges (an fp16 whole-row DataCopyPad with unaligned
     * blockLen traps): the <=31B head/tail edges go out via scalar SetValue
     * (alignment-free), the interior via ONE DataCopy from a 32B-phase packed
     * buffer. Reads reuse the PROVEN fast-path primitives (LoadGatePlane /
     * padded row DataCopy / fp16 float-widen + Cast for cAll) -- all
     * cluster-local: a global flat split had workers read rows another cluster
     * was still writing (cross-cluster read misses a dirty L2). */
    (void)workers;
    (void)rowsAll;
    const uint32_t sub2 = workerId % 2;
    const uint32_t rowsPer2 = (blockRows + 1) / 2;
    const uint32_t rowsMax2 = (L.plane / L.hid > 0) ? (L.plane / L.hid) : 1;
    /* T stage + fp16 float-widen stage + packed body buffer: 8B/element budget. */
    const uint32_t capRows = ((160 * 1024) / 8) / hid;
    const uint32_t chunkRows = (capRows < rowsMax2) ? capRows : rowsMax2;
    /* EXPERIMENT: one row per chunk -- every DataCopyPad src block lands at
     * stage[0] (fully aligned). Tests the 64B-src-alignment theory. */
    const uint32_t chunk = 1; (void)chunkRows;
    AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0,
                                  (chunkRows > 0) ? chunkRows * hid : hid);
    const uint32_t stageFByte = ch::CeilAlign(chunk * hid * esz, 256);
    for (uint32_t t = 0; t < L.steps; ++t) {
        const bool live = (t < seqLenMax);
        const uint32_t rBeg2 = t * L.mAll + blockBase + sub2 * rowsPer2;
        const uint32_t rEnd2 =
            (rBeg2 + rowsPer2 < t * L.mAll + blockBase + blockRows)
                ? (rBeg2 + rowsPer2)
                : (t * L.mAll + blockBase + blockRows);
        if (rBeg2 >= rEnd2) {
            continue;
        }
        for (uint32_t pl = 0; pl < 7; ++pl) {
            AscendC::GlobalTensor<T> dst =
                (pl < 4) ? gate[pl]
                         : ((pl == 4) ? outCs : ((pl == 5) ? outH : outCo));
            for (uint32_t base = rBeg2; base < rEnd2; base += chunk) {
                const uint32_t cnt =
                    (base + chunk < rEnd2) ? chunk : (rEnd2 - base);
                /* 1) load cnt PADDED rows into stage (cluster-local reads). */
                if (!live) {
                    AscendC::Duplicate<T>(stage, static_cast<T>(0), cnt * hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else if (pl < 4) {
                    if constexpr (sizeof(T) == 2) {
                        AscendC::LocalTensor<float> stageG(
                            AscendC::TPosition::VECCALC, stageFByte, chunk * hid);
                        fwd::LoadGatePlane<float>(
                            stageG,
                            storeGM[static_cast<uint64_t>(base) * fwd::GATES * hid],
                            cnt, hid, pl);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(stage, stageG, AscendC::RoundMode::CAST_RINT,
                                      cnt * hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        fwd::LoadGatePlane(
                            stage,
                            storeGM[static_cast<uint64_t>(base) * fwd::GATES * hid],
                            cnt, hid, pl);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else if (pl == 4) {
                    /* cs: the cAll source plane is ALWAYS fp32. */
                    AscendC::DataCopyParams psF;
                    psF.blockCount = (uint16_t)cnt;
                    psF.blockLen = (uint16_t)(hid * 4 / AscendC::ONE_BLK_SIZE);
                    psF.srcStride = 0;
                    psF.dstStride = 0;
                    if constexpr (sizeof(T) == 2) {
                        AscendC::LocalTensor<float> stageF(
                            AscendC::TPosition::VECCALC, stageFByte, chunk * hid);
                        AscendC::DataCopy(
                            stageF,
                            cAllGM[static_cast<uint64_t>(base + L.mAll) * hid],
                            psF);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(stage, stageF, AscendC::RoundMode::CAST_RINT,
                                      cnt * hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopy(
                            stage, cAllGM[static_cast<uint64_t>(base + L.mAll) * hid],
                            psF);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    AscendC::GlobalTensor<T> srcP = (pl == 5) ? hAllGM : coAllGM;
                    AscendC::DataCopyParams pr;
                    pr.blockCount = (uint16_t)cnt;
                    pr.blockLen = (uint16_t)(hid * esz / AscendC::ONE_BLK_SIZE);
                    pr.srcStride = 0;
                    pr.dstStride = 0;
                    AscendC::DataCopy(
                        stage, srcP[static_cast<uint64_t>(base + L.mAll) * hid], pr);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                /* 2) ONE pad-engine DataCopyPad per chunk: byte-granular
                 *    blockLen + padded src stride. MTE3 only -- K3 forbids
                 *    scalar GM writes from multiple cores. Unaligned GM dst is
                 *    legal for the pad engine (proven: fp16 H=17 / fp32 H=129
                 *    per-row forms passed). */
                AscendC::DataCopyExtParams po;
                po.blockCount = (uint16_t)cnt;
                po.blockLen = hidReal * esz;
                po.srcStride = (hid - hidReal) * esz;
                po.dstStride = 0;
                AscendC::DataCopyPad(dst[static_cast<uint64_t>(base) * hidReal],
                                     stage, po);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

}   // namespace

/* Everything dtype-agnostic about the entry; T selects the impl instantiation. */
template <typename T>
__aicore__ inline void block_lstm_impl(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    const uint32_t B = tdp.batch, I = tdp.inputSize, H = tdp.hiddenSize;
    const uint32_t Tsteps = tdp.timeStep;
    const uint32_t padI = tdp.padI, padH = tdp.padH;
    const uint32_t mBlk = tdp.rowsPerBlock;

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= B) {
        return;
    }
    /* Ragged batch: this cluster owns the smaller of mBlk and B - blockBase rows. */
    const uint32_t blockRows = (blockBase + mBlk <= B) ? mBlk : (B - blockBase);

    /* Workspace offsets are BYTES (see TilingFunc); igates is ALWAYS fp32. */
    __gm__ uint8_t* ws = (__gm__ uint8_t*)workspace;

    AscendC::GlobalTensor<T> xGM, wGM, bGM;
    AscendC::GlobalTensor<T> h0GM, c0GM, hAllGM;
    AscendC::GlobalTensor<float> storeGM;  /* ALWAYS-fp32 store plane (paradigm 10.2) */
    AscendC::GlobalTensor<float> cAllGM;   /* ALWAYS-fp32 carry plane */
    AscendC::GlobalTensor<float> igGM;
    AscendC::GlobalTensor<T> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<T> oI, oCs, oF, oO, oCi, oCo, oH;
    xGM.SetGlobalBuffer((__gm__ T*)x);
    wGM.SetGlobalBuffer((__gm__ T*)w);
    bGM.SetGlobalBuffer((__gm__ T*)b);
    h0GM.SetGlobalBuffer((__gm__ T*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ T*)cs_prev);
    igGM.SetGlobalBuffer((__gm__ float*)(ws + tdp.offIgates));
    hAllGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offHAll));
    cAllGM.SetGlobalBuffer((__gm__ float*)(ws + tdp.offCAll));
    storeGM.SetGlobalBuffer((__gm__ float*)(ws + tdp.offStore));
    wciGM.SetGlobalBuffer((__gm__ T*)wci);
    wcfGM.SetGlobalBuffer((__gm__ T*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ T*)wco);
    oI.SetGlobalBuffer((__gm__ T*)out_i);
    oCs.SetGlobalBuffer((__gm__ T*)out_cs);
    oF.SetGlobalBuffer((__gm__ T*)out_f);
    oO.SetGlobalBuffer((__gm__ T*)out_o);
    oCi.SetGlobalBuffer((__gm__ T*)out_ci);
    oCo.SetGlobalBuffer((__gm__ T*)out_co);
    oH.SetGlobalBuffer((__gm__ T*)out_h);

    /* On-chip layouts are PRECOMPUTED by TilingFunc into the tiling blob. The kernel reads the
     * same structs both sides filled once; only the per-core views (blockBase,
     * blockRows, RowStripe) are still derived here. */
    const proj::Layout& PL = tdp.projL;
    const fwd::Layout& L = tdp.fwdL;
    /* ⚠ SL's mAll = B: the slab loop's GM addressing strides by the FULL batch per
     * timestep (see VectorLoopSlab's sOff/oOff note); valid when tiledB, else unread. */
    const fwd::SlabLayout& SL = tdp.slabL;

    if ASCEND_IS_AIV {
        /* Phase 0: restage x/w/b into padded workspace copies -- ONLY where padding is. */
        if (!tdp.xDirect || !tdp.wDirect || !tdp.bDirect) {
            PadInputsToWs(xGM, wGM, bGM, ws, tdp, blockBase, mBlk, B, I, H, padI, padH,
                          Tsteps);
        }
        /* padX producer flush: per-line over THIS cluster's rows only, on sub0 only.
         * The old ENTIRE form ignored the tensor and nuked the shared cache while
         * the partner subcore (and other clusters) were still mid-restage. */
        if (AscendC::GetSubBlockIdx() == 0) {
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
            const uint64_t xRows =
                (static_cast<uint64_t>(Tsteps) * B) * padI * sizeof(T);
            for (uint64_t off = 0; off < xRows; off += 32) {
                AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                    padXGM[off / sizeof(T)]);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        /* Per-cluster round: the cube may now read padX (this cluster's rows) and
         * padW/padB (globally landed). Every AIV rides it -- the flag is a barrier
         * that needs both subcores. */
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
        /* Cube counterpart of the phase-0 round. */
        sh::CubeWaitVec();
        sh::CubeSignalVec();
        AscendC::GlobalTensor<T> padXGM, padWGM, padBGM;
        padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
        padWGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW));
        padBGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadB));
        /* The wave loops read the user tensors directly under the direct flags; the
         * padded workspace copies only exist where the flags are clear. */
        AscendC::GlobalTensor<T>& xSrc = tdp.xDirect ? xGM : padXGM;
        AscendC::GlobalTensor<T>& wSrc = tdp.wDirect ? wGM : padWGM;
        AscendC::GlobalTensor<T>& bSrc = tdp.bDirect ? bGM : padBGM;
        if (!tdp.tiledA) {
            proj::CubeProject(xSrc, wSrc, bSrc, blockBase, PL);
            proj::CubeBoundary();
        } else {
            const proj::WaveLayout& WL = tdp.waveL;
            proj::CubeProjectWaves(xSrc, wSrc, bSrc, blockBase, B, Tsteps, mBlk, WL);
            proj::CubeBoundary();
        }
        AscendC::GlobalTensor<T> wHhT;
        if (tdp.wDirect) {
            /* User w directly: the Whh block starts at row I (past Wx), row stride is
             * the REAL 4*H -- which equals 4*padH because wDirect implies padH == H. */
            wHhT.SetGlobalBuffer((__gm__ T*)w + (size_t)I * fwd::GATES * H);
        } else {
            wHhT.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW +
                                   (size_t)padI * fwd::GATES * padH * sizeof(T)));
        }
        if (!tdp.tiledB) {
            fwd::CubeLoop(wHhT, blockBase, L);
        } else {
            /* v1.2: the slab loop's A side reads h_{t-1} from the hAll WS plane (slot
             * t) -- no L1 feedback tile. hAllGM is the [T+1, B, padH] view the vector
             * half already stores into. */
            AscendC::GlobalTensor<T> hAllT;
            hAllT.SetGlobalBuffer((__gm__ T*)(ws + tdp.offHAll));
            fwd::CubeLoopSlab(wHhT, hAllT, SL, Tsteps, mBlk, blockBase);
        }
        /* ARRIVE at the pre-scatter grid barrier from the cube side too: SyncAll is a. */
        AscendC::SyncAll<true>();
    }
    if ASCEND_IS_AIV {
        /* ⚠ seq_len_max is read from the RUNTIME INPUT TENSOR, not TilingData: the.
         * ⚠ seq_len_max is read from the RUNTIME INPUT TENSOR, not TilingData: the
         * ⚠ FALLBACK TO TilingData.seqLenMax: under GEIR the seq_len_max input is fed
         */
        uint32_t seqLen = tdp.seqLenMax;
        {
            AscendC::GlobalTensor<int64_t> slmGM;
            slmGM.SetGlobalBuffer((__gm__ int64_t*)seq_len_max);
            const int64_t v = slmGM.GetValue(0);
            if (v >= 0 && v <= (int64_t)Tsteps) {
                seqLen = (uint32_t)v;
            }
        }
        /* Phase A vector half: resident or wave, per tdp.tiledA. */
        printf("[MK] path tb=%d B=%d H=%d I=%d T=%d mBlk=%d bd=%d\n",
               (int)tdp.tiledB, (int)B, (int)H, (int)I, (int)Tsteps, (int)mBlk,
               (int)tdp.blockDim);
        if (!tdp.tiledA) {
            proj::VectorProject(igGM, blockBase, PL);
            proj::VectorBoundary();
        } else {
            const proj::WaveLayout& WL = tdp.waveL;
            proj::VectorProjectWaves(igGM, blockBase, B, Tsteps, mBlk, WL);
            proj::VectorBoundary();
        }
        AscendC::GlobalTensor<T> coAllGM;
        coAllGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offCo));
        /* ⚠ slab mode needs the CHUNK-relative stripe (SL.m = rowChunkB), not the
         * cluster's full mBlk: the slab planes are [rowChunkB, ...] and a full-mBlk
         * stripe would read past every plane (timeout/trap on device). */
        /* ⚠ RESIDENT mode needs the RAGGED stripe (blockRows), not the parent L.m.
         * ⚠ RESIDENT mode needs the RAGGED stripe (blockRows), not the parent L.m:
         */
        const ch::RowStripe stripe = ch::DrainStripe(
            tdp.tiledB ? SL.m : blockRows, fwd::SPLIT,
            AscendC::GetSubBlockIdx());
        if (!tdp.tiledB) {
            fwd::VectorLoop(stripe, blockBase, igGM, coAllGM, h0GM, c0GM, hAllGM, cAllGM, storeGM,
                            oCo, 1, L, wciGM, wcfGM, wcoGM,
                            tdp.forgetBias, tdp.cellClip, tdp.usePeephole, tdp.gateOrder, H);
        } else {
            fwd::VectorLoopSlab(stripe, blockBase, igGM, coAllGM, h0GM, c0GM, hAllGM, cAllGM,
                                storeGM, oCo, 1, SL, mBlk, wciGM, wcfGM, wcoGM,
                                tdp.forgetBias, tdp.cellClip, tdp.usePeephole, tdp.gateOrder, H);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        /* GRID BARRIER FIRST: every cluster's recurrence is now complete. The
         * ENTIRE_DATA_CACHE clean below ignores its tensor argument and
         * invalidates the WHOLE shared cache -- running it before this barrier
         * let one cluster's clean drop OTHER clusters' still-in-flight state
         * writes (the measured slot-1 row-0 first-block loss: written-correct
         * at the write site, garbage at pre-scatter, same run). */
        AscendC::SyncAll<true>();
        /* Flush the phase-B output WS planes so the cross-cluster ScatterPlanes can read
         * OTHER clusters' rows from GM (a bare SyncAll is a barrier, not a cache flush).
         * ⚠ SUB0 ONLY: two subcores cleaning the shared cache CONCURRENTLY lets a
         * clean pass drop the partner's lines that land mid-clean. */
        /* BOTH subcores flush their own dirty WS lines before the grid barrier:
         * dirty lines are readable through L2, but natural eviction under the
         * scatter's traffic pressure DROPS them -- every writer flushes its own
         * planes here (rule 5: on the core that wrote). ⚠ the store plane's
         * pad-engine lines are the known residual loss (i-gate blocks); see the
         * store note in VectorLoopSlab. */
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                        AscendC::DcciDst::CACHELINE_OUT>(storeGM);
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                        AscendC::DcciDst::CACHELINE_OUT>(hAllGM);
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                        AscendC::DcciDst::CACHELINE_OUT>(cAllGM);
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                        AscendC::DcciDst::CACHELINE_OUT>(coAllGM);
        AscendC::PipeBarrier<PIPE_ALL>();
        /* Second grid barrier: every cluster's clean completes before ANY scatter
         * traffic (MTE2 reads of the flushed planes / MTE3 output writes). */
        AscendC::SyncAll<true>();
        const uint32_t workerId = cluster * 2 + AscendC::GetSubBlockIdx();
        const uint32_t workers = tdp.blockDim * 2;
        ScatterPlanes(workerId, workers, hAllGM, cAllGM, storeGM, coAllGM,
                      oI, oCs, oF, oO, oCi, oCo, oH, L, seqLen, H, tdp.blockDim,
                      blockBase, blockRows);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void block_lstm(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    /* Compile-time dtype: the binary pipeline injects DTYPE_X per variant
     *. */
    block_lstm_impl<DTYPE_X>(seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                             out_i, out_cs, out_f, out_o, out_ci, out_co, out_h,
                             workspace, tiling);
}
