/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FmPartloadProcessor: fmap chunked over Cin through the shared two-buffer L1
 * ping-pong, weight one-shot fullload into L1. Reuses CinSplitProcessor's cin
 * block loop with loadWeight=false (composition, no duplicated loop code).
 */
#ifndef FM_PARTLOAD_PROCESSOR_H
#define FM_PARTLOAD_PROCESSOR_H

#include "../cin_split/cin_split_processor.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData>
struct FmPartloadProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    using State = CinState<BlockCtx, TilingData>;

    // IsFmPartload=true restores the legacy __NPU_ARCH__==5102 Mmad fixShiftVal
    // guard (instead of the cin-split __DAV_35_FAMILY__ guard).
    CinSplitProcessor<BlockCtx, TilingData, true> base_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;

    // FM-partload uses the host-decided kAL1 to derive cinL1 (one fmap L1 buffer
    // sized by aL1SpaceSize), unlike the cin-split heuristic.
    __aicore__ inline void InitStateFm(const BlockCtx& bc, const TilingData& tiling, State& s) const
    {
        constexpr uint32_t GK0 = BlockCtx::GK0;
        constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
        uint32_t coutAligned = static_cast<uint32_t>(AlignB(tiling.cout, GN0));
        uint32_t k1Total = bc.k1Total;
        s.n1Total = coutAligned / GN0;
        s.n1PerCore = bc.n1PerCore;
        s.orgWin = static_cast<uint32_t>(tiling.win);
        s.l1Pingpong = 0;
        s.l0pp = 0;
        // The per-buffer size comes from the tiling (aL1SpaceSize), so the A1
        // buffer count must mirror the tiling's pBufferFlag bit3 (AL1_DB): a
        // single buffer with serialized cin-block preloads when the bit is off,
        // with weight/bias/scale placed right after it.
        s.al1Db = (tiling.pBufferFlag & AL1_DB_FLAG) != 0;

        s.cinL1 = static_cast<uint32_t>(AlignB(tiling.kAL1 / tiling.kernelHxkernelW, GK0));
        s.cinL1Blocks = static_cast<uint32_t>(CeilDiv(AlignB(tiling.singleCoreCi, GK0Fmap), s.cinL1));

        if constexpr (BlockCtx::isHw) {
            uint32_t wiStart = bc.woIdxStart * tiling.strideW;
            uint32_t wiEnd = wiStart + (bc.actualWo - 1) * tiling.strideW + tiling.dilationW * (tiling.kw - 1);
            uint32_t wiTotal = wiEnd - wiStart + 1;
            bool leftPad = (wiStart < tiling.padLeft);
            bool rightPad = (wiEnd >= static_cast<uint32_t>(tiling.win) + tiling.padLeft);
            uint32_t padL = leftPad ? (tiling.padLeft - wiStart) : 0u;
            uint32_t padR = rightPad ? (wiEnd - (static_cast<uint32_t>(tiling.win) + tiling.padLeft) + 1) : 0u;
            s.orgWin = wiTotal - padL - padR;
        }

        s.al1BufBytes = tiling.aL1SpaceSize;
        uint32_t al1ElemPerBuf = tiling.aL1SpaceSize / sizeof(FmapT);

        ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout;
        s.l1 = l1Layout(tiling, s.al1Db ? 2 : 1, al1ElemPerBuf, k1Total * s.n1PerCore * GN0 * GK0);
    }

    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!bc.active || bc.actualCo == 0 || bc.singleCoreBatch == 0)
            return;
        State s;
        InitStateFm(bc, tiling, s);

        GlobalTensor<BiasT> biasGm;
        GlobalTensor<OutputT> outputGm;
        GlobalTensor<Output1T> output1Gm;
        GlobalTensor<uint64_t> scale0Gm, scale1Gm;
        GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
        setupGm_(bc, tiling, x, filter, bias, y, ep, 0, 0, 0, s.fmapGm, s.filterGm, biasGm, outputGm, output1Gm,
                 scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

        loadBiasScale_(bc, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, s.l1);
        LocalTensor<WeightT> bl1Full(TPosition::B1, s.l1.bl1OffBytes, s.l1.bl1ElemCount);
        loadWeight_(bc, tiling, s.filterGm, bl1Full);

        SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
        // Gate every later Fixpipe on the bias/scale/relu L1 copy. Legacy
        // behaviour armed this whenever the (single) bias load ran, regardless
        // of hasBias — vector quant/relu must be covered too.
        SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;

        uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
        uint32_t kL0Iters = static_cast<uint32_t>(CeilDiv(bc.kTotalFmap, kL0));
        bool needLoadBias = true;
        if constexpr (BlockCtx::isHw) {
            ProcessHw(bc, tiling, s, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0, kL0Iters, y, y1, x,
                      needLoadBias);
        } else {
            ProcessM(bc, tiling, s, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0, kL0Iters, y, y1, x,
                     needLoadBias);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        if (tiling.hasBias && tiling.nL0 == tiling.nBL1) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        }
    }

private:
    __aicore__ inline void ProcessM(const BlockCtx& bc, const TilingData& tiling, State& s,
                                    GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                    GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                    uint32_t kL0, uint32_t kL0Iters, GM_ADDR y, GM_ADDR y1, GM_ADDR x,
                                    bool& needLoadBias) const
    {
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
            bc.curBatchIdx = bc.batchStart + b;
            uint64_t batchFmapOff = static_cast<uint64_t>(bc.curBatchIdx) * tiling.cin * tiling.hin * tiling.win;
            s.fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff,
                                     tiling.cin * tiling.hin * tiling.win);
            bool hasNextBatch = (b + 1 < bc.singleCoreBatch);
            uint32_t nextBatchIdx = bc.batchStart + b + 1;
            bool firstCinPrefetched = false;
            for (uint32_t mOff = 0; mOff < bc.actualM; mOff += bc.hoL0) {
                uint32_t curM = bc.hoL0;
                if (mOff + curM > bc.actualM)
                    curM = bc.actualM - mOff;
                uint32_t curHi, padTop, hiLoadOff;
                base_.CalcChunkFmap(bc, tiling, mOff, curM, curHi, padTop, hiLoadOff);

                uint32_t nextHi = 0, nextHiLoadOff = 0, dumpTop;
                bool hasNext = (mOff + curM) < bc.actualM;
                if (hasNext) {
                    uint32_t nCurM = bc.hoL0;
                    if (mOff + curM + nCurM > bc.actualM)
                        nCurM = bc.actualM - (mOff + curM);
                    base_.CalcChunkFmap(bc, tiling, mOff + curM, nCurM, nextHi, dumpTop, nextHiLoadOff);
                }

                uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
                for (uint32_t nOff = 0; nOff < bc.actualCo; nOff += tiling.nL0) {
                    uint32_t curN = tiling.nL0;
                    if (nOff + curN > bc.actualCo)
                        curN = bc.actualCo - nOff;
                    LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                    bool chunkPrefetched = (b > 0) || (mOff > 0) || (nOff > 0);
                    NextUnitInfo nu;
                    nu.hasNextN = (nOff + curN < bc.actualCo);
                    nu.hasNextUnit = hasNext || hasNextBatch;
                    nu.nextIsBatch = !hasNext && hasNextBatch;
                    nu.nextBatchIdx = nextBatchIdx;
                    if (hasNext) {
                        nu.nextHi = nextHi;
                        nu.nextHiLoadOff = nextHiLoadOff;
                        nu.nextWi = s.orgWin;
                        nu.nextWiLoadOff = 0;
                    } else if (hasNextBatch) {
                        uint32_t nCurM = bc.hoL0;
                        if (nCurM > bc.actualM)
                            nCurM = bc.actualM;
                        uint32_t dT;
                        base_.CalcChunkFmap(bc, tiling, 0, nCurM, nu.nextHi, dT, nu.nextHiLoadOff);
                        nu.nextWi = s.orgWin;
                        nu.nextWiLoadOff = 0;
                    }
                    base_.RunChunkCinBlocks(bc, tiling, s, cl0, curHi, padTop, hiLoadOff, s.orgWin, 0, 0, 0, mOff, curM,
                                            kL0, kL0Iters, false, firstCinPrefetched || chunkPrefetched, nu, x, 0, nOff,
                                            curN, needLoadBias);
                    firstCinPrefetched = hasNext;

                    base_.copyOut_.template DoCopyOut<OutputT, 0>(
                        bc, tiling, y, cl0, s.l1, bc.mIdxStart + mOff, curM, curMAlign, curN, 1,
                        static_cast<uint32_t>(hwOut), nOff, 0, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                    if (tiling.dualOutput) {
                        base_.copyOut_.template DoCopyOut<Output1T, 1>(
                            bc, tiling, y1, cl0, s.l1, bc.mIdxStart + mOff, curM, curMAlign, curN, 1,
                            static_cast<uint32_t>(hwOut), nOff, 0, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                    }
                }
            }
        }
    }

    __aicore__ inline void ProcessHw(const BlockCtx& bc, const TilingData& tiling, State& s,
                                     GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                     GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                     uint32_t kL0, uint32_t kL0Iters, GM_ADDR y, GM_ADDR y1, GM_ADDR x,
                                     bool& needLoadBias) const
    {
        uint32_t wout = static_cast<uint32_t>(tiling.wout);
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * wout;
        bool needRowSplit = (bc.actualWo < wout);
        for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
            bc.curBatchIdx = bc.batchStart + b;
            if (b > 0) {
                uint64_t batchFmapOff = static_cast<uint64_t>(bc.curBatchIdx) * tiling.cin * tiling.hin * tiling.win;
                s.fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff,
                                         tiling.cin * tiling.hin * tiling.win);
            }
            bool hasNextBatch = (b + 1 < bc.singleCoreBatch);
            uint32_t nextBatchIdx = bc.batchStart + b + 1;
            bool firstCinPrefetched = false;
            bool firstChunk = true;
            for (uint32_t hoOff = 0; hoOff < bc.actualHo; hoOff += bc.hoL0) {
                uint32_t curHo = bc.hoL0;
                if (hoOff + curHo > bc.actualHo)
                    curHo = bc.actualHo - hoOff;
                for (uint32_t woOff = 0; woOff < bc.actualWo; woOff += bc.woL0) {
                    uint32_t curWo = bc.woL0;
                    if (woOff + curWo > bc.actualWo)
                        curWo = bc.actualWo - woOff;
                    uint32_t curM = curHo * curWo;
                    uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
                    uint32_t curHi, padTop, hiLoadOff;
                    base_.CalcChunkFmap(bc, tiling, hoOff, curHo, curHi, padTop, hiLoadOff);
                    uint32_t curWi;
                    int32_t padLeft, padRight;
                    uint32_t wiLoadOff;
                    base_.CalcChunkFmapW(bc, tiling, woOff, curWo, curWi, padLeft, padRight, wiLoadOff);

                    uint32_t nHoOff = hoOff;
                    uint32_t nWoOff = woOff + bc.woL0;
                    if (nWoOff >= bc.actualWo) {
                        nWoOff = 0;
                        nHoOff = hoOff + bc.hoL0;
                    }
                    bool hasNext = (nHoOff < bc.actualHo);
                    uint32_t nextHi, nextHiLoadOff, nextWi, nextWiLoadOff;
                    if (hasNext) {
                        uint32_t nCurHo = bc.hoL0;
                        if (nHoOff + nCurHo > bc.actualHo)
                            nCurHo = bc.actualHo - nHoOff;
                        uint32_t nCurWo = bc.woL0;
                        if (nWoOff + nCurWo > bc.actualWo)
                            nCurWo = bc.actualWo - nWoOff;
                        uint32_t dT;
                        int32_t dL, dR;
                        base_.CalcChunkFmap(bc, tiling, nHoOff, nCurHo, nextHi, dT, nextHiLoadOff);
                        base_.CalcChunkFmapW(bc, tiling, nWoOff, nCurWo, nextWi, dL, dR, nextWiLoadOff);
                    }

                    uint32_t outOff = (bc.hoIdxStart + hoOff) * wout + bc.woIdxStart + woOff;
                    uint32_t fpMSize = needRowSplit ? curWo : curM;
                    uint32_t fpDnNum = needRowSplit ? curHo : 1;
                    uint32_t fpDstDnStride = needRowSplit ? wout : static_cast<uint32_t>(hwOut);
                    for (uint32_t nOff = 0; nOff < bc.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > bc.actualCo)
                            curN = bc.actualCo - nOff;
                        LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                        NextUnitInfo nu;
                        nu.hasNextN = (nOff + curN < bc.actualCo);
                        nu.hasNextUnit = hasNext || hasNextBatch;
                        nu.nextIsBatch = !hasNext && hasNextBatch;
                        nu.nextBatchIdx = nextBatchIdx;
                        if (hasNext) {
                            nu.nextHi = nextHi;
                            nu.nextHiLoadOff = nextHiLoadOff;
                            nu.nextWi = nextWi;
                            nu.nextWiLoadOff = nextWiLoadOff;
                        } else if (hasNextBatch) {
                            uint32_t nCurHo = bc.hoL0;
                            if (nCurHo > bc.actualHo)
                                nCurHo = bc.actualHo;
                            uint32_t nCurWo = bc.woL0;
                            if (nCurWo > bc.actualWo)
                                nCurWo = bc.actualWo;
                            uint32_t dT;
                            int32_t dL, dR;
                            base_.CalcChunkFmap(bc, tiling, 0, nCurHo, nu.nextHi, dT, nu.nextHiLoadOff);
                            base_.CalcChunkFmapW(bc, tiling, 0, nCurWo, nu.nextWi, dL, dR, nu.nextWiLoadOff);
                        }
                        base_.RunChunkCinBlocks(bc, tiling, s, cl0, curHi, padTop, hiLoadOff, curWi,
                                                static_cast<uint32_t>(padLeft), static_cast<uint32_t>(padRight),
                                                wiLoadOff, hoOff, curM, kL0, kL0Iters, false,
                                                firstCinPrefetched || !firstChunk || nOff > 0 || (b > 0), nu, x, 0,
                                                nOff, curN, needLoadBias);
                        firstChunk = false;
                        firstCinPrefetched = hasNext;

                        base_.copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, s.l1, outOff, fpMSize,
                                                                      curMAlign, curN, fpDnNum, fpDstDnStride, nOff, 0,
                                                                      scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                        if (tiling.dualOutput) {
                            base_.copyOut_.template DoCopyOut<Output1T, 1>(
                                bc, tiling, y1, cl0, s.l1, outOff, fpMSize, curMAlign, curN, fpDnNum, fpDstDnStride,
                                nOff, 0, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                        }
                    }
                }
            }
        }
    }
};

} // namespace small_conv

#endif // FM_PARTLOAD_PROCESSOR_H
