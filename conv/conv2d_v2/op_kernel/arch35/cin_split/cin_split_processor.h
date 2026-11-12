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
 * CinSplitProcessor: cin-direction L1 split. fmap streams through a persistent
 * two-buffer L1 ping-pong, weight is loaded per cin-block, and all cin blocks
 * accumulate into one L0C tile per chunk. Keeps the FULL ops-nn feature set
 * (groups, NHWC in/out, inner-batch, N-split, dual-output).
 */
#ifndef CIN_SPLIT_PROCESSOR_H
#define CIN_SPLIT_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData>
struct CinState {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    GlobalTensor<FmapT> fmapGm;
    GlobalTensor<WeightT> filterGm;
    L1Layout l1;
    uint32_t cinL1;
    uint32_t cinL1Blocks;
    uint32_t n1Total;
    uint32_t n1PerCore;
    uint32_t al1BufBytes;
    uint32_t orgWin;
    uint32_t l1Pingpong;
    uint32_t l0pp;
    // A1 double-buffering switch. Cin-split derives al1BufBytes from chunk
    // geometry and always keeps it on; fm-partload (tiling-sized buffers)
    // mirrors the tiling's pBufferFlag bit3 (AL1_DB) into it.
    bool al1Db;
};

// Prefetch target issued at the last cin block of a chunk:
//   1) next N tile (same window), 2) next spatial chunk, 3) next batch's chunk 0.
struct NextUnitInfo {
    bool hasNextN;
    bool hasNextUnit;
    bool nextIsBatch;
    uint32_t nextBatchIdx;
    uint32_t nextHi;
    uint32_t nextHiLoadOff;
    uint32_t nextWi;
    uint32_t nextWiLoadOff;
};

template <typename BlockCtx, typename TilingData, bool IsFmPartload = false>
struct CinSplitProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
    using State = CinState<BlockCtx, TilingData>;

    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    // IsFmPartload preserves the legacy __NPU_ARCH__==5102 guard for the
    // fm-partload variant (vs __DAV_35_FAMILY__ for cin-split/full-load).
    InitMmadParamsTool<BlockCtx, TilingData, IsFmPartload> initMmadParams_;
    CopyOutTool<BlockCtx, TilingData> copyOut_;

    // --------------------------------------------------------------- Init
    __aicore__ inline void InitState(const BlockCtx& bc, const TilingData& tiling, State& s) const
    {
        // Transients stay local: they are not needed after the layout is built.
        uint32_t coutAligned = static_cast<uint32_t>(AlignB(tiling.cout, GN0));
        uint32_t k1Total = bc.k1Total;
        s.n1Total = coutAligned / GN0;
        s.n1PerCore = bc.n1PerCore;
        s.orgWin = static_cast<uint32_t>(tiling.win);
        s.l1Pingpong = 0;
        s.l0pp = 0;
        // Self-splitting user of the chunk loop: the per-buffer size comes from
        // the chunk geometry, so the double buffer is always kept.
        s.al1Db = true;

        s.cinL1 = bc.cinAligned;
        if (tiling.kernelHxkernelW == 1) {
            if (bc.cinAligned >= CIN_L1_SPLIT_QUARTER * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
                s.cinL1 = static_cast<uint32_t>(AlignB(bc.cinAligned / CIN_L1_SPLIT_QUARTER, GK0));
            } else if (bc.cinAligned >= CIN_L1_SPLIT_HALF * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
                s.cinL1 = static_cast<uint32_t>(AlignB(bc.cinAligned / CIN_L1_SPLIT_HALF, GK0));
            }
        } else {
            if (bc.cinAligned >= CIN_L1_SPLIT_QUARTER * GK0) {
                s.cinL1 = static_cast<uint32_t>(AlignB(bc.cinAligned / CIN_L1_SPLIT_QUARTER, GK0));
            } else if (bc.cinAligned >= CIN_L1_SPLIT_HALF * GK0) {
                s.cinL1 = static_cast<uint32_t>(AlignB(bc.cinAligned / CIN_L1_SPLIT_HALF, GK0));
            }
        }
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

        uint32_t maxHoRelEnd = BlockCtx::isHw ? (bc.hoL0 - 1) : ((bc.hoL0 + tiling.wout - 2) / tiling.wout);
        uint32_t maxHiL1 = maxHoRelEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + tiling.padTop + 1;
        uint32_t hinFull = static_cast<uint32_t>(tiling.hin) + tiling.padTop + tiling.padBottom;
        if (maxHiL1 > hinFull)
            maxHiL1 = hinFull;

        uint32_t al1ElemPerBuf = maxHiL1 * s.orgWin * s.cinL1;
        s.al1BufBytes = al1ElemPerBuf * sizeof(FmapT);

        ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout;
        s.l1 = l1Layout(tiling, 2, al1ElemPerBuf, k1Total * s.n1PerCore * GN0 * GK0);
    }

    // Largest factor of (cinL1*kernelHxW/GK0) not exceeding kL0/GK0, in K0 units.
    __aicore__ inline uint32_t CalcKL0(const TilingData& tiling, const State& s) const
    {
        uint32_t kL1OverK0 = s.cinL1 * tiling.kernelHxkernelW / GK0;
        uint32_t maxFactor = kL1OverK0 / 2;
        uint32_t maxAllowedFactor = tiling.kL0 / GK0;
        uint32_t upperBound = (maxFactor < maxAllowedFactor) ? maxFactor : maxAllowedFactor;
        for (uint32_t i = upperBound; i > 0; --i) {
            if (kL1OverK0 % i == 0)
                return i * GK0;
        }
        return GK0;
    }

    __aicore__ inline void CalcChunkFmap(const BlockCtx& bc, const TilingData& tiling, uint32_t mOff, uint32_t curM,
                                         uint32_t& curHi, uint32_t& padTop, uint32_t& hiLoadOff) const
    {
        uint32_t hoStart;
        uint32_t hoEnd;
        if constexpr (BlockCtx::isHw) {
            hoStart = bc.hoIdxStart + mOff;
            hoEnd = hoStart + curM - 1;
        } else {
            hoStart = (bc.mIdxStart + mOff) / tiling.wout;
            hoEnd = (bc.mIdxStart + mOff + curM - 1) / tiling.wout;
        }
        uint32_t hoRelEnd = hoEnd - hoStart;
        uint32_t hiStart = hoStart * tiling.strideH;
        uint32_t hiEnd = hoEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1);
        if (hiStart < tiling.padTop) {
            padTop = tiling.padTop - hiStart;
            hiLoadOff = 0;
        } else {
            padTop = 0;
            hiLoadOff = hiStart - tiling.padTop;
        }
        uint32_t needHi = hoRelEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1) - padTop + 1;
        uint32_t maxGmRows = static_cast<uint32_t>(tiling.hin) - hiLoadOff;
        curHi = (needHi > maxGmRows) ? maxGmRows : needHi;
    }

    __aicore__ inline void CalcChunkFmapW(const BlockCtx& bc, const TilingData& tiling, uint32_t woOff, uint32_t curWo,
                                          uint32_t& curWi, int32_t& padLeft, int32_t& padRight,
                                          uint32_t& wiLoadOff) const
    {
        if constexpr (!BlockCtx::isHw) {
            curWi = 0;
            padLeft = 0;
            padRight = 0;
            wiLoadOff = 0;
            return;
        }
        uint32_t woStart = bc.woIdxStart + woOff;
        uint32_t woEnd = woStart + curWo - 1;
        uint32_t wiStart = woStart * tiling.strideW;
        uint32_t wiEnd = woEnd * tiling.strideW + tiling.dilationW * (tiling.kw - 1);
        curWi = wiEnd - wiStart + 1;
        padLeft = 0;
        padRight = 0;
        wiLoadOff = wiStart;
        if (wiStart < tiling.padLeft) {
            padLeft = static_cast<int32_t>(tiling.padLeft - wiStart);
            curWi -= static_cast<uint32_t>(padLeft);
            wiLoadOff = 0;
        } else {
            wiLoadOff = wiStart - tiling.padLeft;
        }
        if (wiEnd >= static_cast<uint32_t>(tiling.win) + tiling.padLeft) {
            padRight = static_cast<int32_t>(wiEnd - (static_cast<uint32_t>(tiling.win) + tiling.padLeft) + 1);
            curWi -= static_cast<uint32_t>(padRight);
        }
    }

    __aicore__ inline void LoadFmapL1Chunk(const TilingData& tiling, State& s, uint32_t bufIdx, uint32_t curHi,
                                           uint32_t hiLoadOff, uint32_t curWi, uint32_t wiLoadOff, uint32_t cinOff,
                                           uint32_t curCin) const
    {
        uint32_t elemCount = curHi * curWi * curCin;
        LocalTensor<FmapT> al1(TPosition::A1, bufIdx * s.al1BufBytes, elemCount);
        if constexpr (BlockCtx::isNHWCin) {
            Nd2NzParams p;
            if constexpr (BlockCtx::isHw) {
                if (curWi == static_cast<uint32_t>(tiling.win)) {
                    p.ndNum = 1;
                    p.nValue = curHi * curWi;
                    p.srcNdMatrixStride = 0;
                    p.dstNzMatrixStride = 0;
                } else {
                    p.ndNum = curHi;
                    p.nValue = curWi;
                    p.srcNdMatrixStride = static_cast<uint32_t>(tiling.win * tiling.cin);
                    p.dstNzMatrixStride = curWi * GK0;
                }
                p.dValue = curCin;
                p.srcDValue = static_cast<uint32_t>(tiling.cin);
                p.dstNzC0Stride = curHi * curWi;
                p.dstNzNStride = 1;
                uint64_t gmOff = static_cast<uint64_t>(hiLoadOff) * tiling.win * tiling.cin +
                                 static_cast<uint64_t>(wiLoadOff) * tiling.cin + cinOff;
                DataCopy(al1, s.fmapGm[gmOff], p);
            } else {
                p.ndNum = 1;
                p.nValue = curHi * curWi;
                p.dValue = curCin;
                p.srcDValue = static_cast<uint32_t>(tiling.cin);
                p.srcNdMatrixStride = 0;
                p.dstNzC0Stride = curHi * curWi;
                p.dstNzNStride = 1;
                p.dstNzMatrixStride = 0;
                uint64_t gmOff = static_cast<uint64_t>(hiLoadOff) * curWi * tiling.cin + cinOff;
                DataCopy(al1, s.fmapGm[gmOff], p);
            }
        } else {
            Dn2NzParams p;
            if constexpr (BlockCtx::isHw) {
                if (curWi == static_cast<uint32_t>(tiling.win)) {
                    p.dnNum = 1;
                    p.nValue = curHi * curWi;
                    p.srcDnMatrixStride = 0;
                    p.dstNzMatrixStride = 0;
                } else {
                    p.dnNum = curHi;
                    p.nValue = curWi;
                    p.srcDnMatrixStride = static_cast<uint32_t>(tiling.win);
                    p.dstNzMatrixStride = curWi * GK0;
                }
                p.dValue = curCin;
                p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                p.dstNzC0Stride = curHi * curWi;
                p.dstNzNStride = 1;
                uint64_t gmOff = static_cast<uint64_t>(cinOff) * tiling.hin * tiling.win +
                                 static_cast<uint64_t>(hiLoadOff) * tiling.win + wiLoadOff;
                DataCopy(al1, s.fmapGm[gmOff], p);
            } else {
                p.dnNum = 1;
                p.nValue = curHi * curWi;
                p.dValue = curCin;
                p.srcDnMatrixStride = 0;
                p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                p.dstNzC0Stride = curHi * curWi;
                p.dstNzNStride = 1;
                p.dstNzMatrixStride = 0;
                uint64_t gmOff = static_cast<uint64_t>(cinOff) * tiling.hin * tiling.win +
                                 static_cast<uint64_t>(hiLoadOff) * curWi;
                DataCopy(al1, s.fmapGm[gmOff], p);
            }
        }
    }

    __aicore__ inline void LoadWeightL1Block(const BlockCtx& bc, const TilingData& tiling, State& s, uint32_t kOff,
                                             uint32_t curK) const
    {
        uint32_t k1Block = static_cast<uint32_t>(CeilDiv(curK, GK0));
        uint32_t k1Start = kOff / GK0;
        uint32_t perK1 = s.n1PerCore * GN0 * GK0;
        uint32_t elemCount = k1Block * perK1;
        uint32_t l1ByteOff = s.l1.bl1OffBytes + k1Start * perK1 * sizeof(WeightT);
        LocalTensor<WeightT> bl1(TPosition::B1, l1ByteOff, elemCount);
        if (tiling.nDim == 1) {
            uint32_t gmOff = k1Start * s.n1Total * GN0 * GK0;
            DataCopy(bl1, s.filterGm[gmOff], elemCount);
        } else {
            uint32_t n1Start = bc.nIdx * tiling.singleCoreCo / GN0;
            uint32_t tileBytes = GN0 * GK0 * sizeof(WeightT);
            uint32_t srcGmOff = k1Start * s.n1Total * GN0 * GK0 + n1Start * GN0 * GK0;
            uint16_t blkLen = static_cast<uint16_t>((s.n1PerCore * tileBytes) / 32);
            uint16_t srcGap = static_cast<uint16_t>(((s.n1Total - s.n1PerCore) * tileBytes) / 32);
            DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
            DataCopy(bl1, s.filterGm[srcGmOff], cp);
        }
    }

    __aicore__ inline Load3DCtx SetupLoad3DForChunk(const BlockCtx& bc, const TilingData& tiling, uint32_t curHi,
                                                    uint32_t mOff, uint32_t curM, uint32_t padTop, int32_t padLeft,
                                                    int32_t padRight, uint32_t curWi, uint32_t curCin) const
    {
        uint8_t padList[PAD_LIST_NUM] = {
            static_cast<uint8_t>(BlockCtx::isHw ? padLeft : static_cast<int32_t>(tiling.padLeft)),
            static_cast<uint8_t>(BlockCtx::isHw ? padRight : static_cast<int32_t>(tiling.padRight)),
            static_cast<uint8_t>(padTop), static_cast<uint8_t>(PAD_BOTTOM_VALUE)};
        Load3DSetFMatrixCal(curHi, curWi, padList);
        Load3DSetPaddingCal(tiling.offsetx);

        Load3DCtx c;
        uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
        uint32_t firstOutCol = BlockCtx::isHw ? 0 : ((bc.mIdxStart + mOff) % tiling.wout);
        c.xmTmp = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                  ((static_cast<uint64_t>(firstOutCol) & MASK_16) << POSM_OFFSET);
        c.xtBase = ((static_cast<uint64_t>(tiling.strideW) & MASK_6) << 0) |
                   ((static_cast<uint64_t>(tiling.kw) & MASK_8) << KERNELW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & MASK_8) << KERNELH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.strideH) & MASK_6) << STRIDEH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                   ((static_cast<uint64_t>(curCin) & MASK_16) << CIN_OFFSET);
        SetLoadDataRepeatWithStride(LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));
        return c;
    }

    __aicore__ inline void RunKL0Loop(const BlockCtx& bc, const TilingData& tiling, State& s, LocalTensor<FmapT>& al1,
                                      LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0, MmadParams& mp, uint32_t kOff,
                                      uint32_t curKL1Fmap, uint32_t kl1, uint32_t kL0, uint32_t kL0Iters,
                                      const Load3DCtx& ctx, event_t relEv, uint32_t nOff, uint32_t curN,
                                      bool& needLoadBias) const
    {
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        uint32_t kl0Start = kOff / kL0;
        uint32_t kl0End = static_cast<uint32_t>(CeilDiv(kOff + curKL1Fmap, kL0));
        if (kl0End > kL0Iters)
            kl0End = kL0Iters;
        for (uint32_t kl0 = kl0Start; kl0 < kl0End; kl0++) {
            uint32_t kOffInner = kl0 * kL0;
            uint32_t curKInner = kL0;
            uint32_t curKInnerKAL0 = kL0;
            if (kOffInner + curKInner > kOff + curKL1Fmap)
                curKInner = kOff + curKL1Fmap - kOffInner;
            if (kl0 == kL0Iters - 1) {
                curKInnerKAL0 = bc.kTotalFmap % kL0;
                curKInnerKAL0 = (curKInnerKAL0 == 0) ? kL0 : curKInnerKAL0;
                curKInner = static_cast<uint32_t>(AlignB(curKInnerKAL0, GK0));
            }
            uint32_t lbuf = s.l0pp & 1;
            event_t lev = static_cast<event_t>(lbuf);
            LocalTensor<FmapT> al0(TPosition::A2, lbuf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, lbuf * BL0_BUF_BYTES, BlockCtx::BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(lev);
            loadAl0_(al1, al0, kOffInner - kOff, curKInnerKAL0, ctx);
            loadBl0_(bc, bl0, bl1, kOffInner, curKInner, nOff, curN);
            if (tiling.hasBias) {
                if (needLoadBias) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                }
                if (kl1 == 0 && kl0 == kl0Start && (needLoadBias || isNSplit)) {
                    loadBiasToBt_(tiling, s.l1, nOff, curN);
                    if (needLoadBias && !isNSplit) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::MTE1_M>(lev);
            WaitFlag<HardEvent::MTE1_M>(lev);
            if (kl0 == kl0End - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(relEv);
            }

            bool isLast = (kl1 == s.cinL1Blocks - 1) && (kl0 == kl0End - 1);
            mp.unitFlag = isLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            mp.k = curKInnerKAL0;
            Mmad(cl0, al0, bl0, mp);
            mp.cmatrixInitVal = false;
            mp.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(lev);
            s.l0pp++;
        }
    }

    // One A1 chunk prefetch (next cin block or boundary block 0): waits for the
    // target buffer, streams the fmap chunk (optionally the matching weight L1
    // block), and notifies MTE1.
    __aicore__ inline void PrefetchAl1Chunk(const BlockCtx& bc, const TilingData& tiling, State& s, uint32_t bufIdx,
                                            uint32_t cinOff, uint32_t curCinOri, uint32_t hi, uint32_t hiLoadOff,
                                            uint32_t wi, uint32_t wiLoadOff, bool withWeight, uint32_t kernelHxW) const
    {
        event_t ev = (bufIdx == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        LoadFmapL1Chunk(tiling, s, bufIdx, hi, hiLoadOff, wi, wiLoadOff, cinOff, curCinOri);
        if (withWeight) {
            LoadWeightL1Block(bc, tiling, s, cinOff * kernelHxW,
                              static_cast<uint32_t>(AlignB(curCinOri, GK0Fmap)) * kernelHxW);
        }
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    // Runs the cin-block ping-pong for one output chunk / one N tile.
    __aicore__ inline void RunChunkCinBlocks(const BlockCtx& bc, const TilingData& tiling, State& s,
                                             LocalTensor<L0cT>& cl0, uint32_t curHi, uint32_t padTop,
                                             uint32_t hiLoadOff, uint32_t curWi, uint32_t padLeft, uint32_t padRight,
                                             uint32_t wiLoadOff, uint32_t mOff, uint32_t curM, uint32_t kL0,
                                             uint32_t kL0Iters, bool loadWeight, bool firstCinPrefetched,
                                             const NextUnitInfo& nu, GM_ADDR x, uint32_t curGroupChanOff, uint32_t nOff,
                                             uint32_t curN, bool& needLoadBias) const
    {
        uint32_t kernelHxW = tiling.kh * tiling.kw;
        uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
        MmadParams mp;
        initMmadParams_(tiling, mp, curMAlign, static_cast<uint32_t>(AlignB(curN, GN0)));
        LocalTensor<WeightT> bl1Full(TPosition::B1, s.l1.bl1OffBytes, s.l1.bl1ElemCount);

        if (!firstCinPrefetched) {
            uint32_t b0 = s.al1Db ? (s.l1Pingpong & 1) : 0;
            uint32_t cin0 = (s.cinL1 > tiling.singleCoreCi) ? tiling.singleCoreCi : s.cinL1;
            PrefetchAl1Chunk(bc, tiling, s, b0, 0, cin0, curHi, hiLoadOff, curWi, wiLoadOff, loadWeight, kernelHxW);
        }

        for (uint32_t kl1 = 0; kl1 < s.cinL1Blocks; kl1++) {
            uint32_t cinOff = kl1 * s.cinL1;
            uint32_t curCinOri = s.cinL1;
            if (cinOff + curCinOri > tiling.singleCoreCi)
                curCinOri = tiling.singleCoreCi - cinOff;
            uint32_t curCin = static_cast<uint32_t>(AlignB(curCinOri, GK0Fmap));
            uint32_t curBuf = s.al1Db ? (s.l1Pingpong & 1) : 0;
            event_t curEv = (curBuf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;

            // Prefetch target for this iteration: the next cin block of the chunk,
            // else (last block) the next N tile's block 0 or the next unit's block 0.
            bool pfNextBlock = (kl1 + 1 < s.cinL1Blocks);
            bool pfBoundaryN = !pfNextBlock && nu.hasNextN;
            bool pfBoundaryUnit = !pfNextBlock && !nu.hasNextN && nu.hasNextUnit;
            uint32_t pfCinOff = pfNextBlock ? (kl1 + 1) * s.cinL1 : 0;
            uint32_t pfCurCinOri = (s.cinL1 > tiling.singleCoreCi) ? tiling.singleCoreCi : s.cinL1;
            if (pfNextBlock) {
                pfCurCinOri = s.cinL1;
                if (pfCinOff + pfCurCinOri > tiling.singleCoreCi)
                    pfCurCinOri = tiling.singleCoreCi - pfCinOff;
            }
            uint32_t pfHi = curHi;
            uint32_t pfHiLoadOff = hiLoadOff;
            uint32_t pfWi = curWi;
            uint32_t pfWiLoadOff = wiLoadOff;
            if (pfBoundaryUnit) {
                pfHi = nu.nextHi;
                pfHiLoadOff = nu.nextHiLoadOff;
                pfWi = nu.nextWi;
                pfWiLoadOff = nu.nextWiLoadOff;
            }
            bool pfValid = pfNextBlock || pfBoundaryN || pfBoundaryUnit;
            bool pfBatchGm = pfBoundaryUnit && nu.nextIsBatch;

            if (s.al1Db && pfValid) {
                // Double buffer: the next chunk streams into the alternate buffer
                // while MTE1/MMAD consume the current one (overlapped).
                uint32_t nBuf = (s.l1Pingpong + 1) & 1;
                if (pfBatchGm) {
                    setupFmapGmBatch(tiling, x, nu.nextBatchIdx, curGroupChanOff, s.fmapGm);
                }
                PrefetchAl1Chunk(bc, tiling, s, nBuf, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi, pfWiLoadOff,
                                 pfNextBlock && loadWeight, kernelHxW);
                if (pfBatchGm) {
                    setupFmapGmBatch(tiling, x, bc.curBatchIdx, curGroupChanOff, s.fmapGm);
                }
            }

            WaitFlag<HardEvent::MTE2_MTE1>(curEv);
            Load3DCtx ctx = SetupLoad3DForChunk(bc, tiling, curHi, mOff, curM, padTop, static_cast<int32_t>(padLeft),
                                                static_cast<int32_t>(padRight), curWi, curCin);
            uint32_t al1ElemCount = curHi * curWi * curCin;
            LocalTensor<FmapT> al1(TPosition::A1, curBuf * s.al1BufBytes, al1ElemCount);
            RunKL0Loop(bc, tiling, s, al1, bl1Full, cl0, mp, cinOff * kernelHxW, curCin * kernelHxW, kl1, kL0, kL0Iters,
                       ctx, curEv, nOff, curN, needLoadBias);
            if (!s.al1Db && pfValid) {
                // Single A1 buffer (tiling pBufferFlag bit3 off): the preload must
                // wait until this L0 loop releases the buffer, so it is issued
                // after RunKL0Loop, serialized into buffer 0.
                if (pfBatchGm) {
                    setupFmapGmBatch(tiling, x, nu.nextBatchIdx, curGroupChanOff, s.fmapGm);
                }
                PrefetchAl1Chunk(bc, tiling, s, 0, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi, pfWiLoadOff,
                                 pfNextBlock && loadWeight, kernelHxW);
                if (pfBatchGm) {
                    setupFmapGmBatch(tiling, x, bc.curBatchIdx, curGroupChanOff, s.fmapGm);
                }
            }
            s.l1Pingpong++;
        }
    }

    // ---------------------------------------------------------------- entry
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!bc.active || bc.actualCo == 0 || bc.singleCoreBatch == 0)
            return;
        State s;
        InitState(bc, tiling, s);
        uint32_t kL0 = CalcKL0(tiling, s);
        uint32_t kL0Iters = static_cast<uint32_t>(CeilDiv(bc.kTotalFmap, kL0));

        GlobalTensor<BiasT> biasGm;
        GlobalTensor<OutputT> outputGm;
        GlobalTensor<Output1T> output1Gm;
        GlobalTensor<uint64_t> scale0Gm, scale1Gm;
        GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
        setupGm_(bc, tiling, x, filter, bias, y, ep, 0, 0, 0, s.fmapGm, s.filterGm, biasGm, outputGm, output1Gm,
                 scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;

        if constexpr (BlockCtx::isHw) {
            ProcessHw(bc, tiling, s, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0, kL0Iters, y, y1, x);
        } else {
            ProcessM(bc, tiling, s, biasGm, outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0,
                     kL0Iters, y, y1, x, filter, bias, ep);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        if constexpr (BlockCtx::isHw) {
            if (tiling.hasBias && tiling.nL0 == tiling.nBL1) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
        }
    }

private:
    __aicore__ inline void ProcessM(const BlockCtx& bc, const TilingData& tiling, State& s, GlobalTensor<BiasT>& biasGm,
                                    GlobalTensor<OutputT>& outputGm, GlobalTensor<Output1T>& output1Gm,
                                    GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                    GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                    uint32_t kL0, uint32_t kL0Iters, GM_ADDR y, GM_ADDR y1, GM_ADDR x, GM_ADDR filter,
                                    GM_ADDR bias, const ExtendParams* ep) const
    {
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        CalcActualCoForGroupIterTool<BlockCtx, TilingData> actualCoTool;
        for (uint32_t groupIter = 0; groupIter < bc.singleGroupIter; groupIter++) {
            uint32_t curActualCo = actualCoTool(bc, tiling, groupIter);
            if (curActualCo == INVALID_GROUP_ITER)
                continue;
            // Per-iteration actual co (legacy CalcActualCoForGroupIter side
            // effect): downstream N loop bounds / bias loads / fixpipe nSize.
            bc.actualCo = curActualCo;
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            uint32_t groupChanOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCinStep;

            setupGm_(bc, tiling, x, filter, bias, y, ep, groupIter, groupCoutOff, groupChanOff, s.fmapGm, s.filterGm,
                     biasGm, outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            // Per-group N stride for LoadWeightL1Block: each fweight only packs
            // groupCoutStep channels, not the whole cout (legacy n1Total_ update).
            s.n1Total = static_cast<uint32_t>(AlignB(bc.groupCoutStep, GN0)) / GN0;

            // Bias-L1 handoff wait: only when a bias reload actually happens,
            // otherwise the event would unbalance and deadlock for !hasBias.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            loadBiasScale_(bc, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, s.l1);
            // The Fixpipe reads vector scale/relu from L1 and does not sync on
            // MTE2 by itself: gate every later Fixpipe on the bias/scale copy.
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

            if (bc.singleCoreBatch <= 1) {
                ProcessMOneBatch(bc, tiling, s, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0, kL0Iters, hwOut,
                                 y, y1, x, bc.batchStart, groupCoutOff, groupChanOff, false, 0, needLoadBias);
            } else {
                for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
                    bc.curBatchIdx = bc.batchStart + b;
                    setupFmapGmBatch(tiling, x, bc.batchStart + b, groupChanOff, s.fmapGm);
                    ProcessMOneBatch(bc, tiling, s, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0, kL0Iters,
                                     hwOut, y, y1, x, bc.batchStart + b, groupCoutOff, groupChanOff,
                                     (b + 1 < bc.singleCoreBatch), bc.batchStart + b + 1, needLoadBias);
                }
            }
            if (tiling.hasBias && tiling.nL0 < tiling.nBL1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
    }

    __aicore__ inline void setupFmapGmBatch(const TilingData& tiling, GM_ADDR x, uint32_t curBatch,
                                            uint32_t groupChanOff, GlobalTensor<FmapT>& fmapGm) const
    {
        uint64_t groupFmapOff;
        if constexpr (BlockCtx::isNHWCin) {
            groupFmapOff = groupChanOff;
        } else {
            groupFmapOff = static_cast<uint64_t>(groupChanOff) * tiling.hin * tiling.win;
        }
        uint64_t batchFmapOff = static_cast<uint64_t>(curBatch) * tiling.cin * tiling.hin * tiling.win;
        fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupFmapOff,
                               tiling.cin * tiling.hin * tiling.win);
    }

    __aicore__ inline void ProcessMOneBatch(const BlockCtx& bc, const TilingData& tiling, State& s,
                                            GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                            GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                            uint32_t kL0, uint32_t kL0Iters, uint64_t hwOut, GM_ADDR y, GM_ADDR y1,
                                            GM_ADDR x, uint32_t curBatch, uint32_t groupCoutOff, uint32_t groupChanOff,
                                            bool hasNextBatch, uint32_t nextBatchIdx, bool& needLoadBias) const
    {
        bool firstCinPrefetched = false;
        for (uint32_t mOff = 0; mOff < bc.actualM; mOff += bc.hoL0) {
            uint32_t curM = bc.hoL0;
            if (mOff + curM > bc.actualM)
                curM = bc.actualM - mOff;
            uint32_t curHi, padTop, hiLoadOff;
            CalcChunkFmap(bc, tiling, mOff, curM, curHi, padTop, hiLoadOff);

            uint32_t nextHi = 0, nextHiLoadOff = 0, dumpTop;
            bool hasNext = (mOff + curM) < bc.actualM;
            if (hasNext) {
                uint32_t nCurM = bc.hoL0;
                if (mOff + curM + nCurM > bc.actualM)
                    nCurM = bc.actualM - (mOff + curM);
                CalcChunkFmap(bc, tiling, mOff + curM, nCurM, nextHi, dumpTop, nextHiLoadOff);
            }

            uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
            for (uint32_t nOff = 0; nOff < bc.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > bc.actualCo)
                    curN = bc.actualCo - nOff;
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                bool loadWeight = (curBatch == bc.batchStart) && (mOff == 0) && (nOff == 0);
                bool chunkPrefetched = (curBatch != bc.batchStart) || (mOff > 0) || (nOff > 0);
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
                    CalcChunkFmap(bc, tiling, 0, nCurM, nu.nextHi, dT, nu.nextHiLoadOff);
                    nu.nextWi = s.orgWin;
                    nu.nextWiLoadOff = 0;
                }
                RunChunkCinBlocks(bc, tiling, s, cl0, curHi, padTop, hiLoadOff, s.orgWin, 0, 0, 0, mOff, curM, kL0,
                                  kL0Iters, loadWeight, firstCinPrefetched || chunkPrefetched, nu, x, groupChanOff,
                                  nOff, curN, needLoadBias);
                firstCinPrefetched = hasNext;

                copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, s.l1, bc.mIdxStart + mOff, curM, curMAlign,
                                                        curN, 1, static_cast<uint32_t>(hwOut), nOff, groupCoutOff,
                                                        scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, s.l1, bc.mIdxStart + mOff, curM,
                                                             curMAlign, curN, 1, static_cast<uint32_t>(hwOut), nOff,
                                                             groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm,
                                                             reluWeight1Gm);
                }
            }
        }
    }

    __aicore__ inline void ProcessHw(const BlockCtx& bc, const TilingData& tiling, State& s,
                                     GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                     GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                     GlobalTensor<float>& reluWeight1Gm, uint32_t kL0, uint32_t kL0Iters, GM_ADDR y,
                                     GM_ADDR y1, GM_ADDR x) const
    {
        uint32_t wout = static_cast<uint32_t>(tiling.wout);
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * wout;
        bool needRowSplit = (bc.actualWo < wout);
        bool needLoadBias = true;
        loadBiasScale_(bc, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, s.l1);
        // Gate every later Fixpipe on the bias/scale L1 copy (legacy
        // ProcessCinBlocks armed MTE2_FIX right after the bias load).
        SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

        for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
            bc.curBatchIdx = bc.batchStart + b;
            if (b > 0) {
                setupFmapGmBatch(tiling, x, bc.curBatchIdx, 0, s.fmapGm);
            }
            bool loadWeightFirstChunk = (b == 0);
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
                    CalcChunkFmap(bc, tiling, hoOff, curHo, curHi, padTop, hiLoadOff);
                    uint32_t curWi;
                    int32_t padLeft, padRight;
                    uint32_t wiLoadOff;
                    CalcChunkFmapW(bc, tiling, woOff, curWo, curWi, padLeft, padRight, wiLoadOff);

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
                        CalcChunkFmap(bc, tiling, nHoOff, nCurHo, nextHi, dT, nextHiLoadOff);
                        CalcChunkFmapW(bc, tiling, nWoOff, nCurWo, nextWi, dL, dR, nextWiLoadOff);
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
                            CalcChunkFmap(bc, tiling, 0, nCurHo, nu.nextHi, dT, nu.nextHiLoadOff);
                            CalcChunkFmapW(bc, tiling, 0, nCurWo, nu.nextWi, dL, dR, nu.nextWiLoadOff);
                        }
                        RunChunkCinBlocks(bc, tiling, s, cl0, curHi, padTop, hiLoadOff, curWi,
                                          static_cast<uint32_t>(padLeft), static_cast<uint32_t>(padRight), wiLoadOff,
                                          hoOff, curM, kL0, kL0Iters, firstChunk && loadWeightFirstChunk,
                                          firstCinPrefetched || !firstChunk || nOff > 0 || (b > 0), nu, x, 0, nOff,
                                          curN, needLoadBias);
                        firstChunk = false;
                        firstCinPrefetched = hasNext;

                        copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, s.l1, outOff, fpMSize, curMAlign,
                                                                curN, fpDnNum, fpDstDnStride, nOff, 0, scale0Gm,
                                                                scale1Gm, reluWeight0Gm, reluWeight1Gm);
                        if (tiling.dualOutput) {
                            copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, s.l1, outOff, fpMSize,
                                                                     curMAlign, curN, fpDnNum, fpDstDnStride, nOff, 0,
                                                                     scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                        }
                    }
                }
            }
        }
    }
};

} // namespace small_conv

#endif // CIN_SPLIT_PROCESSOR_H
