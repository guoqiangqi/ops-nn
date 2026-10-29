/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_H
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_H

#include "conv2d_small_kernel_parallelism.h"

using namespace AscendC;

// Entry constraints for this template (kept in sync with Conv2dBaseTiling::GetSmallKernelVal):
//   1. Weight does not fully fit in L1: kBL1 < full K and/or nBL1 < singleCoreCo.
//   2. NORMAL_CONV only; fmap and weight have the same element size (k0 alignment must match).
//   3. kL0 divides both kAL1 and kBL1, so an L0 tile never straddles a block boundary.
//   4. bias / vector fixp params stay fully loaded in L1.
//   5. pad <= kernel, no weight-UB-trans, no C04, innerBatch == 1 (enforced by IsSmallKernelBlocked).
//
// Structure: the weight is loaded per (N tile, K block) block, the FM space is either fully
// resident (kAL1 == full K, loaded once per spatial chunk) or chunked (kStep = min(kAL1, kBL1)).
// The K loop advances in "K runs" = intersection of the weight K block and the FM L1 chunk, so
// kAL1/kBL1 do not need to divide each other. Weight/FM loads are synchronous in this first
// version (no ping-pong), which keeps the event bookkeeping trivial; pipelining the weight block
// is a later optimization.
//
// L1 layout: [FM chunk (1 buf)][weight block (1 buf)][bias][scale0][reluW0][scale1][reluW1]
constexpr event_t WP_EVT_FMAP_DONE = static_cast<event_t>(2);   // MTE2 -> MTE1: FM chunk loaded
constexpr event_t WP_EVT_WEIGHT_DONE = static_cast<event_t>(3); // MTE2 -> MTE1: weight block loaded
constexpr event_t WP_EVT_BT_SYNC = static_cast<event_t>(4);     // M -> MTE1: previous MMAD consumed BT
constexpr uint32_t WP_INVALID_CHUNK = ~0u;

struct WpChunkInfo {
    uint32_t curHi = 0;
    uint32_t hiLoadOff = 0;
    uint32_t padTop = 0;
    uint32_t padBottom = 0;
    uint32_t curWi = 0;
    uint32_t wiLoadOff = 0;
    int32_t padLeft = 0;
    int32_t padRight = 0;
    uint32_t curM = 0;
    uint32_t curMAlign = 0;
    uint32_t mOff = 0;
    uint32_t woOff = 0;
    uint32_t outOff = 0;
    uint32_t fpMSize = 0;
    uint32_t fpDnNum = 1;
    uint32_t fpDstDnStride = 0;
};

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type = half,
          bool isNHWCin = false, bool isNHWCout = false, ConvFormat WeightFmt = ConvFormat::FRACTAL_Z,
          bool IsHwMode = false>
class Conv2dSmallKernelWeightPartload
    : public Conv2dSmallKernelParallelism<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout,
                                          WeightFmt, IsHwMode> {
public:
    using BaseT = Conv2dSmallKernelParallelism<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout,
                                               WeightFmt, IsHwMode>;
    using L0cT = typename BaseT::L0cT;

    __aicore__ inline void Init(const Conv2DTilingData& tiling);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* extendParams);

private:
    __aicore__ inline uint32_t SetupLayout();
    __aicore__ inline void CalcFmChunk(uint32_t fmChunk, uint32_t& cinOff, uint32_t& curCinOri) const;
    __aicore__ inline void LoadFmChunk(uint32_t fmChunk, const WpChunkInfo& c);
    __aicore__ inline void LoadWeightBlock(GM_ADDR filter, uint32_t kOff, uint32_t curK, uint32_t nOff, uint32_t curN,
                                           uint32_t n1Tile);
    __aicore__ inline void DoLoadBL0Block(LocalTensor<weightType>& bl0, LocalTensor<weightType>& bl1, uint32_t kOff,
                                          uint32_t curK, uint32_t n1Tile);
    __aicore__ inline void RunKRange(LocalTensor<FmapType>& al1, LocalTensor<weightType>& bl1,
                                     LocalTensor<L0cT>& cl0, MmadParams& mp, uint32_t relKOff, uint32_t kLen,
                                     uint32_t nOff, uint32_t curN, uint32_t n1Tile, bool isFirstRun, bool isLastRun,
                                     bool& needLoadBias);
    __aicore__ inline void ProcessTiles(WpChunkInfo& c, LocalTensor<FmapType>& al1, LocalTensor<weightType>& bl1,
                                        GM_ADDR filter, GM_ADDR y, GM_ADDR bias, const ExtendParams* extendParams,
                                        uint32_t& loadedFmChunk, bool& needLoadBias);
    __aicore__ inline void ProcessChunk(WpChunkInfo& c, LocalTensor<FmapType>& al1, LocalTensor<weightType>& bl1,
                                        GM_ADDR filter, GM_ADDR y, GM_ADDR bias, const ExtendParams* extendParams,
                                        bool& needLoadBias);

    uint32_t kBlkCnt_ = 0;   // number of weight K blocks
    uint32_t nBlk_ = 0;      // weight N block size in elements
    uint32_t k1Blk_ = 0;     // weight K block size in k0 units
    uint32_t kStep_ = 0;     // K elements covered by one FM L1 chunk
    uint32_t nBlkCnt_ = 0;   // number of weight N blocks
    uint32_t n1Tile_ = 0;    // max N per L0 tile in n0 units
    uint32_t nTileStep_ = 0; // max N per L0 tile in elements
    bool fmFull_ = false;    // FM (whole core window) fully resident in L1
    bool btUsed_ = false;    // bias table already written at least once
};

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt, IsHwMode>::Init(const Conv2DTilingData&
                                                                                                 tiling)
{
    this->InitCommon(tiling);
    if (!this->coreActive_) {
        return;
    }

    // HW-mode: fmap W range from this core's Wo range (base InitCommon sets orgWin_ = win).
    if constexpr (IsHwMode) {
        uint32_t woStart = this->woIdxStart_;
        uint32_t woEnd = this->woIdxStart_ + this->actualWo_ - 1;
        uint32_t wiStart = woStart * this->tiling_->strideW;
        uint32_t wiEnd = woEnd * this->tiling_->strideW + this->tiling_->dilationW * (this->tiling_->kw - 1);
        uint32_t wiTotal = wiEnd - wiStart + 1;

        this->padLeftL1_ = 0;
        this->padRightL1_ = 0;
        this->curWiLoadL1_ = wiTotal;
        this->wiLoadStart_ = wiStart;
        if (wiStart < this->tiling_->padLeft) {
            this->padLeftL1_ = this->tiling_->padLeft - wiStart;
            this->curWiLoadL1_ -= this->padLeftL1_;
            this->wiLoadStart_ = 0;
        } else {
            this->wiLoadStart_ = wiStart - this->tiling_->padLeft;
        }
        if (wiEnd >= static_cast<uint32_t>(this->tiling_->win) + this->tiling_->padLeft) {
            this->padRightL1_ = wiEnd - (static_cast<uint32_t>(this->tiling_->win) + this->tiling_->padLeft) + 1;
            this->curWiLoadL1_ -= this->padRightL1_;
        }
        this->orgWin_ = this->curWiLoadL1_;
    }

    uint32_t kernelHxW = static_cast<uint32_t>(tiling.kernelHxkernelW) == 0 ?
                             static_cast<uint32_t>(tiling.kh * tiling.kw) :
                             static_cast<uint32_t>(tiling.kernelHxkernelW);
    uint32_t fullK = this->kTotalFmap_;
    // Guard the block-size divisions below; the tiling gate guarantees all of them are non-zero.
    if (fullK == 0 || kernelHxW == 0 || tiling.kBL1 == 0 || tiling.nBL1 == 0 || tiling.nL0 == 0 ||
        tiling.kL0 == 0) {
        this->coreActive_ = false;
        return;
    }

    fmFull_ = (tiling.kAL1 >= fullK) && (tiling.kAL1 != 0);
    if (fmFull_) {
        kStep_ = fullK;
        this->cinL1_ = AlignB(static_cast<uint32_t>(tiling.singleCoreCi), this->GK0Fmap);
    } else {
        uint32_t kStepRaw = tiling.kAL1 < tiling.kBL1 ? static_cast<uint32_t>(tiling.kAL1) :
                                                        static_cast<uint32_t>(tiling.kBL1);
        if (kStepRaw == 0 || kernelHxW == 0) {
            this->coreActive_ = false;
            return;
        }
        this->cinL1_ = AlignB(kStepRaw / kernelHxW, this->GK0Fmap);
        if (this->cinL1_ == 0) {
            this->coreActive_ = false;
            return;
        }
        kStep_ = static_cast<uint32_t>(this->cinL1_) * kernelHxW;
    }
    this->cinL1Blocks_ = CeilDiv(AlignB(static_cast<uint32_t>(tiling.singleCoreCi), this->GK0Fmap), this->cinL1_);

    k1Blk_ = static_cast<uint32_t>(tiling.kBL1) / this->GK0;
    kBlkCnt_ = CeilDiv(fullK, static_cast<uint32_t>(tiling.kBL1));

    this->nBlk_ = static_cast<uint32_t>(tiling.nBL1);
    this->nBlkCnt_ = CeilDiv(this->actualCo_, this->nBlk_);
    nTileStep_ = this->tiling_->nL0 < this->nBlk_ ? static_cast<uint32_t>(this->tiling_->nL0) : this->nBlk_;
    n1Tile_ = AlignB(nTileStep_, GN0) / GN0;
    if (k1Blk_ == 0 || kBlkCnt_ == 0 || nTileStep_ == 0) {
        this->coreActive_ = false;
        return;
    }

    // FM buffer size: whole core window when fully loaded, otherwise the max chunk window.
    WpChunkInfo c;
    if (fmFull_) {
        if constexpr (IsHwMode) {
            this->CalcChunkFmap(0, this->actualHo_, c.curHi, c.padTop, c.padBottom, c.hiLoadOff);
            this->CalcChunkFmapW(0, this->actualWo_, c.curWi, c.padLeft, c.padRight, c.wiLoadOff);
            this->al1ElemPerBuf_ = c.curHi * c.curWi * this->cinL1_;
        } else {
            this->CalcChunkFmap(0, this->actualM_, c.curHi, c.padTop, c.padBottom, c.hiLoadOff);
            this->al1ElemPerBuf_ = c.curHi * this->orgWin_ * this->cinL1_;
        }
    } else {
        uint32_t maxHoRelEnd;
        if constexpr (IsHwMode) {
            maxHoRelEnd = this->hoL0_ - 1;
        } else {
            maxHoRelEnd = (this->hoL0_ + this->tiling_->wout - 2) / this->tiling_->wout;
        }
        uint32_t maxHiL1 = maxHoRelEnd * this->tiling_->strideH +
                           this->tiling_->dilationH * (this->tiling_->kh - 1) + this->tiling_->padTop + 1;
        uint32_t hinFull =
            static_cast<uint32_t>(this->tiling_->hin) + this->tiling_->padTop + this->tiling_->padBottom;
        if (maxHiL1 > hinFull) {
            maxHiL1 = hinFull;
        }
        this->al1ElemPerBuf_ = maxHiL1 * this->orgWin_ * this->cinL1_;
    }
    this->al1BufBytes_ = this->al1ElemPerBuf_ * sizeof(FmapType);
    this->al1ElemCount_ = this->al1ElemPerBuf_;
    this->bl1ElemCount_ = k1Blk_ * n1Tile_ * GN0 * this->GK0;

    SetupLayout();
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline uint32_t
Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout, WeightFmt,
                                IsHwMode>::SetupLayout()
{
    // Single FM buffer, single weight block buffer.
    this->bl1OffBytes_ = this->al1BufBytes_;
    uint32_t afterBl1 = this->bl1OffBytes_ + this->bl1ElemCount_ * sizeof(weightType);
    this->biasL1OffBytes_ = AlignB(afterBl1, ADDR_ALIGN_SIZE);
    uint32_t afterBias = this->tiling_->hasBias ?
                             this->biasL1OffBytes_ + this->tiling_->singleCoreCo * sizeof(int32_t) :
                             afterBl1;
    this->scale0L1OffBytes_ = AlignB(afterBias, ADDR_ALIGN_SIZE);
    uint32_t afterScale0 = this->tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ?
                               this->scale0L1OffBytes_ + this->tiling_->singleCoreCo * sizeof(uint64_t) :
                               afterBias;
    this->reluWeight0L1OffBytes_ = AlignB(afterScale0, ADDR_ALIGN_SIZE);
    uint32_t afterReluWeight0 = this->tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ?
                                    this->reluWeight0L1OffBytes_ + this->tiling_->singleCoreCo * sizeof(float) :
                                    afterScale0;
    this->scale1L1OffBytes_ = AlignB(afterReluWeight0, ADDR_ALIGN_SIZE);
    uint32_t afterScale1 = this->tiling_->quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ?
                               this->scale1L1OffBytes_ + this->tiling_->singleCoreCo * sizeof(uint64_t) :
                               afterReluWeight0;
    this->reluWeight1L1OffBytes_ = AlignB(afterScale1, ADDR_ALIGN_SIZE);
    return this->tiling_->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ?
               this->reluWeight1L1OffBytes_ + this->tiling_->singleCoreCo * sizeof(float) :
               afterScale1;
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt, IsHwMode>::CalcFmChunk(uint32_t fmChunk,
                                                                                                   uint32_t& cinOff,
                                                                                                   uint32_t& curCinOri) const
{
    cinOff = fmChunk * this->cinL1_;
    curCinOri = this->cinL1_;
    if (cinOff + curCinOri > static_cast<uint32_t>(this->tiling_->singleCoreCi)) {
        curCinOri = static_cast<uint32_t>(this->tiling_->singleCoreCi) - cinOff;
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt, IsHwMode>::LoadFmChunk(uint32_t fmChunk,
                                                                                                   const WpChunkInfo& c)
{
    uint32_t cinOff;
    uint32_t curCinOri;
    CalcFmChunk(fmChunk, cinOff, curCinOri);
    this->LoadFmapL1Chunk(0, c.curHi, c.hiLoadOff, c.padTop, c.padBottom, c.curWi, c.wiLoadOff, cinOff, curCinOri);
    SetFlag<HardEvent::MTE2_MTE1>(WP_EVT_FMAP_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(WP_EVT_FMAP_DONE);
    this->SetupLoad3DForChunk(c.curHi, c.mOff, c.curM, c.padTop, c.padBottom, c.woOff, c.padLeft, c.padRight, c.curWi,
                              AlignB(curCinOri, this->GK0Fmap));
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt,
                                                       IsHwMode>::LoadWeightBlock(GM_ADDR filter, uint32_t kOff,
                                                                                  uint32_t curK, uint32_t nOff,
                                                                                  uint32_t curN, uint32_t n1Tile)
{
    LocalTensor<weightType> bl1(TPosition::B1, this->bl1OffBytes_, this->bl1ElemCount_);
    uint32_t k1Block = CeilDiv(curK, this->GK0);

    if constexpr (WeightFmt == ConvFormat::NCHW) {
        uint32_t khkw = static_cast<uint32_t>(this->tiling_->kh * this->tiling_->kw);
        uint32_t cinStart = kOff / khkw;
        uint32_t curCin = curK / khkw;
        uint64_t nStart = static_cast<uint64_t>(this->nIdx_) * this->tiling_->singleCoreCo + nOff;
        uint64_t gmOff = nStart * this->tiling_->coutOffsetBlock + static_cast<uint64_t>(cinStart) * khkw;

        GlobalTensor<weightType> filterGm;
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ weightType*>(filter));
        if (khkw == 1) {
            Nd2NzParams p;
            p.ndNum = 1;
            p.nValue = curN;
            p.dValue = curCin;
            p.srcNdMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(this->tiling_->coutOffsetBlock);
            p.dstNzC0Stride = n1Tile * GN0;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 0;
            DataCopy(bl1, filterGm[gmOff], p);
        } else {
            Dn2NzParams p;
            p.dnNum = curN;
            p.nValue = khkw;
            p.dValue = curCin;
            p.srcDnMatrixStride = this->tiling_->coutOffsetBlock;
            p.srcDValue = khkw;
            p.dstNzC0Stride = khkw * n1Tile * GN0;
            p.dstNzNStride = n1Tile * GN0;
            p.dstNzMatrixStride = this->GK0;
            DataCopy(bl1, filterGm[gmOff], p);
        }
        return;
    }

    // FRACTAL_Z (and C04, blocked by tiling): [k1][n1Total][GN0][GK0]
    uint32_t groupCout = this->tiling_->cout / this->tiling_->groups;
    uint32_t groupsPerCore = this->tiling_->groups / this->tiling_->groupDim;
    uint32_t n1Total = AlignB(groupsPerCore * groupCout, GN0) / GN0;
    uint32_t k1Start = kOff / this->GK0;

    uint32_t n1Start = (this->nIdx_ * static_cast<uint32_t>(this->tiling_->singleCoreCo) + nOff) / GN0;
    GlobalTensor<weightType> filterGm;
    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ weightType*>(filter));
    uint64_t groupWtOff = static_cast<uint64_t>(this->groupIdx_) * this->k1Total_ * n1Total * GN0 * this->GK0;
    uint64_t srcGmOff = groupWtOff + (static_cast<uint64_t>(k1Start) * n1Total + n1Start) * GN0 * this->GK0;

    uint32_t tileBytes = GN0 * this->GK0 * sizeof(weightType);
    uint16_t blkLen = static_cast<uint16_t>((n1Tile * tileBytes) / 32);
    uint16_t srcGap = static_cast<uint16_t>(((n1Total - n1Tile) * tileBytes) / 32);
    DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
    DataCopy(bl1, filterGm[srcGmOff], cp);
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt, IsHwMode>::DoLoadBL0Block(
    LocalTensor<weightType>& bl0, LocalTensor<weightType>& bl1, uint32_t kOff, uint32_t curK, uint32_t n1Tile)
{
    uint32_t kStep = CeilDiv(curK, this->GK0);
    uint32_t mStep = n1Tile;
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / this->GK0);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(n1Tile));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, weightType>(bl0, bl1, param);
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt,
                                                       IsHwMode>::RunKRange(LocalTensor<FmapType>& al1,
                                                                            LocalTensor<weightType>& bl1,
                                                                            LocalTensor<L0cT>& cl0, MmadParams& mp,
                                                                            uint32_t relKOff, uint32_t kLen,
                                                                            uint32_t nOff, uint32_t curN,
                                                                            uint32_t n1Tile, bool isFirstRun,
                                                                            bool isLastRun, bool& needLoadBias)
{
    uint32_t kL0 = this->tiling_->kL0;
    uint32_t kl0Iters = CeilDiv(kLen, kL0);
    const bool isNSplit = this->tiling_->nL0 < this->tiling_->nBL1;

    for (uint32_t kl0Iter = 0; kl0Iter < kl0Iters; kl0Iter++) {
        uint32_t kOff = kl0Iter * kL0;
        uint32_t curKInner = (kOff + kL0 > kLen) ? (kLen - kOff) : kL0;
        uint32_t curKAL0 = curKInner;
        if (isLastRun && kl0Iter + 1 == kl0Iters) {
            curKAL0 = this->kTotalFmap_ % kL0;
            curKAL0 = curKAL0 == 0 ? kL0 : curKAL0;
            curKInner = AlignB(curKAL0, this->GK0);
        }

        uint32_t buf = this->l0Pingpong_ % 2;
        event_t ev = static_cast<event_t>(buf);
        LocalTensor<FmapType> al0(TPosition::A2, buf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
        LocalTensor<weightType> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

        WaitFlag<HardEvent::M_MTE1>(ev);
        this->DoLoadAL0(al1, al0, relKOff + kOff, curKAL0);
        DoLoadBL0Block(bl0, bl1, kOff, curKInner, n1Tile);
        if (this->tiling_->hasBias) {
            if (needLoadBias) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
            }
            if (isFirstRun && kl0Iter == 0) {
                if (btUsed_) {
                    SetFlag<HardEvent::M_MTE1>(WP_EVT_BT_SYNC);
                    WaitFlag<HardEvent::M_MTE1>(WP_EVT_BT_SYNC);
                }
                this->LoadBiasToBT(nOff, curN);
                btUsed_ = true;
                if (needLoadBias && !isNSplit) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
            }
        }
        needLoadBias = false;
        SetFlag<HardEvent::MTE1_M>(ev);
        WaitFlag<HardEvent::MTE1_M>(ev);

        mp.k = curKAL0;
        mp.unitFlag = (isLastRun && kl0Iter + 1 == kl0Iters) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
        Mmad(cl0, al0, bl0, mp);

        mp.cmatrixInitVal = false;
        mp.cmatrixSource = false;
        SetFlag<HardEvent::M_MTE1>(ev);
        this->l0Pingpong_++;
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt,
                                                       IsHwMode>::ProcessTiles(WpChunkInfo& c,
                                                                               LocalTensor<FmapType>& al1,
                                                                               LocalTensor<weightType>& bl1,
                                                                               GM_ADDR filter, GM_ADDR y, GM_ADDR bias,
                                                                               const ExtendParams* extendParams,
                                                                               uint32_t& loadedFmChunk,
                                                                               bool& needLoadBias)
{
    uint32_t fullK = this->kTotalFmap_;

    for (uint32_t nBlk = 0; nBlk < this->nBlkCnt_; nBlk++) {
        uint32_t nBlkStart = nBlk * this->nBlk_;
        uint32_t curNBlk = this->actualCo_ - nBlkStart;
        if (curNBlk > this->nBlk_) {
            curNBlk = this->nBlk_;
        }
        for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += nTileStep_) {
            uint32_t curN = curNBlk - nTileOff;
            if (curN > nTileStep_) {
                curN = nTileStep_;
            }
            uint32_t nOff = nBlkStart + nTileOff;
            uint32_t n1Tile = AlignB(curN, GN0) / GN0;

            LocalTensor<L0cT> cl0(TPosition::CO1, 0, this->L0C_ELEMS);
            MmadParams mp;
            this->InitMmadParams(mp, c.curMAlign, n1Tile * GN0);

            if (needLoadBias) {
                this->LoadBiasScaleL1(bias, extendParams);
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            }

            for (uint32_t kBlk = 0; kBlk < kBlkCnt_; kBlk++) {
                uint32_t kBlkOff = kBlk * static_cast<uint32_t>(this->tiling_->kBL1);
                uint32_t curKBlk = fullK - kBlkOff;
                if (curKBlk > static_cast<uint32_t>(this->tiling_->kBL1)) {
                    curKBlk = static_cast<uint32_t>(this->tiling_->kBL1);
                }
                LoadWeightBlock(filter, kBlkOff, curKBlk, nOff, curN, n1Tile);
                SetFlag<HardEvent::MTE2_MTE1>(WP_EVT_WEIGHT_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(WP_EVT_WEIGHT_DONE);

                uint32_t kCur = kBlkOff;
                uint32_t kEnd = kBlkOff + curKBlk;
                while (kCur < kEnd) {
                    uint32_t fmChunk = kCur / kStep_;
                    uint32_t runEnd = (fmChunk + 1) * kStep_;
                    if (runEnd > kEnd) {
                        runEnd = kEnd;
                    }
                    if (!fmFull_ && fmChunk != loadedFmChunk) {
                        LoadFmChunk(fmChunk, c);
                        loadedFmChunk = fmChunk;
                    }
                    bool isFirstRun = (kBlk == 0) && (kCur == kBlkOff);
                    RunKRange(al1, bl1, cl0, mp, kCur - fmChunk * kStep_, runEnd - kCur, nOff, curN, n1Tile,
                              isFirstRun, runEnd == fullK, needLoadBias);
                    kCur = runEnd;
                }
            }

            this->CopyOutResult(cl0, y, extendParams, c.outOff, c.fpMSize, c.curMAlign, c.fpDnNum, c.fpDstDnStride,
                                nOff, curN);
        }
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt,
                                                       IsHwMode>::ProcessChunk(WpChunkInfo& c,
                                                                               LocalTensor<FmapType>& al1,
                                                                               LocalTensor<weightType>& bl1,
                                                                               GM_ADDR filter, GM_ADDR y, GM_ADDR bias,
                                                                               const ExtendParams* extendParams,
                                                                               bool& needLoadBias)
{
    if (fmFull_) {
        // Whole core window resident: load once per spatial chunk, K offsets stay absolute.
        this->LoadFmapL1Chunk(0, c.curHi, c.hiLoadOff, c.padTop, c.padBottom, c.curWi, c.wiLoadOff, 0,
                              static_cast<uint32_t>(this->tiling_->singleCoreCi));
        SetFlag<HardEvent::MTE2_MTE1>(WP_EVT_FMAP_DONE);
        WaitFlag<HardEvent::MTE2_MTE1>(WP_EVT_FMAP_DONE);
        this->SetupLoad3DForChunk(c.curHi, c.mOff, c.curM, c.padTop, c.padBottom, c.woOff, c.padLeft, c.padRight,
                                  c.curWi, AlignB(static_cast<uint32_t>(this->tiling_->singleCoreCi), this->GK0Fmap));
    }
    uint32_t loadedFmChunk = WP_INVALID_CHUNK;
    ProcessTiles(c, al1, bl1, filter, y, bias, extendParams, loadedFmChunk, needLoadBias);
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, ConvFormat WeightFmt, bool IsHwMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                       isNHWCout, WeightFmt, IsHwMode>::Process(GM_ADDR x, GM_ADDR filter,
                                                                                                GM_ADDR bias, GM_ADDR y,
                                                                                                const ExtendParams*
                                                                                                    extendParams)
{
    if (!this->coreActive_ || this->actualCo_ == 0 || this->singleCoreBatch_ == 0) {
        return;
    }

    LocalTensor<FmapType> al1(TPosition::A1, 0, this->al1ElemCount_);
    LocalTensor<weightType> bl1(TPosition::B1, this->bl1OffBytes_, this->bl1ElemCount_);

    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    this->l0Pingpong_ = 0;
    bool needLoadBias = true;

    for (this->innerBatchIter_ = 0; this->innerBatchIter_ < this->singleCoreBatch_; this->innerBatchIter_++) {
        this->curBatchIdx_ = this->batchStart_ + this->innerBatchIter_;
        this->SetFmapGmBatch(x, this->curBatchIdx_, 0);

        uint64_t hwOut = static_cast<uint64_t>(this->tiling_->hout) * this->tiling_->wout;
        if constexpr (IsHwMode) {
            bool needRowSplit = this->actualWo_ < static_cast<uint32_t>(this->tiling_->wout);
            for (uint32_t hoOff = 0; hoOff < this->actualHo_; hoOff += this->hoL0_) {
                uint32_t curHo = this->hoL0_;
                if (hoOff + curHo > this->actualHo_) {
                    curHo = this->actualHo_ - hoOff;
                }
                for (uint32_t woOff = 0; woOff < this->actualWo_; woOff += this->woL0_) {
                    uint32_t curWo = this->woL0_;
                    if (woOff + curWo > this->actualWo_) {
                        curWo = this->actualWo_ - woOff;
                    }
                    WpChunkInfo c;
                    this->CalcChunkFmap(hoOff, curHo, c.curHi, c.padTop, c.padBottom, c.hiLoadOff);
                    this->CalcChunkFmapW(woOff, curWo, c.curWi, c.padLeft, c.padRight, c.wiLoadOff);
                    c.curM = curHo * curWo;
                    c.curMAlign = AlignB(c.curM, GM0);
                    c.mOff = hoOff;
                    c.woOff = woOff;
                    c.outOff = (this->hoIdxStart_ + hoOff) * static_cast<uint32_t>(this->tiling_->wout) +
                               this->woIdxStart_ + woOff;
                    c.fpMSize = needRowSplit ? curWo : c.curM;
                    c.fpDnNum = needRowSplit ? curHo : 1;
                    c.fpDstDnStride = needRowSplit ? static_cast<uint32_t>(this->tiling_->wout) :
                                                     static_cast<uint32_t>(hwOut);
                    ProcessChunk(c, al1, bl1, filter, y, bias, extendParams, needLoadBias);
                }
            }
        } else {
            for (uint32_t mOff = 0; mOff < this->actualM_; mOff += this->hoL0_) {
                uint32_t curM = this->hoL0_;
                if (mOff + curM > this->actualM_) {
                    curM = this->actualM_ - mOff;
                }
                WpChunkInfo c;
                this->CalcChunkFmap(mOff, curM, c.curHi, c.padTop, c.padBottom, c.hiLoadOff);
                c.curWi = this->orgWin_;
                c.wiLoadOff = 0;
                c.padLeft = 0;
                c.padRight = 0;
                c.curM = curM;
                c.curMAlign = AlignB(curM, GM0);
                c.mOff = mOff;
                c.woOff = 0;
                c.outOff = this->mIdxStart_ + mOff;
                c.fpMSize = curM;
                c.fpDnNum = 1;
                c.fpDstDnStride = static_cast<uint32_t>(hwOut);
                ProcessChunk(c, al1, bl1, filter, y, bias, extendParams, needLoadBias);
            }
        }
    }

    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    // Only the unsplit path signals bias-consumed; this path has no group reload.
    if (this->tiling_->hasBias && this->tiling_->nL0 == this->tiling_->nBL1) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
    }
}

#endif // CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_H
