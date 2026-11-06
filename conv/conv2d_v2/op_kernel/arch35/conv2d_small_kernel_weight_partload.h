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

// Weight-partload small kernel: the weight does not fully fit in L1 (kBL1 < full K and/or
// nBL1 < singleCoreCo), so it is reloaded block by block from GM while the K reduction runs.
//
// Scope (kept in sync with Conv2dBaseTiling::GetSmallKernelVal):
//   - dav-35 family only; NZ weight (FRACTAL_Z) only; group conv supported in M mode
//     (NORMAL_CONV runs a single group iteration; OPT group advances one packed fweight per
//     iteration, enlarge tail included — the M-mode group loop mirrors
//     Conv2dSmallKernelParallelism::ProcessMMode; ORI group does not occur on 3510: every
//     group conv arrives as OPT fweights). Multi-batch A16W8 is allowed (the legacy
//     single-batch guard was dropped upstream in 80f6f02f6).
//   - fmap/weight same dtype, or A16W8 (fp16 fmap x int8 weight). For A16W8 the tiling k0
//     follows the weight dtype (32), so kAL1/kBL1/kL0 stay 32-aligned while the kernel drives
//     the K loop by the fmap-aligned kTotalFmap_ and ceil-pads every weight copy to GK0 (32),
//     mirroring Conv2dSmallKernel::MmadAccumulateTile.
//   - pad <= kernel, no weight-UB-trans, no C04, innerBatch == 1 (enforced by
//     IsSmallKernelBlocked); bias / vector fixp params stay fully loaded in L1.
//
// The fmap load strategy is a compile-time template parameter (WpFmLoadMode) so this single
// template cross-cuts the three fmap strategies of the legacy small kernels (names follow the
// tiling-section design in part_load_weight.txt):
//   FULL         - fmap fully resident in L1 (kAL1 covers the whole K), one FM buffer per
//                  spatial chunk (legacy Conv2dSmallKernel);
//   SPLIT        - fmap split-loaded in kAL1-sized chunks (kAL1 < full K), double-buffered
//                  ping-pong (legacy Conv2dSmallKernelFmPartload);
//   FULL_TO_SPLIT- fmap nominally full-load, but the kernel proactively splits Cin in
//                  halves/quarters and double-buffers, so FM loads overlap with MMAD (legacy
//                  Conv2dSmallKernelParallelism "full-load turned split").
//
// The weight is reloaded per (K block, N tile) and double-buffered when the tiling reserved a
// BL1 ping-pong (pBufferFlag bit 4), prefetching block k+1 while block k is in MMAD. The K loop
// advances in "K runs" = intersection of the weight K block and the FM L1 chunk, so kAL1/kBL1
// do not need to divide each other; kL0 tiles never straddle a block boundary (tiling gate).
//
// L1 layout: [FM buf x fmBufCnt][weight buf x wtBufCnt][bias][scale0][reluW0][scale1][reluW1]

#if defined(__DAV_35_FAMILY__)

#include "conv2d_small_kernel_parallelism.h"

using namespace AscendC;

enum class WpFmLoadMode : uint8_t {
    FULL,
    SPLIT,
    FULL_TO_SPLIT,
};

// Event ids (all <= 7; flags are per (src,dst) pipe pair, so equal ids on different pairs are
// independent):
//   0 / 1 : M_MTE1    L0A/L0B ping-pong (inherited)
//   2 / 3 : MTE2_MTE1 / MTE1_MTE2  FM buffer 0 / 1 loaded / released
//   4     : MTE2_MTE1 / MTE1_MTE2  weight buffer 0 loaded / released;
//           M_MTE1 id 4 additionally syncs the bias table (BT) overwrite with the previous MMAD
//   5     : MTE2_MTE1  bias L1 loaded (EVT_BIAS_DONE, inherited)
//   6     : MTE2_MTE1 / MTE1_MTE2  weight buffer 1 loaded / released
//   7     : MTE1_MTE2  bias L1 released (EVT_GROUP_BIAS_DONE, inherited)
constexpr event_t WP_EVT_FM0 = static_cast<event_t>(2);
constexpr event_t WP_EVT_FM1 = static_cast<event_t>(3);
constexpr event_t WP_EVT_W0 = static_cast<event_t>(4);
constexpr event_t WP_EVT_W1 = static_cast<event_t>(6);
constexpr event_t WP_EVT_BT_SYNC = static_cast<event_t>(4); // M_MTE1 pair only
constexpr uint32_t WP_INVALID_IDX = ~0u;
constexpr uint32_t WP_L1_PB_BL1_BIT = 4; // pBufferFlag bit: BL1 ping-pong reserved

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
          bool isNHWCin = false, bool isNHWCout = false, bool IsHwMode = false,
          WpFmLoadMode FmMode = WpFmLoadMode::FULL>
class Conv2dSmallKernelWeightPartload
    : public Conv2dSmallKernelParallelism<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout,
                                          ConvFormat::FRACTAL_Z, IsHwMode> {
public:
    using BaseT = Conv2dSmallKernelParallelism<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout,
                                               ConvFormat::FRACTAL_Z, IsHwMode>;
    using L0cT = typename BaseT::L0cT;

    __aicore__ inline void Init(const Conv2DTilingData& tiling);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* extendParams);

private:
    // FM/weight buffer events; index 1 is only used when the buffer count is 2.
    __aicore__ inline event_t FmEv(uint32_t buf) const
    {
        return buf == 0 ? WP_EVT_FM0 : WP_EVT_FM1;
    }
    __aicore__ inline event_t WEv(uint32_t buf) const
    {
        return buf == 0 ? WP_EVT_W0 : WP_EVT_W1;
    }

    __aicore__ inline uint32_t SetupLayout();
    __aicore__ inline void CalcFmChunk(uint32_t fmChunk, uint32_t& cinOff, uint32_t& curCinOri) const;
    __aicore__ inline uint32_t FmBufOf(uint32_t fmChunk) const
    {
        return FmMode == WpFmLoadMode::FULL ? 0 : (fmChunk & 1);
    }
    __aicore__ inline void LoadFmChunk(uint32_t fmChunk, const WpChunkInfo& c);
    __aicore__ inline void LoadWeightBlock(uint32_t kOff, uint32_t curK, uint32_t nOff, uint32_t curN,
                                           uint32_t n1Tile, uint32_t wbuf);
    __aicore__ inline void DoLoadBL0Block(LocalTensor<weightType>& bl0, LocalTensor<weightType>& bl1, uint32_t kOff,
                                          uint32_t curK, uint32_t n1Tile);
    __aicore__ inline void RunKRange(LocalTensor<FmapType>& al1, LocalTensor<weightType>& bl1,
                                     LocalTensor<L0cT>& cl0, MmadParams& mp, uint32_t relKOff, uint32_t kLen,
                                     uint32_t nOff, uint32_t curN, uint32_t n1Tile, bool isFirstRun, bool isLastRun,
                                     bool& needLoadBias);
    __aicore__ inline void ProcessTiles(WpChunkInfo& c, GM_ADDR y, GM_ADDR bias,
                                        const ExtendParams* extendParams, uint32_t groupIter,
                                        bool& needLoadBias);
    __aicore__ inline void ProcessChunk(WpChunkInfo& c, GM_ADDR y, GM_ADDR bias,
                                        const ExtendParams* extendParams, uint32_t groupIter,
                                        bool& needLoadBias);

    uint32_t kBlkCnt_ = 0;   // number of weight K blocks
    uint32_t k1Blk_ = 0;     // weight K block size in k0 units
    uint32_t kStep_ = 0;     // K elements covered by one FM L1 chunk
    uint32_t nBlk_ = 0;      // weight N block size in elements
    uint32_t nBlkCnt_ = 0;   // number of weight N blocks
    uint32_t n1Tile_ = 0;    // max N per L0 tile in n0 units
    uint32_t nTileStep_ = 0; // max N per L0 tile in elements
    uint32_t fmBufCnt_ = 1;  // FM L1 buffers: 1 (FULL) / 2 (SPLIT, FULL_TO_SPLIT)
    uint32_t wtBufCnt_ = 1;  // weight L1 buffers, from pBufferFlag BL1 ping-pong bit
    uint32_t bl1BufBytes_ = 0;
    bool btUsed_ = false;    // bias table already written at least once

    // Double-buffer state (per spatial chunk in Process; INVALID = buffer free/stale).
    uint32_t fmChunkLoaded_[2] = {WP_INVALID_IDX, WP_INVALID_IDX};
    bool fmPending_[2] = {false, false}; // FM load issued, not yet consumed
    uint32_t wBlkLoaded_[2] = {WP_INVALID_IDX, WP_INVALID_IDX};
    bool wPending_[2] = {false, false}; // weight load issued, not yet consumed
};

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode, FmMode>::Init(const Conv2DTilingData&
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

    // FM chunk granularity per strategy.
    if constexpr (FmMode == WpFmLoadMode::FULL) {
        kStep_ = fullK;
        this->cinL1_ = AlignB(static_cast<uint32_t>(tiling.singleCoreCi), this->GK0Fmap);
    } else if constexpr (FmMode == WpFmLoadMode::FULL_TO_SPLIT) {
        // SPLIT: tiling itself chunked the fmap (kAL1 < full K).
        uint32_t kStepRaw = tiling.kAL1 < tiling.kBL1 ? static_cast<uint32_t>(tiling.kAL1) :
                                                        static_cast<uint32_t>(tiling.kBL1);
        if (kStepRaw == 0) {
            this->coreActive_ = false;
            return;
        }
        this->cinL1_ = AlignB(kStepRaw / kernelHxW, this->GK0Fmap);
        if (this->cinL1_ == 0) {
            this->coreActive_ = false;
            return;
        }
        kStep_ = static_cast<uint32_t>(this->cinL1_) * kernelHxW;
    } else {
        // FULL_TO_SPLIT: fmap is fully resident in tiling's view (kAL1 >= fullK), but the kernel
        // proactively halves Cin and double-buffers so FM loads overlap with MMAD. The half is
        // floor-aligned in fmap units so 2 * kStep_ never exceeds the reserved full-load
        // budget. The dispatcher selects SPLIT only when this half is non-degenerate.
        uint32_t cinFullFmap = AlignB(static_cast<uint32_t>(tiling.singleCoreCi), this->GK0Fmap);
        uint32_t halfCin = cinFullFmap / CIN_L1_SPLIT_HALF / this->GK0Fmap * this->GK0Fmap;
        if (halfCin == 0 || static_cast<uint64_t>(halfCin) * kernelHxW >= fullK) {
            this->coreActive_ = false;
            return;
        }
        this->cinL1_ = halfCin;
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

    // Buffer counts: FM is double-buffered for SPLIT/FULL_TO_SPLIT (the tiling reserved 2 x kAL1, or
    // the full window which two half splits still fit into); FULL keeps a single buffer and
    // reloads per spatial chunk, protected by the MTE1 completion instead of release flags.
    fmBufCnt_ = (FmMode == WpFmLoadMode::FULL) ? 1 : 2;
    // Weight: honor the BL1 ping-pong the tiling reserved (bit 4 of pBufferFlag).
    wtBufCnt_ = ((static_cast<uint32_t>(tiling.pBufferFlag) >> WP_L1_PB_BL1_BIT) & 1) != 0 ? 2 : 1;

    // FM buffer size: whole core window when fully loaded, otherwise the max chunk window.
    WpChunkInfo c;
    if constexpr (FmMode == WpFmLoadMode::FULL) {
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
    bl1BufBytes_ = this->bl1ElemCount_ * sizeof(weightType);

    if (SetupLayout() > TOTAL_L1_SIZE) {
        // The tiling reserved kBL1 * nBL1 with ping-pong; if a single block still does not
        // fit (n1Tile_ capped it), drop the ping-pong and retry once.
        if (wtBufCnt_ > 1) {
            wtBufCnt_ = 1;
            if (SetupLayout() > TOTAL_L1_SIZE) {
                this->coreActive_ = false;
            }
        } else {
            this->coreActive_ = false;
        }
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline uint32_t
Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin, isNHWCout, IsHwMode,
                                FmMode>::SetupLayout()
{
    // [FM buf x fmBufCnt_][weight buf x wtBufCnt_][bias][scale0][reluW0][scale1][reluW1]
    this->bl1OffBytes_ = fmBufCnt_ * this->al1BufBytes_;
    uint32_t afterBl1 = this->bl1OffBytes_ + wtBufCnt_ * bl1BufBytes_;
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
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode, FmMode>::CalcFmChunk(uint32_t fmChunk,
                                                                                                  uint32_t& cinOff,
                                                                                                  uint32_t& curCinOri)
    const
{
    cinOff = fmChunk * this->cinL1_;
    curCinOri = this->cinL1_;
    if (cinOff + curCinOri > static_cast<uint32_t>(this->tiling_->singleCoreCi)) {
        curCinOri = static_cast<uint32_t>(this->tiling_->singleCoreCi) - cinOff;
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode, FmMode>::LoadFmChunk(uint32_t fmChunk,
                                                                                                  const WpChunkInfo& c)
{
    uint32_t cinOff;
    uint32_t curCinOri;
    CalcFmChunk(fmChunk, cinOff, curCinOri);
    this->LoadFmapL1Chunk(FmBufOf(fmChunk), c.curHi, c.hiLoadOff, c.padTop, c.padBottom, c.curWi, c.wiLoadOff, cinOff,
                          curCinOri);
    SetFlag<HardEvent::MTE2_MTE1>(FmEv(FmBufOf(fmChunk)));
    this->SetupLoad3DForChunk(c.curHi, c.mOff, c.curM, c.padTop, c.padBottom, c.woOff, c.padLeft, c.padRight, c.curWi,
                              AlignB(curCinOri, this->GK0Fmap));
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode,
                                                        FmMode>::LoadWeightBlock(uint32_t kOff, uint32_t curK,
                                                                                 uint32_t nOff, uint32_t curN,
                                                                                 uint32_t n1Tile, uint32_t wbuf)
{
    // FRACTAL_Z weight: [k1][n1Total_][GN0][GK0] inside the current group/fweight block.
    // filterGm_ is re-based per group iteration by Process (NORMAL: offset 0), and n1Total_
    // carries that block's n1 row width (groupCoutStep_-aligned), mirroring
    // Conv2dSmallKernelParallelism::ProcessMMode. Only this tile's N range of one K block is
    // copied; the tail block is ceil-padded to GK0 (A16W8: curK is fmap-aligned, the copy
    // rounds up to the weight k0).
    LocalTensor<weightType> bl1(TPosition::B1, this->bl1OffBytes_ + wbuf * bl1BufBytes_, this->bl1ElemCount_);
    uint32_t k1Block = CeilDiv(curK, this->GK0);
    uint32_t k1Start = kOff / this->GK0;
    uint32_t n1Start = (this->nIdx_ * static_cast<uint32_t>(this->tiling_->singleCoreCo) + nOff) / GN0;

    uint64_t srcGmOff = (static_cast<uint64_t>(k1Start) * this->n1Total_ + n1Start) * GN0 * this->GK0;
    uint32_t tileBytes = GN0 * this->GK0 * sizeof(weightType);
    uint16_t blkLen = static_cast<uint16_t>((n1Tile * tileBytes) / 32);
    uint16_t srcGap = static_cast<uint16_t>(((this->n1Total_ - n1Tile) * tileBytes) / 32);
    DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
    DataCopy(bl1, this->filterGm_[srcGmOff], cp);
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode, FmMode>::DoLoadBL0Block(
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
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode,
                                                        FmMode>::RunKRange(LocalTensor<FmapType>& al1,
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
            // Mirror Conv2dSmallKernel::MmadAccumulateTile: the fmap side uses the fmap-aligned
            // tail, the weight side is padded up to the weight k0 (differs for A16W8).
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
                    // The bias table is shared by all N tiles; wait for the previous MMAD
                    // before overwriting it (LoadBiasToBT only syncs when nL0 < nBL1).
                    SetFlag<HardEvent::M_MTE1>(WP_EVT_BT_SYNC);
                    WaitFlag<HardEvent::M_MTE1>(WP_EVT_BT_SYNC);
                }
                this->LoadBiasToBT(nOff, curN);
                btUsed_ = true;
                // The bias-L1 release token (EVT_GROUP_BIAS_DONE) is re-armed at the end of
                // each group iteration by Process, after every MTE1 read of this group.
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
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode,
                                                        FmMode>::ProcessTiles(WpChunkInfo& c, GM_ADDR y, GM_ADDR bias,
                                                                              const ExtendParams* extendParams,
                                                                              uint32_t groupIter,
                                                                              bool& needLoadBias)
{
    uint32_t fullK = this->kTotalFmap_;
    uint32_t kBL1 = static_cast<uint32_t>(this->tiling_->kBL1);
    // actualCo_ changes per group iteration (OPT enlarge tail / N-tail cores), so the N block
    // count is refreshed here instead of being fixed by Init().
    this->nBlkCnt_ = CeilDiv(this->actualCo_, this->nBlk_);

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
                // M mode reloads bias/scale with the per-group offset (NORMAL: offset 0);
                // HW mode has no group axis, keep the baseline loader.
                if constexpr (IsHwMode) {
                    this->LoadBiasScaleL1(bias, extendParams);
                } else {
                    this->LoadBiasScaleL1ForGroup(bias, extendParams, groupIter);
                }
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            }

            // The weight block depends on the N tile, so the cache is invalidated per tile.
            wBlkLoaded_[0] = WP_INVALID_IDX;
            wBlkLoaded_[1] = WP_INVALID_IDX;
            wPending_[0] = false;
            wPending_[1] = false;

            for (uint32_t kBlk = 0; kBlk < kBlkCnt_; kBlk++) {
                uint32_t kBlkOff = kBlk * kBL1;
                uint32_t curKBlk = fullK - kBlkOff;
                if (curKBlk > kBL1) {
                    curKBlk = kBL1;
                }
                uint32_t wbuf = kBlk % wtBufCnt_;
                if (wBlkLoaded_[wbuf] != kBlk) {
                    WaitFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                    LoadWeightBlock(kBlkOff, curKBlk, nOff, curN, n1Tile, wbuf);
                    SetFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                    wBlkLoaded_[wbuf] = kBlk;
                    wPending_[wbuf] = true;
                }
                // Prefetch the next weight block into the alternate buffer while this one is
                // in MMAD (double buffer only).
                if (wtBufCnt_ == 2 && kBlk + 1 < kBlkCnt_ && wBlkLoaded_[(kBlk + 1) & 1] != kBlk + 1) {
                    uint32_t nextOff = (kBlk + 1) * kBL1;
                    uint32_t nextK = fullK - nextOff;
                    if (nextK > kBL1) {
                        nextK = kBL1;
                    }
                    WaitFlag<HardEvent::MTE1_MTE2>(WEv((kBlk + 1) & 1));
                    LoadWeightBlock(nextOff, nextK, nOff, curN, n1Tile, (kBlk + 1) & 1);
                    SetFlag<HardEvent::MTE2_MTE1>(WEv((kBlk + 1) & 1));
                    wBlkLoaded_[(kBlk + 1) & 1] = kBlk + 1;
                    wPending_[(kBlk + 1) & 1] = true;
                }

                uint32_t kCur = kBlkOff;
                uint32_t kEnd = kBlkOff + curKBlk;
                while (kCur < kEnd) {
                    uint32_t fmChunk = kCur / kStep_;
                    uint32_t chunkEnd = (fmChunk + 1) * kStep_;
                    if (chunkEnd > fullK) {
                        chunkEnd = fullK;
                    }
                    uint32_t runEnd = chunkEnd < kEnd ? chunkEnd : kEnd;
                    uint32_t fbuf = FmBufOf(fmChunk);
                    if constexpr (FmMode != WpFmLoadMode::FULL) {
                        if (fmChunkLoaded_[fbuf] != fmChunk) {
                            WaitFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                            LoadFmChunk(fmChunk, c);
                            fmChunkLoaded_[fbuf] = fmChunk;
                            fmPending_[fbuf] = true;
                        }
                        // Prefetch the next FM chunk of this tile's K range.
                        if (runEnd < fullK) {
                            uint32_t nextChunk = runEnd / kStep_;
                            uint32_t nextBuf = FmBufOf(nextChunk);
                            if (fmChunkLoaded_[nextBuf] != nextChunk) {
                                WaitFlag<HardEvent::MTE1_MTE2>(FmEv(nextBuf));
                                LoadFmChunk(nextChunk, c);
                                fmChunkLoaded_[nextBuf] = nextChunk;
                                fmPending_[nextBuf] = true;
                            }
                        }
                    }
                    // Consume the load-done flag once per (re)load; FULL mode reloads per
                    // spatial chunk (ProcessChunk) and consumes it on the tile's first run.
                    if (fmPending_[fbuf]) {
                        WaitFlag<HardEvent::MTE2_MTE1>(FmEv(fbuf));
                        fmPending_[fbuf] = false;
                    }
                    if (wPending_[wbuf]) {
                        WaitFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                        wPending_[wbuf] = false;
                    }

                    LocalTensor<FmapType> al1(TPosition::A1, fbuf * this->al1BufBytes_, this->al1ElemPerBuf_);
                    LocalTensor<weightType> bl1(TPosition::B1, this->bl1OffBytes_ + wbuf * bl1BufBytes_,
                                               this->bl1ElemCount_);
                    bool releaseFm = (FmMode != WpFmLoadMode::FULL) && (runEnd == chunkEnd);
                    bool releaseW = (runEnd == kEnd);
                    bool isFirstRun = (kBlk == 0) && (kCur == kBlkOff);
                    RunKRange(al1, bl1, cl0, mp, kCur - fmChunk * kStep_, runEnd - kCur, nOff, curN, n1Tile,
                              isFirstRun, runEnd == fullK, needLoadBias);
                    // Releases are safe here: the run's last kl0 iteration already waited for
                    // MTE1_M, so the L0 loads reading these L1 buffers have completed.
                    if (releaseFm) {
                        SetFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                        fmChunkLoaded_[fbuf] = WP_INVALID_IDX;
                    }
                    if (releaseW) {
                        SetFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                        wBlkLoaded_[wbuf] = WP_INVALID_IDX;
                    }
                    kCur = runEnd;
                }
            }

            this->CopyOutResult(cl0, y, extendParams, c.outOff, c.fpMSize, c.curMAlign, c.fpDnNum, c.fpDstDnStride,
                                nOff, curN);
        }
    }
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode,
                                                        FmMode>::ProcessChunk(WpChunkInfo& c, GM_ADDR y, GM_ADDR bias,
                                                                              const ExtendParams* extendParams,
                                                                              uint32_t groupIter,
                                                                              bool& needLoadBias)
{
    if constexpr (FmMode == WpFmLoadMode::FULL) {
        // Whole core window resident: issue the (async) load once per spatial chunk; the first
        // tile consumes it via the FM0 flag. No release flag is needed: the previous chunk's
        // last L0A load has completed before this MTE2 overwrite (Wait<MTE1_M> ordering).
        LoadFmChunk(0, c);
        fmChunkLoaded_[0] = 0;
        fmPending_[0] = true;
    } else {
        fmChunkLoaded_[0] = WP_INVALID_IDX;
        fmChunkLoaded_[1] = WP_INVALID_IDX;
        fmPending_[0] = false;
        fmPending_[1] = false;
    }
    ProcessTiles(c, y, bias, extendParams, groupIter, needLoadBias);
}

template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type,
          bool isNHWCin, bool isNHWCout, bool IsHwMode, WpFmLoadMode FmMode>
__aicore__ inline void Conv2dSmallKernelWeightPartload<FmapType, weightType, biasType, out0Type, out1Type, isNHWCin,
                                                        isNHWCout, IsHwMode, FmMode>::Process(GM_ADDR x,
                                                                                              GM_ADDR filter,
                                                                                              GM_ADDR bias,
                                                                                              GM_ADDR y,
                                                                                              const ExtendParams*
                                                                                                  extendParams)
{
    if (!this->coreActive_ || this->actualCo_ == 0 || this->singleCoreBatch_ == 0) {
        return;
    }

    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    if constexpr (FmMode != WpFmLoadMode::FULL) {
        SetFlag<HardEvent::MTE1_MTE2>(WP_EVT_FM0);
        SetFlag<HardEvent::MTE1_MTE2>(WP_EVT_FM1);
    }
    SetFlag<HardEvent::MTE1_MTE2>(WP_EVT_W0);
    if (wtBufCnt_ > 1) {
        SetFlag<HardEvent::MTE1_MTE2>(WP_EVT_W1);
    }
    if constexpr (!IsHwMode) {
        // Bias-L1 ownership token (M mode): the initial Set feeds the first group iteration's
        // LoadBiasScaleL1ForGroup Wait; every processed group re-arms it at its end, so a
        // group's MTE2 reload only starts after all MTE1 bias reads of the previous group.
        if (this->tiling_->hasBias) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        }
    }
    this->l0Pingpong_ = 0;
    bool needLoadBias = true;

    for (this->innerBatchIter_ = 0; this->innerBatchIter_ < this->singleCoreBatch_; this->innerBatchIter_++) {
        this->curBatchIdx_ = this->batchStart_ + this->innerBatchIter_;
        uint64_t hwOut = static_cast<uint64_t>(this->tiling_->hout) * this->tiling_->wout;
        if constexpr (IsHwMode) {
            // HW mode: groups == 1 by construction (tiling gate); single group context.
            this->filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ weightType*>(filter));
            this->n1Total_ = AlignB(this->groupCoutStep_, GN0) / GN0;
            this->SetFmapGmBatch(x, this->curBatchIdx_, 0);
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
                    ProcessChunk(c, y, bias, extendParams, 0, needLoadBias);
                }
            }
        } else {
            // M mode: group-axis loop — NORMAL_CONV runs a single iteration; ORI group
            // advances one original group per iteration, OPT group one packed fweight
            // (enlarge tail handled by CalcActualCoForGroupIter). Each iteration re-targets
            // the FM GM base (group channel offset), the weight GM base (per group/fweight
            // block) and the per-group output offset, mirroring
            // Conv2dSmallKernelParallelism::ProcessMMode.
            for (uint32_t groupIter = 0; groupIter < this->singleGroupIter_; groupIter++) {
                uint32_t curActualCo = this->CalcActualCoForGroupIter(groupIter);
                if (curActualCo == INVALID_GROUP_ITER) {
                    continue; // no valid co for this group/fweight
                }
                this->curGroupCoutOff_ = (static_cast<uint64_t>(this->groupIdx_) * this->groupBlockStride_ +
                                          groupIter) *
                                         static_cast<uint64_t>(this->groupCoutStep_);
                uint64_t groupChanOff = (static_cast<uint64_t>(this->groupIdx_) * this->groupBlockStride_ +
                                         groupIter) *
                                        static_cast<uint64_t>(this->groupCinStep_);
                this->SetFmapGmBatch(x, this->curBatchIdx_, groupChanOff);

                uint32_t n1PerGroup = AlignB(this->groupCoutStep_, GN0) / GN0;
                uint64_t weightOneIterNz = static_cast<uint64_t>(this->k1Total_) * n1PerGroup * GN0 * this->GK0;
                uint64_t weightOffset = (static_cast<uint64_t>(this->groupIdx_) * this->groupBlockStride_ +
                                         groupIter) *
                                         weightOneIterNz;
                this->filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ weightType*>(filter) + weightOffset);
                this->n1Total_ = n1PerGroup;

                needLoadBias = true; // per-group bias/scale/relu reload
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
                    ProcessChunk(c, y, bias, extendParams, groupIter, needLoadBias);
                }
                // Release the bias L1 for the next group's reload: this MTE1 flag fires only
                // after every MTE1 read (LoadBiasToBT) of this group has completed.
                if (this->tiling_->hasBias) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
            }
        }
    }

    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    // Balance the release flags: every buffer ends up released (its last consumer set
    // MTE1_MTE2), so one Wait per used flag pairs with the initial Set + final release Set.
    if constexpr (FmMode != WpFmLoadMode::FULL) {
        WaitFlag<HardEvent::MTE1_MTE2>(WP_EVT_FM0);
        WaitFlag<HardEvent::MTE1_MTE2>(WP_EVT_FM1);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(WP_EVT_W0);
    if (wtBufCnt_ > 1) {
        WaitFlag<HardEvent::MTE1_MTE2>(WP_EVT_W1);
    }
    if constexpr (!IsHwMode) {
        // Pair the last group iteration's release Set (M mode only; HW never reloads).
        if (this->tiling_->hasBias) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        }
    }
}

#endif // __DAV_35_FAMILY__

#endif // CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_H
