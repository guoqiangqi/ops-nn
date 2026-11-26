/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License in the root of the software repository for the full text of the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_ONLY_L0B_FM_PARTLOAD_H
#define CONV2D_ONLY_L0B_FM_PARTLOAD_H

#include "conv2d_only_l0b_mchunk.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

// ---------------------------------------------------------------------------
// only_l0b fm_partload: Cin-block splitting variant (arch35 FmPartload analog).
//
// Scenario: the full fmap window cannot co-reside with the weight in the L1
// budget (512KB). A1 holds only cinL1 channels per block, double-buffered
// across cin blocks; weight stays fully loaded in B1. K reduction spans
// multiple cin blocks per (chunk, N-tile).
//
// All shared machinery (B2 slab/pingpong supply, BT/FB lifecycle, ConvFix
// CO1 accumulation, fixpipe, quant/relu) is INHERITED from the M-chunk
// template — only A1 management and the K loop structure are new here.
//
// Selection: separate template, selected when kAL1 < kTotalAlign in tiling
// (fmap partial-load signal); the host thin layer guards that AL1+BL1
// full-load is feasible but streaming is preferred.
// ---------------------------------------------------------------------------

template <typename FmapT, typename WeightT, typename BiasT, typename OutT, bool IsNHWCin>
class Conv2dOnlyL0bFmPartload : public Conv2dOnlyL0bMChunk<FmapT, WeightT, BiasT, OutT, IsNHWCin> {
    using Base = Conv2dOnlyL0bMChunk<FmapT, WeightT, BiasT, OutT, IsNHWCin>;
    using Base::tiling_;
    using Base::cinAlign_;
    using Base::cin_;
    using Base::co_;
    using Base::k0_;
    using Base::kTotalAlign_;
    using Base::kIters_;
    using Base::nL0_;
    using Base::hoL0_;
    using Base::woL0_;
    using Base::ho_;
    using Base::wo_;
    using Base::batch_;
    using Base::hChunks_;
    using Base::wChunks_;
    using Base::hoTail_;
    using Base::woTail_;
    using Base::maxWinElems_;
    using Base::bl1Off_;
    using Base::biasOff_;
    using Base::scaleOff_;
    using Base::reluOff_;
    using Base::bl1Bytes_;
    using Base::biasBytes_;
    using Base::scaleBytes_;
    using Base::reluBytes_;
    using Base::slabFullLoad_;
    using Base::resFlag_;
    using Base::a1BufBytes_;
    using typename Base::ChunkWin;

public:
    __aicore__ inline Conv2dOnlyL0bFmPartload() = default;

    __aicore__ inline void Init(const Conv2DTilingData& tiling)
    {
        Base::Init(tiling);
        // Override A1 sizing: each buffer holds only cinL1 channels.
        // cinL1 comes from tiling (kAL1 / kernelHxkernelW), already k0-aligned.
        cinL1_ = tiling.kAL1 / tiling.kernelHxkernelW;
        cinL1Blocks_ = CeilDiv(cinAlign_, cinL1_);
        cinTailBlk_ = cinAlign_ % cinL1_;
        cinTailBlk_ = cinTailBlk_ == 0 ? cinL1_ : cinTailBlk_;
        // Per-block K iterations: kL0 spans k0 * khkw, cinL1 gives
        // cinL1 / k0 K-blocks within one cin block
        kItersPerBlk_ = cinL1_ / k0_;
        kItersTailBlk_ = cinTailBlk_ / k0_;
        totalKIters_ = cinAlign_ / k0_;
        // A1 buffer: maxWinElems * cinL1 (not full cinAlign), double-buffered
        a1BufBytes_ = static_cast<uint32_t>(AlignB(maxWinElems_ * cinL1_ * sizeof(FmapT), ADDR_ALIGN_SIZE));
        bl1Off_ = static_cast<uint32_t>(AlignB(2 * a1BufBytes_, ADDR_ALIGN_SIZE));
        biasOff_ = bl1Off_ + static_cast<uint32_t>(AlignB(bl1Bytes_, ADDR_ALIGN_SIZE));
        scaleOff_ = biasOff_ + biasBytes_;
        reluOff_ = scaleOff_ + scaleBytes_;
        const uint32_t used = reluOff_ + reluBytes_;
        ascendc_assert((used <= OL0B_L1_BUDGET), "fm_partload: L1 budget overflow, used=%u", used);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* extendParams = nullptr)
    {
        Base::InitQuantRelu(extendParams);
        if (extendParams != nullptr &&
            (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
             tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU))) {
            SetFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB); // prime: FB free for the first tile
        }
        Base::LoadWeightBiasL1(filter, bias);
        SetFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);

        const uint32_t total = batch_ * hChunks_ * wChunks_;
        // Prefetch chunk 0's cin block 0 into A1 buffer 0
        LoadFmapCinBlock(x, 0, 0, 0);
        SetFlag<HardEvent::MTE2_M>(OL0B_MC_EVT_A1_BASE);
        for (uint32_t i = 0; i < total; i++) {
            const uint32_t buf = i & 1;
            WaitFlag<HardEvent::MTE2_M>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + buf));
            ComputeChunkCinSplit(y, x, i, buf, extendParams);
            SetFlag<HardEvent::M_MTE2>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + buf));
        }
    }

private:
    // Load one (chunk, cinBlock) window into the given A1 buffer.
    // The spatial window math (ChunkWin) is inherited; only the channel
    // range [cinOff, cinOff + curCin) differs from the full-load load.
    __aicore__ inline void LoadFmapCinBlock(GM_ADDR x, uint32_t chunkIdx, uint32_t cinBlock, uint32_t buf)
    {
        const uint32_t grid = hChunks_ * wChunks_;
        const uint32_t batchIdx = chunkIdx / grid;
        const uint32_t rem = chunkIdx % grid;
        const uint32_t hi = rem / wChunks_;
        const uint32_t wi = rem % wChunks_;
        ChunkWin w;
        Base::CalcChunkWindow(w, hi, wi);
        const uint32_t winElems = w.hiLoad * w.wiLoad;
        const uint32_t cinOff = cinBlock * cinL1_;
        const uint32_t curCin = (cinBlock == cinL1Blocks_ - 1) ? cinTailBlk_ : cinL1_;

        LocalTensor<FmapT> al1(TPosition::A1, buf * a1BufBytes_, winElems * curCin);
        GlobalTensor<FmapT> fmapGm;
        if constexpr (IsNHWCin) {
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->hin * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(w.hiStart) * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(w.wiStart) * tiling_->cin + cinOff;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Nd2NzParams p;
            p.ndNum = 1;
            p.nValue = winElems;
            p.dValue = curCin;
            p.srcNdMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->cin); // NHWC: channel stride is 1 within row
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = winElems;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        } else {
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->cin * tiling_->hin * tiling_->win +
                                   static_cast<uint64_t>(cinOff) * tiling_->hin * tiling_->win +
                                   static_cast<uint64_t>(w.hiStart) * tiling_->win + w.wiStart;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Dn2NzParams p;
            p.dnNum = 1;
            p.nValue = winElems;
            p.dValue = curCin;
            p.srcDnMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->hin * tiling_->win); // NCHW: channel-plane stride
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = winElems;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        }
    }

    // Compute one chunk: N-tiles outer, cin blocks inner (A1 double-buffer),
    // K-blocks within (B2 supply inherited from base).
    __aicore__ inline void ComputeChunkCinSplit(GM_ADDR y, GM_ADDR x, uint32_t chunkIdx, uint32_t buf,
                                                const ExtendParams* extendParams)
    {
        const uint32_t grid = hChunks_ * wChunks_;
        const uint32_t batchIdx = chunkIdx / grid;
        const uint32_t rem = chunkIdx % grid;
        const uint32_t hi = rem / wChunks_;
        const uint32_t wi = rem % wChunks_;
        const uint32_t curHo = (hi == hChunks_ - 1) ? hoTail_ : hoL0_;
        const uint32_t curWo = (wi == wChunks_ - 1) ? woTail_ : woL0_;
        ChunkWin w;
        Base::CalcChunkWindow(w, hi, wi);
        const uint32_t winElems = w.hiLoad * w.wiLoad;

        // Per-chunk fmatrix + step positions (same as M-chunk)
        ConvFMatrixParams fMatrixParams;
        fMatrixParams.SetHFmap(w.hiLoad);
        fMatrixParams.SetWFmap(w.wiLoad);
        fMatrixParams.SetLeftPaddingSize(w.padLeft);
        fMatrixParams.SetRightPaddingSize(w.padRight);
        fMatrixParams.SetTopPaddingSize(w.padTop);
        fMatrixParams.SetBottomPaddingSize(w.padBottom);
        SetConvFMatrix(fMatrixParams);
        ConvFMatrixStepPosParams stepPosParams;
        stepPosParams.SetHStartPos(0);
        stepPosParams.SetWStartPos(0);
        stepPosParams.SetHStep(static_cast<uint16_t>((curHo - 1) * tiling_->strideH + 1));
        stepPosParams.SetWStep(static_cast<uint16_t>((curWo - 1) * tiling_->strideW + 1));
        SetConvFMatrixStepPos(stepPosParams);

        for (uint32_t nOff = 0; nOff < co_; nOff += nL0_) {
            const uint32_t curN = (co_ - nOff < nL0_) ? (co_ - nOff) : nL0_;
            const uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, OL0B_N0));
            ConvKernelParams kernelParams;
            kernelParams.SetKernelNum(curN);
            SetConvKernel(kernelParams);

            // B2 first, then BT, then FB (user requirement: L0 moves after LoadBL0)
            LocalTensor<WeightT> bl0First = Base::PrepareBL0First(nOff, curNAlign);
            if (tiling_->hasBias != 0) {
                Base::LoadBiasToBT(nOff, curNAlign);
            }
            Base::LoadScaleReluFB(nOff, curNAlign, extendParams);

            // First K block of the first cin block: reuse the pre-issued B2
            const uint32_t firstBlkIters = kItersPerBlk_;
            const uint32_t firstBlkCinBlkElems = k0_ * winElems;
            Base::DoConvFix(0, buf, firstBlkCinBlkElems, bl0First, totalKIters_ == 1);
            if (tiling_->hasBias != 0) {
                // Bias is consumed by the first K block only; release BT now so the
                // next N tile's BT copy can start while the remaining K blocks run.
                SetFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
            }

            // Rest of first cin block
            ConvStrideParams strideParams;
            strideParams.SetLoop3DstStride(curWo * OL0B_STRIDE_FACTOR);
            strideParams.SetLoop4DstStride(curHo * curWo * OL0B_STRIDE_FACTOR);
            SetConvStridePara(strideParams);
            for (uint32_t kIter = 1; kIter < firstBlkIters; kIter++) {
                const bool isLastK = (kIter == totalKIters_ - 1);
                if (isLastK) {
                    strideParams.SetLoop3DstStride(curWo);
                    strideParams.SetLoop4DstStride(curHo * curWo);
                    SetConvStridePara(strideParams);
                }
                LocalTensor<WeightT> bl0 = Base::PrepareBL0(kIter, nOff, curNAlign);
                Base::DoConvFix(kIter, buf, firstBlkCinBlkElems, bl0, isLastK);
            }

            // Remaining cin blocks: prefetch next block while computing current
            uint32_t globalKIter = firstBlkIters;
            for (uint32_t blk = 1; blk < cinL1Blocks_; blk++) {
                const uint32_t nextBuf = buf ^ 1; // alternate A1 buffer
                // Prefetch this cin block (if not already prefetched at chunk boundary)
                WaitFlag<HardEvent::M_MTE2>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + nextBuf));
                LoadFmapCinBlock(x, chunkIdx, blk, nextBuf);
                SetFlag<HardEvent::MTE2_M>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + nextBuf));
                // Wait for the prefetched block to land (enqueued on M)
                WaitFlag<HardEvent::MTE2_M>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + nextBuf));

                const uint32_t curBlkIters = (blk == cinL1Blocks_ - 1) ? kItersTailBlk_ : kItersPerBlk_;
                const uint32_t curBlkCin = (blk == cinL1Blocks_ - 1) ? cinTailBlk_ : cinL1_;
                const uint32_t blkCinBlkElems = k0_ * winElems;
                for (uint32_t kIter = 0; kIter < curBlkIters; kIter++) {
                    const bool isLastK = (globalKIter == totalKIters_ - 1);
                    if (isLastK) {
                        strideParams.SetLoop3DstStride(curWo);
                        strideParams.SetLoop4DstStride(curHo * curWo);
                        SetConvStridePara(strideParams);
                    }
                    LocalTensor<WeightT> bl0 = Base::PrepareBL0(globalKIter, nOff, curNAlign);
                    Base::DoConvFix(globalKIter, nextBuf, blkCinBlkElems, bl0, isLastK);
                    globalKIter++;
                }
                // Release this block's A1 buffer
                SetFlag<HardEvent::M_MTE2>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + nextBuf));
            }

            // M -> FIX fence + fixpipe (inherited)
            const event_t fixEv = static_cast<event_t>(resFlag_ & 1);
            SetFlag<HardEvent::M_FIX>(fixEv);
            WaitFlag<HardEvent::M_FIX>(fixEv);
            Base::DoFixpipe(y, batchIdx, hi, wi, curHo, curWo, nOff, curN);
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resFlag_ & 1));
            if (extendParams != nullptr &&
                (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
                 tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU))) {
                // All Fixpipes of this tile have consumed FB; next tile may overwrite it.
                SetFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB);
            }

            // Per-tile release: the next tile's slab wait consumes this.
            if (slabFullLoad_) {
                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            }
        }
    }

private:
    uint32_t cinL1_ = 0;
    uint32_t cinL1Blocks_ = 0;
    uint32_t cinTailBlk_ = 0;
    uint32_t kItersPerBlk_ = 0;
    uint32_t kItersTailBlk_ = 0;
    uint32_t totalKIters_ = 0;
};

#endif // __NPU_ARCH__ == 5162
#endif // CONV2D_ONLY_L0B_FM_PARTLOAD_H
