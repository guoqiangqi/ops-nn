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
 * \file adaptive_avg_pool2d_split_c.h
 * \brief SplitC template: downsampling fallback for large kernels. Streams input
 *        H-rows in hiFactor-row batches and reduces arbitrarily large H/W windows
 *        per output point, NC-vectorized. Same streaming machinery as SplitW; this
 *        template is selected (lower priority) when SplitW's IsCapable rejects
 *        (e.g. NC below the SplitW threshold), keeping such cases off the slow
 *        scalar BigKernel path.
 *
 *        Hides base CopyInputBatch/TransInputBatch with wi-chunk versions
 *        (different signatures: wiBase/wiLen/wChunkAlign parameters).
 */

#ifndef ADAPTIVE_AVG_POOL2D_SPLIT_C_H_
#define ADAPTIVE_AVG_POOL2D_SPLIT_C_H_

#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dSplitCNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;
using namespace AdaptiveAvgPool2dPoolingBaseNs;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dSplitC
    : protected AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitCTilingData> {
    using Base = AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitCTilingData>;
public:
    __aicore__ inline AdaptiveAvgPool2dSplitC(const AdaptivePool2dSplitCTilingData* tilingData, TPipe* pipe)
        : Base(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Wi-chunk CopyIn/Transpose (hides base class default versions with different signatures)
    __aicore__ inline void CopyInputBatch(
        int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch,
        int64_t wiBase, int64_t wiLen, uint32_t wChunkAlign);
    __aicore__ inline void TransInputBatch(int64_t hiBatch, uint32_t wChunkAlign);
    // Unique accumulate functions (chunk-aware)
    __aicore__ inline void AccumulateW(
        int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void AccumulateWHUpsample(
        int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);

    // SplitC uses wInFactor (chunk width) alignment, not full wIn alignment
    uint32_t wInFactorAlign_;
};

// =============================================================================
// Init
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }
    this->inHW_ = this->tilingData_->hIn * this->tilingData_->wIn;
    this->outHW_ = this->tilingData_->hOut * this->tilingData_->wOut;

    this->vlNum_ = this->tilingData_->ncFactor;
    this->ubAlignNum_ = AAP_UB_BLOCK_SIZE / sizeof(T);
    wInFactorAlign_ = ops::CeilAlign(static_cast<uint32_t>(this->tilingData_->wInFactor), this->ubAlignNum_);
    this->wOutAlign_ = ops::CeilAlign(static_cast<uint32_t>(this->tilingData_->wOut), this->ubAlignNum_);

    int64_t curHandleBlockNum = this->tilingData_->blockFactor;
    if (GetBlockIdx() == this->tilingData_->useCoreNum - 1) {
        curHandleBlockNum = this->tilingData_->blockTail;
    }
    this->startBlockIdx_ = GetBlockIdx() * this->tilingData_->blockFactor;
    this->endBlockIdx_ = this->startBlockIdx_ + curHandleBlockNum;

    this->xGm_.SetGlobalBuffer((__gm__ T*)x);
    this->yGm_.SetGlobalBuffer((__gm__ T*)y);

    uint64_t dataBlock = AAP_UB_BLOCK_SIZE;
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wOut) * sizeof(int32_t), dataBlock);
    uint64_t transRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(this->tilingData_->hiFactor) * wInFactorAlign_,
        static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint64_t transBufSize = transRowAlign * this->vlNum_ * sizeof(T);
    uint64_t sumBufSize = static_cast<uint64_t>(this->wOutAlign_) * this->vlNum_ * sizeof(float);
    uint64_t outRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(this->tilingData_->hoFactor) * this->wOutAlign_,
        static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint64_t outBufSize = outRowAlign * this->vlNum_ * sizeof(float);

    this->pipe_->InitBuffer(this->inputQue_, 1, this->tilingData_->inputQueSize);
    this->pipe_->InitBuffer(this->resQue1_, 1, this->tilingData_->resQue1Size);
    this->pipe_->InitBuffer(this->resQue2_, 1, this->tilingData_->resQue2Size);
    this->pipe_->InitBuffer(this->transBuf_, transBufSize);
    this->pipe_->InitBuffer(this->sumBuf_, sumBufSize);
    this->pipe_->InitBuffer(this->outBuf_, outBufSize);
    this->pipe_->InitBuffer(this->wStartBuf_, wBufSize);
    this->pipe_->InitBuffer(this->wKerSizeBuf_, wBufSize);
}

// =============================================================================
// CopyIn: load a [hiBatch, wiLen] tile (one wi-chunk) for VL NC channels.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CopyInputBatch(
    int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch,
    int64_t wiBase, int64_t wiLen, uint32_t wChunkAlign)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();

    int64_t gmOffset = ncIdx * this->tilingData_->ncFactor * this->inHW_ + hiStart * this->tilingData_->wIn + wiBase;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hiBatch),
        static_cast<uint32_t>(wiLen * sizeof(T)),
        static_cast<uint32_t>((this->tilingData_->wIn - wiLen) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = this->inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = hiBatch * wChunkAlign * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, this->xGm_[gmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    this->inputQue_.EnQue(xLocal);
}

// =============================================================================
// TransInputBatch: [VL, hiBatch*wChunkAlign] → [hiBatch*wChunkAlign, VL]
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::TransInputBatch(
    int64_t hiBatch, uint32_t wChunkAlign)
{
    LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    uint32_t colNum = static_cast<uint32_t>(hiBatch) * wChunkAlign;
    if constexpr (IsSameType<T, float>::value) {
        this->template TransposeB32<T>(transLocal, xLocal, this->vlNum_, colNum);
    } else {
        this->TransposeB16(transLocal, xLocal, this->vlNum_, colNum);
    }
    this->inputQue_.FreeTensor(xLocal);
}

// =============================================================================
// AccumulateW: chunk-aware W accumulation with overlap clipping.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::AccumulateW(
    int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        // Clip wo range to only positions overlapping current chunk [chunkStart, chunkEnd)
        uint16_t woFirst = 0;
        uint16_t woLast = woNum;
        for (uint16_t wo = 0; wo < woNum; wo++) {
            if (wStartAddr[wo] + wKerSizeAddr[wo] > chunkStart) {
                woFirst = wo;
                break;
            }
        }
        for (uint16_t wo = woNum; wo > woFirst; wo--) {
            if (wStartAddr[wo - 1] < chunkEnd) {
                woLast = wo;
                break;
            }
        }

        for (uint16_t wo = woFirst; wo < woLast; wo++) {
            int32_t wStart = wStartAddr[wo];
            int32_t wEnd = wStart + wKerSizeAddr[wo];
            int32_t ovStart = wStart > chunkStart ? wStart : chunkStart;
            int32_t ovEnd = wEnd < chunkEnd ? wEnd : chunkEnd;
            uint16_t cnt = ovEnd > ovStart ? static_cast<uint16_t>(ovEnd - ovStart) : 0;
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(ovStart - chunkStart)) * this->vlNum_;
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            for (uint16_t k = 0; k < cnt; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                for (uint16_t k = 0; k < cnt; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

// =============================================================================
// AccumulateWHUpsample: wi-driven scatter for H-upsampling + W-downsampling.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::AccumulateWHUpsample(
    int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wOut = this->tilingData_->wOut;

    for (int64_t localWi = 0; localWi < wiLen; localWi++) {
        int64_t globalWi = wiBase + localWi;
        uint32_t inputOffset = (rowBase + static_cast<uint32_t>(localWi)) * this->vlNum_;

        int64_t woStartI64 = (globalWi * wOut) / wIn;
        int64_t woEndI64 = ((globalWi + 1) * wOut + wIn - 1) / wIn;
        if (woEndI64 > wOut) {
            woEndI64 = wOut;
        }
        uint16_t wsVal = static_cast<uint16_t>(woStartI64);
        uint16_t weVal = static_cast<uint16_t>(woEndI64);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> outReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
            for (uint16_t wo = wsVal; wo < weVal; wo++) {
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                MicroAPI::Add(outReg, outReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                uint32_t inputOffset2 = inputOffset + vfLenFp32;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset2);
                for (uint16_t wo = wsVal; wo < weVal; wo++) {
                    uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                    MicroAPI::Add(outReg, outReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
                }
            }
        }
    }
}

// =============================================================================
// ProcessOneBlock: process one (ncIdx, hoIdx) block, streaming wi-chunks.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::ProcessOneBlock(
    const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hOut = this->tilingData_->hOut;

    this->CalWKernelInfo();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    this->ClearOutBuf();

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wInTile = this->tilingData_->wInFactor;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = this->tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }

        for (int64_t wiBase = 0; wiBase < wIn; wiBase += wInTile) {
            int64_t wiLen = wInTile;
            if (wiBase + wiLen > wIn) {
                wiLen = wIn - wiBase;
            }
            uint32_t wChunkAlign = ops::CeilAlign(static_cast<uint32_t>(wiLen), this->ubAlignNum_);

            CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch, wiBase, wiLen, wChunkAlign);
            TransInputBatch(hiBatch, wChunkAlign);

            for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
                int64_t hi = hiBase + hiOff;
                for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
                    int64_t hoGlobal = hoGlobalStart + hoLocal;
                    int64_t hStart = (hoGlobal * hIn) / hOut;
                    int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                    if (hEnd <= hi) {
                        continue;
                    }
                    if (hStart > hi) {
                        break;
                    }
                    AccumulateW(hiOff * wChunkAlign, hoLocal, wiBase, wiLen);
                }
            }
        }
    }

    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
        int64_t kernelH = hEnd - hStart;
        this->CalAvgOneHo(kernelH, hoLocal);
    }

    this->TransOut(hoNum);
    this->CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

// =============================================================================
// Process: main entry point
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    BlockParam blockPara;
    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        this->CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dSplitCNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_C_H_
