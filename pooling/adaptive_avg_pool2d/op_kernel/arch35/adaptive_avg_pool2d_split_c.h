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
 *        For H-downsampling with hiFactor > 1, uses AccumulateWBatchedReg to
 *        batch multiple hi rows per ho in a single VEC_SCOPE, reducing
 *        repeated outBuf loads/stores.
 *
 *        For H-upsampling (hOut > hIn, hoNum > 1), uses a two-phase approach:
 *        WReduceChunkToSum (W-reduce one hi row's chunk to sumBuf_) +
 *        ScatterSumToHo (scatter sumBuf_ to all covering ho positions in
 *        outBuf_). This avoids redundant W-reduction when one hi maps to
 *        multiple ho. Pattern follows UpsampleH's WReduceOneRow+ScatterSumToHo.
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
        : Base(tilingData, pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Shadows base CopyIn/Transpose with wi-chunk versions (different signatures)
    __aicore__ inline void CopyInputBatch(int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch,
                                          int64_t wiBase, int64_t wiLen, uint32_t wChunkAlign);
    __aicore__ inline void TransInputBatch(int64_t hiBatch, uint32_t wChunkAlign);
    __aicore__ inline void AccumulateW(int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void AccumulateWBatchedReg(uint32_t wChunkAlign, uint16_t hiStart, uint16_t hiEnd,
                                                 int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void WReduceChunkToSum(int64_t rowOffset, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void ScatterSumToHo(int64_t hoLocal);
    __aicore__ inline void CalWoChunkRange(int64_t wiBase, int64_t wiLen);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);

    // --- W-vectorization path for small NC (ncFactor < vfLen/2) ---
    // Instead of NC→VF transpose, processes nc channels serially.
    // Each channel's W-reduction uses VF ReduceSum (kW elements per VF op).
    __aicore__ inline void ProcessOneBlockWVec(const BlockParam& blockPara);
    __aicore__ inline void CopyInputRowWVec(int64_t ncChannel, int64_t hiRow, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void WReduceRowWVec(int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void WReduceRowToSumWVec(int64_t wiBase, int64_t wiLen);
    __aicore__ inline void ScatterSumToHoWVec(int64_t hoLocal);
    __aicore__ inline void CalAvgOneHoWVec(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void CopyOutOneNcWVec(int64_t ncChannel, int64_t hoGlobalStart, int64_t hoNum);

    // Uses wInFactor (chunk width) alignment, not full wIn
    uint32_t wInFactorAlign_;
    // wo range [woChunkFirst_, woChunkLast_) overlapping with current wi chunk,
    // set by WReduceChunkToSum and consumed by ScatterSumToHo
    uint16_t woChunkFirst_;
    uint16_t woChunkLast_;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (!this->InitCommon(x, y)) {
        return;
    }
    wInFactorAlign_ = ops::CeilAlign(static_cast<uint32_t>(this->tilingData_->wInFactor), this->ubAlignNum_);
    uint64_t dataBlock = AAP_UB_BLOCK_SIZE;
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wOut) * sizeof(int32_t), dataBlock);
    this->InitBuffers(wBufSize, wInFactorAlign_);
}

// CopyInputBatch: [hiBatch, wiLen] tile for VL NC channels
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CopyInputBatch(int64_t ncIdx, int64_t ncNum,
                                                                                   int64_t hiStart, int64_t hiBatch,
                                                                                   int64_t wiBase, int64_t wiLen,
                                                                                   uint32_t wChunkAlign)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();

    int64_t gmOffset = ncIdx * this->tilingData_->ncFactor * this->inHW_ + hiStart * this->tilingData_->wIn + wiBase;

    DataCopyExtParams paramsIn = {static_cast<uint16_t>(hiBatch), static_cast<uint32_t>(wiLen * sizeof(T)),
                                  static_cast<uint32_t>((this->tilingData_->wIn - wiLen) * sizeof(T)),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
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

// TransInputBatch: [VL, hiBatch*wChunkAlign] → [hiBatch*wChunkAlign, VL]
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::TransInputBatch(int64_t hiBatch,
                                                                                    uint32_t wChunkAlign)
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

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::AccumulateW(int64_t rowOffset, int64_t hoLocal,
                                                                                int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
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

        uint16_t woFirst = woChunkFirst_;
        uint16_t woLast = woChunkLast_;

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
                    uint32_t inputOffsetC = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffsetC);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::AccumulateWBatchedReg(
    uint32_t wChunkAlign, uint16_t hiStart, uint16_t hiEnd, int64_t hoLocal, int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        uint16_t woFirst = woChunkFirst_;
        uint16_t woLast = woChunkLast_;

        for (uint16_t wo = woFirst; wo < woLast; wo++) {
            int32_t wStart = wStartAddr[wo];
            int32_t wEnd = wStart + wKerSizeAddr[wo];
            int32_t ovStart = wStart > chunkStart ? wStart : chunkStart;
            int32_t ovEnd = wEnd < chunkEnd ? wEnd : chunkEnd;
            uint16_t cnt = ovEnd > ovStart ? static_cast<uint16_t>(ovEnd - ovStart) : 0;
            uint32_t wiOffset = static_cast<uint32_t>(ovStart - chunkStart);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            for (uint16_t hiOff = hiStart; hiOff < hiEnd; hiOff++) {
                uint32_t baseOffset = (static_cast<uint32_t>(hiOff) * wChunkAlign + wiOffset) * this->vlNum_;
                for (uint16_t k = 0; k < cnt; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
            }
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                for (uint16_t hiOff = hiStart; hiOff < hiEnd; hiOff++) {
                    uint32_t baseOffset = (static_cast<uint32_t>(hiOff) * wChunkAlign + wiOffset) * this->vlNum_;
                    for (uint16_t k = 0; k < cnt; k++) {
                        uint32_t inputOffsetC = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffsetC);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

// W-reduce one hi row's chunk to sumBuf, clipped to overlapping wo range.
// Stores [woChunkFirst_, woChunkLast_) for ScatterSumToHo.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::WReduceChunkToSum(int64_t rowOffset, int64_t wiBase,
                                                                                      int64_t wiLen)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    uint16_t woFirst = woChunkFirst_;
    uint16_t woLast = woChunkLast_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = woFirst; wo < woLast; wo++) {
            int32_t wStart = wStartAddr[wo];
            int32_t wEnd = wStart + wKerSizeAddr[wo];
            int32_t ovStart = wStart > chunkStart ? wStart : chunkStart;
            int32_t ovEnd = wEnd < chunkEnd ? wEnd : chunkEnd;
            uint16_t cnt = ovEnd > ovStart ? static_cast<uint16_t>(ovEnd - ovStart) : 0;
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(ovStart - chunkStart)) * this->vlNum_;
            uint32_t sumOffset = static_cast<uint32_t>(wo) * this->vlNum_;

            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < cnt; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(sumAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t k = 0; k < cnt; k++) {
                    uint32_t inputOffsetC = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffsetC);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(sumAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CalWoChunkRange(int64_t wiBase, int64_t wiLen)
{
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    uint16_t lo = 0;
    uint16_t hi = woNum;
    while (lo < hi) {
        uint16_t mid = lo + (hi - lo) / 2;
        if (wStartAddr[mid] + wKerSizeAddr[mid] <= chunkStart) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    woChunkFirst_ = lo;

    uint16_t lo2 = lo;
    uint16_t hi2 = woNum;
    while (lo2 < hi2) {
        uint16_t mid = lo2 + (hi2 - lo2) / 2;
        if (wStartAddr[mid] < chunkEnd) {
            lo2 = mid + 1;
        } else {
            hi2 = mid;
        }
    }
    woChunkLast_ = lo2;
}

// Scatter sumBuf to one ho position in outBuf: outBuf[ho][wo] += sumBuf[wo].
// Only iterates [woChunkFirst_, woChunkLast_) set by CalWoChunkRange.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::ScatterSumToHo(int64_t hoLocal)
{
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t woFirst = woChunkFirst_;
    uint16_t woLast = woChunkLast_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = woFirst; wo < woLast; wo++) {
            uint32_t sumOffset = static_cast<uint32_t>(wo) * this->vlNum_;
            uint32_t outOffset = outBase + sumOffset;

            MicroAPI::DataCopy(sumReg, sumAddr + sumOffset);
            MicroAPI::DataCopy(outReg, outAddr + outOffset);
            MicroAPI::Add(outReg, outReg, sumReg, preg);
            MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, sumAddr + sumOffset + vfLenFp32);
                MicroAPI::DataCopy(outReg, outAddr + outOffset + vfLenFp32);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset + vfLenFp32, outReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::ProcessOneBlock(const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hoNum = blockPara.hoNum;
    int64_t hOut = this->tilingData_->hOut;

    this->ClearOutBuf();
    this->CalWKernelInfo();

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wInTile = this->tilingData_->wInFactor;
    bool isHUpsample = (hOut > hIn && hoNum > 1);

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = (hiBase + this->tilingData_->hiFactor > hiMax) ? (hiMax - hiBase) :
                                                                           this->tilingData_->hiFactor;

        for (int64_t wiBase = 0; wiBase < wIn; wiBase += wInTile) {
            int64_t wiLen = wInTile;
            if (wiBase + wiLen > wIn) {
                wiLen = wIn - wiBase;
            }
            uint32_t wChunkAlign = ops::CeilAlign(static_cast<uint32_t>(wiLen), this->ubAlignNum_);

            CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch, wiBase, wiLen, wChunkAlign);
            TransInputBatch(hiBatch, wChunkAlign);
            CalWoChunkRange(wiBase, wiLen);

            if (isHUpsample) {
                for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
                    int64_t hi = hiBase + hiOff;
                    int64_t hoScatterStart = -1;
                    int64_t hoScatterCount = 0;
                    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
                        int64_t hoGlobal = hoGlobalStart + hoLocal;
                        int64_t hStart = (hoGlobal * hIn) / hOut;
                        int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                        if (hi >= hStart && hi < hEnd) {
                            if (hoScatterStart < 0) {
                                hoScatterStart = hoLocal;
                            }
                            hoScatterCount++;
                        } else if (hoScatterStart >= 0) {
                            break;
                        }
                    }
                    if (hoScatterCount > 1) {
                        WReduceChunkToSum(hiOff * wChunkAlign, wiBase, wiLen);
                        for (int64_t j = 0; j < hoScatterCount; j++) {
                            ScatterSumToHo(hoScatterStart + j);
                        }
                    } else if (hoScatterCount == 1) {
                        AccumulateW(hiOff * wChunkAlign, hoScatterStart, wiBase, wiLen);
                    }
                }
            }
            if (!isHUpsample) {
                for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
                    int64_t hoGlobal = hoGlobalStart + hoLocal;
                    int64_t hStart = (hoGlobal * hIn) / hOut;
                    int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                    int64_t hiStartClamped = hStart > hiBase ? hStart : hiBase;
                    int64_t hiEndClamped = hEnd < (hiBase + hiBatch) ? hEnd : (hiBase + hiBatch);
                    if (hiStartClamped < hiEndClamped) {
                        uint16_t hiStart16 = static_cast<uint16_t>(hiStartClamped - hiBase);
                        uint16_t hiEnd16 = static_cast<uint16_t>(hiEndClamped - hiBase);
                        AccumulateWBatchedReg(wChunkAlign, hiStart16, hiEnd16, hoLocal, wiBase, wiLen);
                    }
                }
            }
        }
    }

    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t kernelH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
        this->CalAvgOneHo(kernelH, hoLocal);
    }

    this->TransOut(hoNum);
    this->CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    uint32_t vfLenT = AAP_V_REG_SIZE / sizeof(T);
    bool useWVec = (this->vlNum_ < vfLenT / 2);

    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        BlockParam blockPara;
        this->CalBlockPara(curIdx, blockPara);
        if (useWVec) {
            ProcessOneBlockWVec(blockPara);
        } else {
            ProcessOneBlock(blockPara);
        }
    }
}

// ============= W-vectorization path for small NC =============

// CopyInputRowWVec: load one row [wiLen] for one nc channel into inputQue_
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CopyInputRowWVec(
    int64_t ncChannel, int64_t hiRow, int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();
    int64_t gmOffset = ncChannel * this->inHW_ + hiRow * this->tilingData_->wIn + wiBase;
    DataCopyExtParams paramsIn = {1, static_cast<uint32_t>(wiLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, this->xGm_[gmOffset], paramsIn, padParams);
    this->inputQue_.EnQue(xLocal);
}

// WReduceRowWVec: W-reduce input row for each wo, accumulate into outBuf[hoLocal][wo]
// outBuf layout: [hoFactor, wOutAlign] as fp32 (no NC dimension)
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::WReduceRowWVec(
    int64_t hoLocal, int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_;
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    uint16_t woFirst = woChunkFirst_;
    uint16_t woLast = woChunkLast_;

    for (uint16_t wo = woFirst; wo < woLast; wo++) {
        int32_t wStart = wStartAddr[wo];
        int32_t wEnd = wStart + wKerSizeAddr[wo];
        int32_t ovStart = wStart > chunkStart ? wStart : chunkStart;
        int32_t ovEnd = wEnd < chunkEnd ? wEnd : chunkEnd;
        if (ovEnd <= ovStart) continue;
        uint16_t cnt = static_cast<uint16_t>(ovEnd - ovStart);
        uint32_t inputOffset = static_cast<uint32_t>(ovStart - chunkStart);

        // VF ReduceSum across cnt T elements starting at inputAddr[inputOffset]
        float sum = 0.0f;
        uint32_t pos = inputOffset;
        uint32_t remaining = cnt;
        while (remaining >= vfLenFp32) {
            // Load vfLenFp32 T elements, cast to fp32, VF Add
            float chunkSum = 0.0f;
            for (uint32_t k = 0; k < vfLenFp32; k++) {
                chunkSum += static_cast<float>(inputAddr[pos + k]);
            }
            sum += chunkSum;
            pos += vfLenFp32;
            remaining -= vfLenFp32;
        }
        for (uint32_t k = 0; k < remaining; k++) {
            sum += static_cast<float>(inputAddr[pos + k]);
        }
        outAddr[outBase + wo] += sum;
    }
    this->inputQue_.FreeTensor(xLocal);
}

// WReduceRowToSumWVec: W-reduce input row to sumBuf (for scatter to multiple ho)
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::WReduceRowToSumWVec(
    int64_t wiBase, int64_t wiLen)
{
    LocalTensor<T> xLocal = this->inputQue_.template DeQue<T>();
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    uint16_t woFirst = woChunkFirst_;
    uint16_t woLast = woChunkLast_;

    for (uint16_t wo = woFirst; wo < woLast; wo++) {
        int32_t wStart = wStartAddr[wo];
        int32_t wEnd = wStart + wKerSizeAddr[wo];
        int32_t ovStart = wStart > chunkStart ? wStart : chunkStart;
        int32_t ovEnd = wEnd < chunkEnd ? wEnd : chunkEnd;
        if (ovEnd <= ovStart) {
            sumAddr[wo] = 0.0f;
            continue;
        }
        uint16_t cnt = static_cast<uint16_t>(ovEnd - ovStart);
        uint32_t inputOffset = static_cast<uint32_t>(ovStart - chunkStart);

        float sum = 0.0f;
        for (uint32_t k = 0; k < cnt; k++) {
            sum += static_cast<float>(inputAddr[inputOffset + k]);
        }
        sumAddr[wo] = sum;
    }
    this->inputQue_.FreeTensor(xLocal);
}

// ScatterSumToHoWVec: scatter sumBuf[wo] to outBuf[hoLocal][wo]
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::ScatterSumToHoWVec(int64_t hoLocal)
{
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_;
    uint16_t woFirst = woChunkFirst_;
    uint16_t woLast = woChunkLast_;

    for (uint16_t wo = woFirst; wo < woLast; wo++) {
        outAddr[outBase + wo] += sumAddr[wo];
    }
}

// CalAvgOneHoWVec: divide outBuf[hoLocal][wo] by kernelH * kernelW
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CalAvgOneHoWVec(
    int64_t kernelH, int64_t hoLocal)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    for (uint16_t wo = 0; wo < woNum; wo++) {
        float divisor = static_cast<float>(static_cast<int32_t>(kernelH) * wKerSizeAddr[wo]);
        outAddr[outBase + wo] /= divisor;
    }
}

// CopyOutOneNcWVec: copy outBuf[hoNum, wOut] to GM for one nc channel
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::CopyOutOneNcWVec(
    int64_t ncChannel, int64_t hoGlobalStart, int64_t hoNum)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    int64_t wOut = this->tilingData_->wOut;

    for (int64_t ho = 0; ho < hoNum; ho++) {
        uint32_t srcBase = static_cast<uint32_t>(ho) * this->wOutAlign_;
        int64_t gmOffset = ncChannel * this->outHW_ + (hoGlobalStart + ho) * wOut;
        for (int64_t w = 0; w < wOut; w++) {
            float val = ((__ubuf__ float*)outLocal.GetPhyAddr())[srcBase + w];
            T outVal;
            if constexpr (IsSameType<T, float>::value) {
                outVal = val;
            } else {
                outVal = static_cast<T>(val);
            }
            this->yGm_.SetValue(gmOffset + w, outVal);
        }
    }
}

// ProcessOneBlockWVec: W-vectorization main loop for small NC
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitC<T, ID_T, NC_FACTOR>::ProcessOneBlockWVec(const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hoNum = blockPara.hoNum;
    int64_t hOut = this->tilingData_->hOut;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wInTile = this->tilingData_->wInFactor;

    this->CalWKernelInfo();

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    for (int64_t nc = 0; nc < ncNum; nc++) {
        int64_t ncChannel = ncBase + nc;

        // Clear outBuf for this nc channel: [hoNum, wOutAlign] fp32
        {
            LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
            __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
            uint32_t total = static_cast<uint32_t>(this->tilingData_->hoFactor) * this->wOutAlign_;
            for (uint32_t i = 0; i < total; i++) {
                outAddr[i] = 0.0f;
            }
        }

        for (int64_t hi = hiMin; hi < hiMax; hi++) {
            // Find which ho positions this hi covers
            int64_t hoScatterStart = -1;
            int64_t hoScatterCount = 0;
            for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
                int64_t hoGlobal = hoGlobalStart + hoLocal;
                int64_t hStart = (hoGlobal * hIn) / hOut;
                int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                if (hi >= hStart && hi < hEnd) {
                    if (hoScatterStart < 0) hoScatterStart = hoLocal;
                    hoScatterCount++;
                } else if (hoScatterStart >= 0) {
                    break;
                }
            }
            if (hoScatterCount == 0) continue;

            for (int64_t wiBase = 0; wiBase < wIn; wiBase += wInTile) {
                int64_t wiLen = wInTile;
                if (wiBase + wiLen > wIn) wiLen = wIn - wiBase;

                CalWoChunkRange(wiBase, wiLen);
                CopyInputRowWVec(ncChannel, hi, wiBase, wiLen);

                if (hoScatterCount > 1) {
                    WReduceRowToSumWVec(wiBase, wiLen);
                    for (int64_t j = 0; j < hoScatterCount; j++) {
                        ScatterSumToHoWVec(hoScatterStart + j);
                    }
                } else {
                    WReduceRowWVec(hoScatterStart, wiBase, wiLen);
                }
            }
        }

        // Compute average
        for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
            int64_t hoGlobal = hoGlobalStart + hoLocal;
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kernelH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
            CalAvgOneHoWVec(kernelH, hoLocal);
        }

        // Copy out this nc channel
        CopyOutOneNcWVec(ncChannel, hoGlobalStart, hoNum);
    }
}

} // namespace AdaptivePool2dSplitCNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_C_H_
