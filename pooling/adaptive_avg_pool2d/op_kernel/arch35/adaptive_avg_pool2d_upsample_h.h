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
 * \file adaptive_avg_pool2d_upsample_h.h
 * \brief UpsampleH template: optimized for H upsampling + W downsampling.
 *        H upsampling means each input row is reused by many output rows.
 *        We batch-load input H rows (hiFactor), transpose to [hiFactor*wIn, VL],
 *        then for each input row accumulate its W-reduced contribution into all
 *        Ho outputs that cover it. This avoids SmallKernel's totalOuter explosion.
 *
 *        Algorithm per block (ncIdx, hoIdx):
 *          1. Clear outBuf (per-Ho accumulators)
 *          2. For each hiBatch in [hiMin, hiMax):
 *             a. CopyIn [VL, hiBatch, wInAlign]
 *             b. Transpose to [hiBatch*wInAlign, VL]
 *             c. For each hi in batch:
 *                - Find all Ho whose window covers this hi (sliding cursor)
 *                - AccumulateW: sum W window for each such Ho into outBuf[ho]
 *          3. CalAvgOneHo: divide outBuf by kernelH * kernelW
 *          4. TransOut + CopyOut
 */

#ifndef ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_H_
#define ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_H_

#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dUpsampleHNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;
using namespace AdaptiveAvgPool2dPoolingBaseNs;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dUpsampleH
    : protected AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dUpsampleHTilingData> {
    using Base = AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dUpsampleHTilingData>;

public:
    __aicore__ inline AdaptiveAvgPool2dUpsampleH(const AdaptivePool2dUpsampleHTilingData* tilingData, TPipe* pipe)
        : Base(tilingData, pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void AccumulateW(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void AccumulateWBulk(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void AccumulateWUpsample(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void WReduceOneRow(int64_t rowOffset);
    __aicore__ inline void ScatterSumToHo(int64_t hoLocal);
    __aicore__ inline void WReduceAndScatter(int64_t rowOffset, int64_t hoStart, int64_t hoCount);
    __aicore__ inline void WReduceAndScatterBulk(int64_t rowOffset, int64_t hoStart, int64_t hoCount);
    __aicore__ inline void CalWiToWoInfo();
    __aicore__ inline void CopyOutBufRow(int64_t srcHoLocal, int64_t dstHoLocal);
    __aicore__ inline void BroadcastOutBufRow(int64_t srcHoLocal, int64_t dstHoStart, int64_t dstHoCount);
    __aicore__ inline void ClearOutBufRows(int64_t hoStart, int64_t hoCount);
    __aicore__ inline void EarlyCastTransOut(int64_t hoNum);
    __aicore__ inline void EarlyCastCopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void CompactCopyOut(int64_t ncIdx, int64_t ncNum, int64_t compactHoNum, int64_t hoGlobalStart,
                                          int64_t hoNum);
    __aicore__ inline void CompactEarlyCastCopyOut(int64_t ncIdx, int64_t ncNum, int64_t compactHoNum,
                                                   int64_t hoGlobalStart, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);

    TBuf<QuePosition::VECCALC> wiWoStartBuf_;
    TBuf<QuePosition::VECCALC> wiWoCountBuf_;
    bool isWUpsample_ = false;
    bool isBulkWReduce_ = false;
    int64_t cachedNcIdx_ = -1;
    int64_t cachedHiBase_ = -1;
    int64_t cachedHiBatch_ = 0;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (!this->InitCommon(x, y)) {
        return;
    }
    isWUpsample_ = (this->tilingData_->wOut > this->tilingData_->wIn);
    isBulkWReduce_ = IsSameType<T, float>::value && !isWUpsample_ &&
                     (this->tilingData_->wIn == this->tilingData_->wOut + 1);
    uint64_t vfLenI32 = AAP_V_REG_SIZE / sizeof(int32_t);
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wOut), vfLenI32) * sizeof(int32_t);
    uint64_t transRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->hiFactor) * this->wInAlign_,
                                            static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint64_t transBufSize = transRowAlign * this->vlNum_ * sizeof(T);
    uint64_t outRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->hoFactor) * this->wOutAlign_,
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint64_t outBufSize = outRowAlign * this->vlNum_ * sizeof(float);
    this->pipe_->InitBuffer(this->inputQue_, 1, this->tilingData_->inputQueSize);
    this->pipe_->InitBuffer(this->resQue1_, 1, this->tilingData_->resQue1Size);
    if (this->tilingData_->resQue2Size > 0) {
        this->pipe_->InitBuffer(this->resQue2_, 1, this->tilingData_->resQue2Size);
    }
    this->pipe_->InitBuffer(this->transBuf_, transBufSize);
    this->pipe_->InitBuffer(this->outBuf_, outBufSize);
    this->pipe_->InitBuffer(this->wStartBuf_, wBufSize);
    this->pipe_->InitBuffer(this->wKerSizeBuf_, wBufSize);
    if (isWUpsample_) {
        uint64_t dataBlock = AAP_UB_BLOCK_SIZE;
        uint64_t wiBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wIn) * sizeof(int32_t), dataBlock);
        this->pipe_->InitBuffer(wiWoStartBuf_, wiBufSize);
        this->pipe_->InitBuffer(wiWoCountBuf_, wiBufSize);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::AccumulateW(int64_t rowOffset, int64_t hoLocal)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * this->vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset1 = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::AccumulateWBulk(int64_t rowOffset,
                                                                                       int64_t hoLocal)
{
    if constexpr (IsSameType<T, float>::value) {
        LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
        __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
        LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
        __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

        uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
        uint32_t rowBase = static_cast<uint32_t>(rowOffset);
        uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
        uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> outReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = 0; wo < woNum; wo++) {
                uint32_t inputOffset = (rowBase + static_cast<uint32_t>(wo)) * this->vlNum_;
                uint32_t outOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

                MicroAPI::Duplicate(sumReg, 0.0f);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outReg, outAddr + outOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::Duplicate(sumReg, 0.0f);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + vfLenFp32);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + this->vlNum_ + vfLenFp32);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outReg, outAddr + outOffset + vfLenFp32);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset + vfLenFp32, outReg, preg);
                }
            }
        }
    } else {
        AccumulateW(rowOffset, hoLocal);
    }
}

// W-upsampling: for each wi, scatter its value to all covering wo positions, then add to outBuf[hoLocal].
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::AccumulateWUpsample(int64_t rowOffset,
                                                                                           int64_t hoLocal)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t wiNum = static_cast<uint16_t>(this->tilingData_->wIn);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wi = 0; wi < wiNum; wi++) {
            uint32_t inputOffset = (rowBase + static_cast<uint32_t>(wi)) * this->vlNum_;
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);

            uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
            uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
            for (uint16_t j = 0; j < woCount; j++) {
                uint32_t wo = woStart + static_cast<uint32_t>(j);
                uint32_t outOffset = outBase + wo * this->vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + outOffset);
                MicroAPI::Add(outReg, outReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                uint32_t inputOffset1 = inputOffset + vfLenFp32;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset1);
                for (uint16_t j = 0; j < woCount; j++) {
                    uint32_t wo = woStart + static_cast<uint32_t>(j);
                    uint32_t outOffset1 = outBase + wo * this->vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + outOffset1);
                    MicroAPI::Add(outReg, outReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset1, outReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CalWiToWoInfo()
{
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    int32_t wIn = this->tilingData_->wIn;
    int64_t wOutDim = this->tilingData_->wOut;
    int64_t wInDim = this->tilingData_->wIn;
    uint16_t vfLen = AAP_V_REG_SIZE / sizeof(int32_t);
    uint16_t loopSize = ops::CeilDiv(static_cast<uint16_t>(wIn), vfLen);
    uint32_t dataLen = wIn;

    using IndexRegType = typename Base::IndexRegType;

    __VEC_SCOPE__
    {
        IndexRegType startIdxReg;
        IndexRegType endIdxReg;
        IndexRegType countReg;
        IndexRegType dupReg;
        MicroAPI::RegTensor<int32_t> startDstReg;
        MicroAPI::RegTensor<int32_t> countDstReg;
        MicroAPI::MaskReg calMask;

        MicroAPI::Duplicate(dupReg, static_cast<ID_T>(wInDim));
        for (uint16_t i = 0; i < loopSize; i++) {
            if constexpr (IsSameType<ID_T, int64_t>::value) {
                calMask = MicroAPI::UpdateMask<ID_T, MicroAPI::RegTraitNumTwo>(dataLen);
            } else {
                calMask = MicroAPI::UpdateMask<ID_T>(dataLen);
            }
            ID_T startIdx = i * vfLen;
            MicroAPI::Arange(startIdxReg, startIdx);
            MicroAPI::Adds(endIdxReg, startIdxReg, static_cast<ID_T>(1), calMask);
            MicroAPI::Muls(startIdxReg, startIdxReg, static_cast<ID_T>(wOutDim), calMask);
            MicroAPI::Muls(endIdxReg, endIdxReg, static_cast<ID_T>(wOutDim), calMask);
            MicroAPI::Adds(endIdxReg, endIdxReg, static_cast<ID_T>(wInDim - 1), calMask);
            MicroAPI::Div(startIdxReg, startIdxReg, dupReg, calMask);
            MicroAPI::Div(endIdxReg, endIdxReg, dupReg, calMask);
            MicroAPI::Sub(countReg, endIdxReg, startIdxReg, calMask);

            if constexpr (IsSameType<ID_T, int64_t>::value) {
                startDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)startIdxReg.reg[0];
                countDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)countReg.reg[0];
                MicroAPI::DataCopy(wiWoStartAddr + i * vfLen, startDstReg, calMask);
                MicroAPI::DataCopy(wiWoCountAddr + i * vfLen, countDstReg, calMask);
            } else {
                MicroAPI::DataCopy(wiWoStartAddr + i * vfLen, startIdxReg, calMask);
                MicroAPI::DataCopy(wiWoCountAddr + i * vfLen, countReg, calMask);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CopyOutBufRow(int64_t srcHoLocal,
                                                                                     int64_t dstHoLocal)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    uint32_t rowElems = this->wOutAlign_ * this->vlNum_;
    uint32_t srcOffset = static_cast<uint32_t>(srcHoLocal) * rowElems;
    uint32_t dstOffset = static_cast<uint32_t>(dstHoLocal) * rowElems;
    Add(outLocal[dstOffset], outLocal[dstOffset], outLocal[srcOffset], rowElems);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::BroadcastOutBufRow(int64_t srcHoLocal,
                                                                                          int64_t dstHoStart,
                                                                                          int64_t dstHoCount)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    uint32_t rowElems = this->wOutAlign_ * this->vlNum_;
    uint32_t srcOffset = static_cast<uint32_t>(srcHoLocal) * rowElems;
    for (int64_t j = 0; j < dstHoCount; j++) {
        uint32_t dstOffset = static_cast<uint32_t>(dstHoStart + j) * rowElems;
        Adds(outLocal[dstOffset], outLocal[srcOffset], 0.0f, rowElems);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::ClearOutBufRows(int64_t hoStart, int64_t hoCount)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    uint32_t rowElems = this->wOutAlign_ * this->vlNum_;
    uint32_t startOffset = static_cast<uint32_t>(hoStart) * rowElems;
    uint32_t totalElems = static_cast<uint32_t>(hoCount) * rowElems;
    Duplicate(outLocal[startOffset], 0.0f, totalElems);
}

// W pre-reduction once per hi; result reused by all Ho that cover this hi.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::WReduceOneRow(int64_t rowOffset)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * this->vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
            uint32_t sumOffset = static_cast<uint32_t>(wo) * this->vlNum_;

            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(sumAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(sumAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::ScatterSumToHo(int64_t hoLocal)
{
    LocalTensor<float> sumLocal = this->sumBuf_.template Get<float>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();

    __ubuf__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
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

// Fused W-reduction + scatter: keeps sumReg in register across Ho iterations.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::WReduceAndScatter(int64_t rowOffset,
                                                                                         int64_t hoStart,
                                                                                         int64_t hoCount)
{
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    uint16_t hoCnt = static_cast<uint16_t>(hoCount);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * this->vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);

            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }

            for (uint16_t j = 0; j < hoCnt; j++) {
                uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) * this->wOutAlign_ *
                                         this->vlNum_ +
                                     static_cast<uint32_t>(wo) * this->vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + outOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t j = 0; j < hoCnt; j++) {
                    uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) *
                                             this->wOutAlign_ * this->vlNum_ +
                                         static_cast<uint32_t>(wo) * this->vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + outOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::WReduceAndScatterBulk(int64_t rowOffset,
                                                                                             int64_t hoStart,
                                                                                             int64_t hoCount)
{
    if constexpr (IsSameType<T, float>::value) {
        LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
        __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
        LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
        __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

        uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
        uint32_t rowBase = static_cast<uint32_t>(rowOffset);
        uint32_t rowStride = this->wOutAlign_ * this->vlNum_;
        uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
        uint16_t hoCnt = static_cast<uint16_t>(hoCount);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> outReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = 0; wo < woNum; wo++) {
                uint32_t inputOffset = (rowBase + static_cast<uint32_t>(wo)) * this->vlNum_;

                MicroAPI::Duplicate(sumReg, 0.0f);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                for (uint16_t j = 0; j < hoCnt; j++) {
                    uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) * rowStride +
                                         static_cast<uint32_t>(wo) * this->vlNum_;
                    MicroAPI::DataCopy(outReg, outAddr + outOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
                }

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::Duplicate(sumReg, 0.0f);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + vfLenFp32);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset + this->vlNum_ + vfLenFp32);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    for (uint16_t j = 0; j < hoCnt; j++) {
                        uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) * rowStride +
                                             static_cast<uint32_t>(wo) * this->vlNum_ + vfLenFp32;
                        MicroAPI::DataCopy(outReg, outAddr + outOffset);
                        MicroAPI::Add(outReg, outReg, sumReg, preg);
                        MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
                    }
                }
            }
        }
    } else {
        WReduceAndScatter(rowOffset, hoStart, hoCount);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::EarlyCastTransOut(int64_t hoNum)
{
    int64_t rowNum = hoNum * this->wOutAlign_;
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint64_t castLen = rowNumAlign * this->vlNum_;

    LocalTensor<float> srcFp32 = this->outBuf_.template Get<float>();
    LocalTensor<T> srcT = srcFp32.template ReinterpretCast<T>();
    if constexpr (IsSameType<T, half>::value) {
        Cast(srcT, srcFp32, RoundMode::CAST_NONE, castLen);
    } else {
        Cast(srcT, srcFp32, RoundMode::CAST_RINT, castLen);
    }

    LocalTensor<T> dstLocal = this->resQue1_.template AllocTensor<T>();
    this->TransposeB16(dstLocal, srcT, rowNumAlign, this->vlNum_);
    this->resQue1_.EnQue(dstLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::EarlyCastCopyOut(int64_t ncIdx, int64_t ncNum,
                                                                                        int64_t hoGlobal, int64_t hoNum)
{
    uint64_t hwOutStride = ops::CeilAlign(static_cast<uint64_t>(hoNum * this->wOutAlign_),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    LocalTensor<T> resOutLocal = this->resQue1_.template DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(this->tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = hwOutStride * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = this->outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    for (int64_t ho = 0; ho < hoNum; ho++) {
        int64_t yOff = ncBase * this->outHW_ + (hoGlobal + ho) * this->tilingData_->wOut;
        uint64_t srcOff = static_cast<uint64_t>(ho) * this->wOutAlign_;
        DataCopyPad(this->yGm_[yOff], resOutLocal[srcOff], valueParams);
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    this->resQue1_.FreeTensor(resOutLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CompactCopyOut(int64_t ncIdx, int64_t ncNum,
                                                                                      int64_t compactHoNum,
                                                                                      int64_t hoGlobalStart,
                                                                                      int64_t hoNum)
{
    int64_t hIn = this->tilingData_->hIn;
    int64_t hOut = this->tilingData_->hOut;
    uint64_t hwOutStride = ops::CeilAlign(static_cast<uint64_t>(compactHoNum * this->wOutAlign_),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    LocalTensor<float> resOutLocal = this->resQue1_.template DeQue<float>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(this->tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = hwOutStride * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = this->outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    if constexpr (IsSameType<T, float>::value) {
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        int64_t ci = 0;
        int64_t prevHStart = -1;
        int64_t prevKH = -1;
        for (int64_t ho = 0; ho < hoNum; ho++) {
            int64_t hoGlobal = hoGlobalStart + ho;
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
            if (ho > 0 && (kH != 1 || prevKH != 1 || hStart != prevHStart)) {
                ci++;
            }
            uint64_t srcOff = static_cast<uint64_t>(ci) * this->wOutAlign_;
            int64_t yOff = ncBase * this->outHW_ + hoGlobal * this->tilingData_->wOut;
            DataCopyPad(this->yGm_[yOff], resOutLocal[srcOff], valueParams);
            prevHStart = hStart;
            prevKH = kH;
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else {
        LocalTensor<T> castOutLocal = this->resQue2_.template AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castOutLocal, resOutLocal, RoundMode::CAST_NONE, ncNum * hwOutStride);
        } else {
            Cast(castOutLocal, resOutLocal, RoundMode::CAST_RINT, ncNum * hwOutStride);
        }
        this->resQue2_.EnQue(castOutLocal);
        castOutLocal = this->resQue2_.template DeQue<T>();
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        int64_t ci = 0;
        int64_t prevHStart = -1;
        int64_t prevKH = -1;
        for (int64_t ho = 0; ho < hoNum; ho++) {
            int64_t hoGlobal = hoGlobalStart + ho;
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
            if (ho > 0 && (kH != 1 || prevKH != 1 || hStart != prevHStart)) {
                ci++;
            }
            uint64_t srcOff = static_cast<uint64_t>(ci) * this->wOutAlign_;
            int64_t yOff = ncBase * this->outHW_ + hoGlobal * this->tilingData_->wOut;
            DataCopyPad(this->yGm_[yOff], castOutLocal[srcOff], valueParams);
            prevHStart = hStart;
            prevKH = kH;
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        this->resQue2_.FreeTensor(castOutLocal);
    }
    this->resQue1_.FreeTensor(resOutLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CompactEarlyCastCopyOut(
    int64_t ncIdx, int64_t ncNum, int64_t compactHoNum, int64_t hoGlobalStart, int64_t hoNum)
{
    int64_t hIn = this->tilingData_->hIn;
    int64_t hOut = this->tilingData_->hOut;
    uint64_t hwOutStride = ops::CeilAlign(static_cast<uint64_t>(compactHoNum * this->wOutAlign_),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    LocalTensor<T> resOutLocal = this->resQue1_.template DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(this->tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = hwOutStride * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = this->outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    int64_t ci = 0;
    int64_t prevHStart = -1;
    int64_t prevKH = -1;
    for (int64_t ho = 0; ho < hoNum; ho++) {
        int64_t hoGlobal = hoGlobalStart + ho;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t kH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
        if (ho > 0 && (kH != 1 || prevKH != 1 || hStart != prevHStart)) {
            ci++;
        }
        uint64_t srcOff = static_cast<uint64_t>(ci) * this->wOutAlign_;
        int64_t yOff = ncBase * this->outHW_ + hoGlobal * this->tilingData_->wOut;
        DataCopyPad(this->yGm_[yOff], resOutLocal[srcOff], valueParams);
        prevHStart = hStart;
        prevKH = kH;
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    this->resQue1_.FreeTensor(resOutLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::ProcessOneBlock(const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hoNum = blockPara.hoNum;
    int64_t hOut = this->tilingData_->hOut;

    if (ncIdx != cachedNcIdx_) {
        cachedHiBase_ = -1;
        cachedHiBatch_ = 0;
        cachedNcIdx_ = ncIdx;
    }

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;

    constexpr int64_t MAX_COMPACT_HO = 128;
    int64_t hoToCompact[MAX_COMPACT_HO];
    int64_t compactHoNum = 0;
    bool useCompact = (hoNum <= MAX_COMPACT_HO);

    if (useCompact) {
        int64_t prevHStart = -1;
        int64_t prevKH = -1;
        for (int64_t ho = 0; ho < hoNum; ho++) {
            int64_t hoGlobal = hoGlobalStart + ho;
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
            if (ho == 0 || kH != 1 || prevKH != 1 || hStart != prevHStart) {
                compactHoNum++;
            }
            hoToCompact[ho] = compactHoNum - 1;
            prevHStart = hStart;
            prevKH = kH;
        }
        if (compactHoNum == hoNum) {
            useCompact = false;
        }
    }

    if (!useCompact) {
        int64_t hoCursor = 0;
        int64_t hoCleared = 0;
        for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
            int64_t hiBatch = (hiBase + this->tilingData_->hiFactor > hiMax) ? (hiMax - hiBase) :
                                                                               this->tilingData_->hiFactor;
            if (hiBase != cachedHiBase_ || hiBatch != cachedHiBatch_) {
                this->CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
                this->TransInputBatch(hiBatch);
                cachedHiBase_ = hiBase;
                cachedHiBatch_ = hiBatch;
            }
            for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
                int64_t hi = hiBase + hiOff;
                while (hoCursor < hoNum) {
                    int64_t hoGlobal = hoGlobalStart + hoCursor;
                    int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                    if (hEnd <= hi) {
                        hoCursor++;
                    } else {
                        break;
                    }
                }
                int64_t hoScatterStart = hoCursor;
                int64_t hoScatterCount = 0;
                for (int64_t hoLocal = hoCursor; hoLocal < hoNum; hoLocal++) {
                    int64_t hoGlobal = hoGlobalStart + hoLocal;
                    int64_t hStart = (hoGlobal * hIn) / hOut;
                    if (hStart <= hi) {
                        hoScatterCount++;
                    } else {
                        break;
                    }
                }
                if (hoScatterCount > 0) {
                    int64_t scatterEnd = hoScatterStart + hoScatterCount;
                    if (scatterEnd > hoCleared) {
                        int64_t clearStart = (hoCleared > hoScatterStart) ? hoCleared : hoScatterStart;
                        ClearOutBufRows(clearStart, scatterEnd - clearStart);
                        hoCleared = scatterEnd;
                    }
                }
                if (hoScatterCount > 1) {
                    int64_t hoG0 = hoGlobalStart + hoScatterStart;
                    int64_t kH0 = ((hoG0 + 1) * hIn + hOut - 1) / hOut - (hoG0 * hIn) / hOut;
                    if (isWUpsample_) {
                        if (kH0 == 1) {
                            AccumulateWUpsample(hiOff * this->wInAlign_, hoScatterStart);
                            BroadcastOutBufRow(hoScatterStart, hoScatterStart + 1, hoScatterCount - 1);
                        } else {
                            for (int64_t j = 0; j < hoScatterCount; j++) {
                                AccumulateWUpsample(hiOff * this->wInAlign_, hoScatterStart + j);
                            }
                        }
                    } else {
                        if (kH0 == 1) {
                            if (isBulkWReduce_) {
                                AccumulateWBulk(hiOff * this->wInAlign_, hoScatterStart);
                            } else {
                                AccumulateW(hiOff * this->wInAlign_, hoScatterStart);
                            }
                            BroadcastOutBufRow(hoScatterStart, hoScatterStart + 1, hoScatterCount - 1);
                        } else {
                            if (isBulkWReduce_) {
                                WReduceAndScatterBulk(hiOff * this->wInAlign_, hoScatterStart, hoScatterCount);
                            } else {
                                WReduceAndScatter(hiOff * this->wInAlign_, hoScatterStart, hoScatterCount);
                            }
                        }
                    }
                } else if (hoScatterCount == 1) {
                    if (isWUpsample_) {
                        AccumulateWUpsample(hiOff * this->wInAlign_, hoScatterStart);
                    } else {
                        if (isBulkWReduce_) {
                            AccumulateWBulk(hiOff * this->wInAlign_, hoScatterStart);
                        } else {
                            AccumulateW(hiOff * this->wInAlign_, hoScatterStart);
                        }
                    }
                }
            }
        }

        for (int64_t hoLocal = 0; hoLocal < hoNum;) {
            int64_t hoGlobal = hoGlobalStart + hoLocal;
            int64_t kernelH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - (hoGlobal * hIn) / hOut;
            this->CalAvgOneHo(kernelH, hoLocal);
            int64_t groupCount = 1;
            if (kernelH == 1) {
                int64_t hStart = (hoGlobal * hIn) / hOut;
                for (int64_t j = hoLocal + 1; j < hoNum; j++) {
                    int64_t hoG = hoGlobalStart + j;
                    int64_t kHj = ((hoG + 1) * hIn + hOut - 1) / hOut - (hoG * hIn) / hOut;
                    if ((hoG * hIn) / hOut == hStart && kHj == 1) {
                        groupCount++;
                    } else {
                        break;
                    }
                }
                if (groupCount > 1) {
                    BroadcastOutBufRow(hoLocal, hoLocal + 1, groupCount - 1);
                }
            }
            hoLocal += groupCount;
        }

        if constexpr (IsSameType<T, float>::value) {
            this->TransOut(hoNum);
            this->CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
        } else {
            EarlyCastTransOut(hoNum);
            EarlyCastCopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
        }
        return;
    }

    int64_t hoCursor = 0;
    int64_t compactCleared = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = (hiBase + this->tilingData_->hiFactor > hiMax) ? (hiMax - hiBase) :
                                                                           this->tilingData_->hiFactor;
        if (hiBase != cachedHiBase_ || hiBatch != cachedHiBatch_) {
            this->CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
            this->TransInputBatch(hiBatch);
            cachedHiBase_ = hiBase;
            cachedHiBatch_ = hiBatch;
        }

        for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
            int64_t hi = hiBase + hiOff;
            while (hoCursor < hoNum) {
                int64_t hoGlobal = hoGlobalStart + hoCursor;
                int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                if (hEnd <= hi) {
                    hoCursor++;
                } else {
                    break;
                }
            }

            int64_t hoScatterStart = hoCursor;
            int64_t hoScatterCount = 0;
            for (int64_t hoLocal = hoCursor; hoLocal < hoNum; hoLocal++) {
                int64_t hoGlobal = hoGlobalStart + hoLocal;
                int64_t hStart = (hoGlobal * hIn) / hOut;
                if (hStart <= hi) {
                    hoScatterCount++;
                } else {
                    break;
                }
            }

            if (hoScatterCount > 0) {
                int64_t cStart = hoToCompact[hoScatterStart];
                int64_t cEnd = hoToCompact[hoScatterStart + hoScatterCount - 1] + 1;
                if (cEnd > compactCleared) {
                    int64_t clearFrom = (compactCleared > cStart) ? compactCleared : cStart;
                    ClearOutBufRows(clearFrom, cEnd - clearFrom);
                    compactCleared = cEnd;
                }

                int64_t compactCount = cEnd - cStart;
                if (compactCount > 1) {
                    if (isWUpsample_) {
                        for (int64_t j = 0; j < compactCount; j++) {
                            AccumulateWUpsample(hiOff * this->wInAlign_, cStart + j);
                        }
                    } else {
                        if (isBulkWReduce_) {
                            WReduceAndScatterBulk(hiOff * this->wInAlign_, cStart, compactCount);
                        } else {
                            WReduceAndScatter(hiOff * this->wInAlign_, cStart, compactCount);
                        }
                    }
                } else {
                    if (isWUpsample_) {
                        AccumulateWUpsample(hiOff * this->wInAlign_, cStart);
                    } else {
                        if (isBulkWReduce_) {
                            AccumulateWBulk(hiOff * this->wInAlign_, cStart);
                        } else {
                            AccumulateW(hiOff * this->wInAlign_, cStart);
                        }
                    }
                }
            }
        }
    }

    {
        int64_t ci = 0;
        for (int64_t ho = 0; ho < hoNum;) {
            int64_t hoGlobal = hoGlobalStart + ho;
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - hStart;
            this->CalAvgOneHo(kH, ci);
            int64_t groupCount = 1;
            if (kH == 1) {
                for (int64_t j = ho + 1; j < hoNum; j++) {
                    int64_t hoG = hoGlobalStart + j;
                    int64_t kHj = ((hoG + 1) * hIn + hOut - 1) / hOut - (hoG * hIn) / hOut;
                    if ((hoG * hIn) / hOut == hStart && kHj == 1) {
                        groupCount++;
                    } else {
                        break;
                    }
                }
            }
            ho += groupCount;
            ci++;
        }
    }

    if constexpr (IsSameType<T, float>::value) {
        this->TransOut(compactHoNum);
        CompactCopyOut(ncIdx, ncNum, compactHoNum, hoGlobalStart, hoNum);
    } else {
        EarlyCastTransOut(compactHoNum);
        CompactEarlyCastCopyOut(ncIdx, ncNum, compactHoNum, hoGlobalStart, hoNum);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    // Compute W kernel info (vector ops) then sync V->S before scalar reads.
    this->CalWKernelInfo();
    if (isWUpsample_) {
        CalWiToWoInfo();
    }
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        BlockParam blockPara;
        this->CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dUpsampleHNamespace
#endif // ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_H_
