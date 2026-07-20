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
 * \brief UpsampleH template with chunked wIn loading (wInFactor).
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
    __aicore__ inline void CopyInputBatch(int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch,
                                          int64_t wiBase, int64_t wiLen, uint32_t wChunkAlign);
    __aicore__ inline void TransInputBatch(int64_t hiBatch, uint32_t wChunkAlign);
    __aicore__ inline void AccumulateWChunk(int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void WReduceAndScatterChunk(int64_t rowOffset, int64_t hoStart, int64_t hoCount, int64_t wiBase,
                                                  int64_t wiLen);
    __aicore__ inline void AccumulateWUpsampleChunk(int64_t rowOffset, int64_t hoLocal, int64_t wiBase, int64_t wiLen);
    __aicore__ inline void CalWiToWoInfo();
    __aicore__ inline void CopyOutBufRow(int64_t srcHoLocal, int64_t dstHoLocal);
    __aicore__ inline void EarlyCastTransOut(int64_t hoNum);
    __aicore__ inline void EarlyCastCopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara, bool reuseInput);

    TBuf<QuePosition::VECCALC> wiWoStartBuf_;
    TBuf<QuePosition::VECCALC> wiWoCountBuf_;
    bool isWUpsample_ = false;
    uint32_t wInFactorAlign_;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (!this->InitCommon(x, y)) {
        return;
    }
    isWUpsample_ = (this->tilingData_->wOut > this->tilingData_->wIn);
    wInFactorAlign_ = ops::CeilAlign(static_cast<uint32_t>(this->tilingData_->wInFactor), this->ubAlignNum_);
    uint64_t vfLenI32 = AAP_V_REG_SIZE / sizeof(int32_t);
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wOut), vfLenI32) * sizeof(int32_t);
    uint64_t transRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->hiFactor) * wInFactorAlign_,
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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CopyInputBatch(int64_t ncIdx, int64_t ncNum,
                                                                                      int64_t hiStart, int64_t hiBatch,
                                                                                      int64_t wiBase, int64_t wiLen,
                                                                                      uint32_t wChunkAlign)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();

    int64_t gmOffset = ncIdx * this->tilingData_->ncFactor * this->inHW_ + hiStart * this->tilingData_->wIn + wiBase;

    uint32_t rightPad = wChunkAlign - static_cast<uint32_t>(wiLen);
    DataCopyExtParams paramsIn = {static_cast<uint16_t>(hiBatch), static_cast<uint32_t>(wiLen * sizeof(T)),
                                  static_cast<uint32_t>((this->tilingData_->wIn - wiLen) * sizeof(T)),
                                  static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {static_cast<bool>(rightPad > 0), 0, static_cast<uint8_t>(rightPad), 0};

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

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::TransInputBatch(int64_t hiBatch,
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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::AccumulateWChunk(int64_t rowOffset,
                                                                                        int64_t hoLocal, int64_t wiBase,
                                                                                        int64_t wiLen)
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
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::WReduceAndScatterChunk(
    int64_t rowOffset, int64_t hoStart, int64_t hoCount, int64_t wiBase, int64_t wiLen)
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
    int32_t chunkStart = static_cast<int32_t>(wiBase);
    int32_t chunkEnd = static_cast<int32_t>(wiBase + wiLen);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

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

            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < cnt; k++) {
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
                for (uint16_t k = 0; k < cnt; k++) {
                    uint32_t inputOffsetC = baseOffset + static_cast<uint32_t>(k) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffsetC);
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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::AccumulateWUpsampleChunk(int64_t rowOffset,
                                                                                                int64_t hoLocal,
                                                                                                int64_t wiBase,
                                                                                                int64_t wiLen)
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
    uint16_t chunkWiNum = static_cast<uint16_t>(wiLen);
    int32_t wiBaseI32 = static_cast<int32_t>(wiBase);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t localWi = 0; localWi < chunkWiNum; localWi++) {
            int32_t globalWi = wiBaseI32 + static_cast<int32_t>(localWi);
            uint32_t inputOffset = (rowBase + static_cast<uint32_t>(localWi)) * this->vlNum_;
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);

            uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[globalWi]);
            uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[globalWi]);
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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::ProcessOneBlock(const BlockParam& blockPara,
                                                                                       bool reuseInput)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hoNum = blockPara.hoNum;
    int64_t hOut = this->tilingData_->hOut;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wInTile = this->tilingData_->wInFactor;
    bool singleChunk = (wInTile >= wIn);

    this->ClearOutBuf();

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;
    if (reuseInput || this->tilingData_->hiFactor >= hIn) {
        hiMin = 0;
        hiMax = hIn;
    }

    int64_t hoCursor = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = (hiBase + this->tilingData_->hiFactor > hiMax) ? (hiMax - hiBase) :
                                                                           this->tilingData_->hiFactor;
        int64_t hoCursorSaved = hoCursor;

        for (int64_t wiBase = 0; wiBase < wIn; wiBase += wInTile) {
            int64_t wiLen = (wiBase + wInTile > wIn) ? (wIn - wiBase) : wInTile;
            uint32_t wChunkAlign = ops::CeilAlign(static_cast<uint32_t>(wiLen), this->ubAlignNum_);

            hoCursor = hoCursorSaved;

            CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch, wiBase, wiLen, wChunkAlign);
            TransInputBatch(hiBatch, wChunkAlign);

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
                if (hoScatterCount > 1) {
                    if (isWUpsample_) {
                        int64_t hoG0 = hoGlobalStart + hoScatterStart;
                        int64_t kH0 = ((hoG0 + 1) * hIn + hOut - 1) / hOut - (hoG0 * hIn) / hOut;
                        if (kH0 == 1 && singleChunk) {
                            AccumulateWUpsampleChunk(hiOff * wChunkAlign, hoScatterStart, wiBase, wiLen);
                            for (int64_t j = 1; j < hoScatterCount; j++) {
                                CopyOutBufRow(hoScatterStart, hoScatterStart + j);
                            }
                        } else {
                            for (int64_t j = 0; j < hoScatterCount; j++) {
                                AccumulateWUpsampleChunk(hiOff * wChunkAlign, hoScatterStart + j, wiBase, wiLen);
                            }
                        }
                    } else {
                        WReduceAndScatterChunk(hiOff * wChunkAlign, hoScatterStart, hoScatterCount, wiBase, wiLen);
                    }
                } else if (hoScatterCount == 1) {
                    if (isWUpsample_) {
                        AccumulateWUpsampleChunk(hiOff * wChunkAlign, hoScatterStart, wiBase, wiLen);
                    } else {
                        AccumulateWChunk(hiOff * wChunkAlign, hoScatterStart, wiBase, wiLen);
                    }
                }
            }
        }
    }

    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t kernelH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - (hoGlobal * hIn) / hOut;
        this->CalAvgOneHo(kernelH, hoLocal);
    }

    if constexpr (IsSameType<T, float>::value) {
        this->TransOut(hoNum);
        this->CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
    } else {
        EarlyCastTransOut(hoNum);
        EarlyCastCopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    this->CalWKernelInfo();
    if (isWUpsample_) {
        CalWiToWoInfo();
    }
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    bool canCacheInput = (this->tilingData_->hiFactor >= this->tilingData_->hIn);
    int64_t prevNcIdx = -1;

    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        BlockParam blockPara;
        this->CalBlockPara(curIdx, blockPara);
        bool reuseInput = canCacheInput && (blockPara.ncIdx == prevNcIdx);
        prevNcIdx = blockPara.ncIdx;
        ProcessOneBlock(blockPara, reuseInput);
    }
}

} // namespace AdaptivePool2dUpsampleHNamespace
#endif // ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_H_
