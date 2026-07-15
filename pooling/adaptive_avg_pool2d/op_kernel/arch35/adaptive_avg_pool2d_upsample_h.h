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
    __aicore__ inline void WReduceOneRow(int64_t rowOffset);
    __aicore__ inline void ScatterSumToHo(int64_t hoLocal);
    __aicore__ inline void WReduceAndScatter(int64_t rowOffset, int64_t hoStart, int64_t hoCount);
    __aicore__ inline void CopyOutPerHo(int64_t ncIdx, int64_t ncNum, int64_t hoGlobalStart, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (!this->InitCommon(x, y)) {
        return;
    }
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
    this->pipe_->InitBuffer(this->resQue2_, 1, this->tilingData_->resQue2Size);
    this->pipe_->InitBuffer(this->transBuf_, transBufSize);
    this->pipe_->InitBuffer(this->outBuf_, outBufSize);
    this->pipe_->InitBuffer(this->wStartBuf_, wBufSize);
    this->pipe_->InitBuffer(this->wKerSizeBuf_, wBufSize);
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
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::ProcessOneBlock(const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hoNum = blockPara.hoNum;
    int64_t hOut = this->tilingData_->hOut;

    this->ClearOutBuf();

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;

    int64_t hoCursor = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = (hiBase + this->tilingData_->hiFactor > hiMax) ? (hiMax - hiBase) :
                                                                           this->tilingData_->hiFactor;
        this->CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);

        this->TransInputBatch(hiBatch);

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
                WReduceAndScatter(hiOff * this->wInAlign_, hoScatterStart, hoScatterCount);
            } else if (hoScatterCount == 1) {
                AccumulateW(hiOff * this->wInAlign_, hoScatterStart);
            }
        }
    }

    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t kernelH = ((hoGlobal + 1) * hIn + hOut - 1) / hOut - (hoGlobal * hIn) / hOut;
        this->CalAvgOneHo(kernelH, hoLocal);
    }

    CopyOutPerHo(ncIdx, ncNum, hoGlobalStart, hoNum);
}

// Per-ho TransOut + CopyOut: transpose and copy one ho row at a time,
// allowing resQue1/resQue2 to be just 1 row instead of hoFactor rows.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dUpsampleH<T, ID_T, NC_FACTOR>::CopyOutPerHo(int64_t ncIdx, int64_t ncNum,
                                                                                    int64_t hoGlobalStart,
                                                                                    int64_t hoNum)
{
    uint64_t resRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->wOutAlign_),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(this->tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = resRowAlign * sizeof(T);
    loopModeParams.loop1DstStride = this->outHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop2DstStride = 0;

    if constexpr (IsSameType<T, float>::value) {
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
            uint32_t srcOff = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
            LocalTensor<float> srcLocal = this->outBuf_.template Get<float>();
            LocalTensor<float> dstLocal = this->resQue1_.template AllocTensor<float>();
            this->template TransposeB32<float>(dstLocal, srcLocal[srcOff], resRowAlign, this->vlNum_);
            this->resQue1_.EnQue(dstLocal);

            LocalTensor<float> resOut = this->resQue1_.template DeQue<float>();
            int64_t yOff = ncBase * this->outHW_ + (hoGlobalStart + hoLocal) * this->tilingData_->wOut;
            DataCopyPad(this->yGm_[yOff], resOut, valueParams);
            this->resQue1_.FreeTensor(resOut);
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else {
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
            uint32_t srcOff = static_cast<uint32_t>(hoLocal) * this->wOutAlign_ * this->vlNum_;
            LocalTensor<float> srcLocal = this->outBuf_.template Get<float>();
            LocalTensor<float> dstLocal = this->resQue1_.template AllocTensor<float>();
            this->template TransposeB32<float>(dstLocal, srcLocal[srcOff], resRowAlign, this->vlNum_);
            this->resQue1_.EnQue(dstLocal);

            LocalTensor<float> resOut = this->resQue1_.template DeQue<float>();
            LocalTensor<T> castOut = this->resQue2_.template AllocTensor<T>();
            if constexpr (IsSameType<T, half>::value) {
                Cast(castOut, resOut, RoundMode::CAST_NONE, ncNum * resRowAlign);
            } else {
                Cast(castOut, resOut, RoundMode::CAST_RINT, ncNum * resRowAlign);
            }
            this->resQue2_.EnQue(castOut);
            castOut = this->resQue2_.template DeQue<T>();
            int64_t yOff = ncBase * this->outHW_ + (hoGlobalStart + hoLocal) * this->tilingData_->wOut;
            DataCopyPad(this->yGm_[yOff], castOut, valueParams);
            this->resQue2_.FreeTensor(castOut);
            this->resQue1_.FreeTensor(resOut);
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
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
