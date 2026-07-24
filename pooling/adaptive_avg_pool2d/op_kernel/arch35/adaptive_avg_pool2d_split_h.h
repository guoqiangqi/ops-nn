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
 * \file adaptive_avg_pool2d_split_h.h
 * \brief SplitH template: optimized for wOut>wIn (W upsampling) + hOut<=hIn with
 *        large H kernel (H downsampling). Ho-outer loop: each Ho window's covered
 *        input rows are reduced in-register and written back to outBuf only once
 *        (or once per straddled hiBatch), cutting outBuf read-modify-write from
 *        O(hIn) down to O(hIn/hiFactor). Reuses CopyIn/Transpose/W-kernel
 *        machinery; only the accumulation loop structure differs.
 *
 *        Shadows base class TransOut/CopyOut/CalAvgOneHo with compact wOut stride
 *        (no wOutAlign_ padding), enabling single-block CopyOut per nc.
 */

#ifndef ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
#define ADAPTIVE_AVG_POOL2D_SPLIT_H_H_

#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dSplitHNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;
using namespace AdaptiveAvgPool2dPoolingBaseNs;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dSplitH
    : protected AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitHTilingData> {
    using Base = AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitHTilingData>;

public:
    __aicore__ inline AdaptiveAvgPool2dSplitH(const AdaptivePool2dSplitHTilingData* tilingData, TPipe* pipe)
        : Base(tilingData, pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void AccumulateRowsToHo(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows2(int64_t hoLocal, int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows3(int64_t hoLocal, int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows2Kw2(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                      int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows2Kw3(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                      int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows3Kw2(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                      int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows3Kw3(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                      int64_t rowLoStart, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoRows2Delta1Segment(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                                int64_t rowLoStart, bool isFirst, bool tailKw3);
    __aicore__ inline void AccumulateRowsToHoRows3Delta1Segment(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                                int64_t rowLoStart, bool isFirst, bool tailKw3);
    __aicore__ inline void AccumulateExtraColRows2(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                   int64_t rowLoStart);
    __aicore__ inline void AccumulateExtraColRows3(int64_t hoLocal, uint16_t woStart, uint16_t woEnd,
                                                   int64_t rowLoStart);
    __aicore__ inline void AccumulateRowsToHoWUpsample(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd);
    __aicore__ inline void AccumulateRowsToHoWUpsampleKW1(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd,
                                                          bool isFirst);
    __aicore__ inline void CalAvgOneHoKW1(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void CalAvgOneHoSegmented(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void CalWiToWoInfo();
    __aicore__ inline void TransOut(int64_t hoNum);
    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);
    __aicore__ inline void ProcessBlocksHIn1KW1();
    __aicore__ inline void ScatterTransposeSlim(int64_t hoNum);

    // wi→wo reverse mapping buffers for W-upsampling
    TBuf<QuePosition::VECCALC> wiWoStartBuf_;
    TBuf<QuePosition::VECCALC> wiWoCountBuf_;
    TBuf<QuePosition::VECCALC> extraWoIdxBuf_;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (!this->InitCommon(x, y)) {
        return;
    }
    uint64_t dataBlock = AAP_UB_BLOCK_SIZE;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wOut = this->tilingData_->wOut;
    int64_t hOut = this->tilingData_->hOut;
    bool isSlim = (this->tilingData_->hIn == 1) && (wOut > wIn) && (wOut % wIn == 0) &&
                  (this->tilingData_->hoFactor >= hOut);

    if (isSlim) {
        this->pipe_->InitBuffer(this->inputQue_, 1, this->tilingData_->inputQueSize);
        this->pipe_->InitBuffer(this->resQue1_, 1, this->tilingData_->resQue1Size);
        this->pipe_->InitBuffer(this->resQue2_, 1, this->tilingData_->resQue2Size);
        uint64_t transRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->hiFactor) * this->wInAlign_,
                                                static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
        uint64_t transBufSize = transRowAlign * this->vlNum_ * sizeof(T);
        this->pipe_->InitBuffer(this->transBuf_, transBufSize);
    } else if (wOut <= wIn) {
        // W↓: compact wOut layout + resQue sized for T (early Cast in TransOut). No sumBuf.
        uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(wOut) * sizeof(int32_t), dataBlock);
        uint64_t transRowAlign = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->hiFactor) * this->wInAlign_,
                                                static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
        uint64_t transBufSize = transRowAlign * this->vlNum_ * sizeof(T);
        uint64_t outRowAlign = ops::CeilAlign(
            static_cast<uint64_t>(this->tilingData_->hoFactor) * static_cast<uint64_t>(wOut),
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
    } else {
        uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(wOut) * sizeof(int32_t), dataBlock);
        this->InitBuffers(wBufSize, this->wInAlign_);
    }

    uint64_t wiBufSize = ops::CeilAlign(static_cast<uint64_t>(wIn) * sizeof(int32_t), dataBlock);
    uint64_t extraWoIdxBufSize = ops::CeilAlign(static_cast<uint64_t>(wOut) * sizeof(int32_t), dataBlock);
    if (wOut > wIn) {
        this->pipe_->InitBuffer(wiWoStartBuf_, wiBufSize);
        this->pipe_->InitBuffer(wiWoCountBuf_, wiBufSize);
    }
    if (wOut <= wIn) {
        this->pipe_->InitBuffer(extraWoIdxBuf_, extraWoIdxBufSize);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalWiToWoInfo()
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
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoWUpsample(int64_t hoLocal,
                                                                                                int64_t rowLoStart,
                                                                                                int64_t rowLoEnd)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.template Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t wiNum = static_cast<uint16_t>(this->tilingData_->wIn);
    uint16_t rStart = static_cast<uint16_t>(rowLoStart);
    uint16_t rEnd = static_cast<uint16_t>(rowLoEnd);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wi = 0; wi < wiNum; wi++) {
            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t r = rStart; r < rEnd; r++) {
                uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                 this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }

            uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
            uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
            for (uint16_t j = 0; j < woCount; j++) {
                uint32_t wo = woStart + static_cast<uint32_t>(j);
                uint32_t sumOffset = outBase + wo * this->vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t r = rStart; r < rEnd; r++) {
                    uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                         this->vlNum_ +
                                     vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t j = 0; j < woCount; j++) {
                    uint32_t wo = woStart + static_cast<uint32_t>(j);
                    uint32_t sumOffset = outBase + wo * this->vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows2(int64_t hoLocal,
                                                                                            int64_t rowLoStart,
                                                                                            bool isFirst)
{
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    uint16_t segStart = 0;
    while (segStart < woNum) {
        uint16_t segEnd = segStart + 1;
        while (segEnd < woNum && static_cast<uint32_t>(wStartAddr[segEnd]) == static_cast<uint32_t>(wStartAddr[segEnd - 1]) + 1) {
            segEnd++;
        }
        bool tailKw3 = static_cast<uint16_t>(wKerSizeAddr[segEnd - 1]) == 3;
        if ((segEnd - segStart) >= 2) {
            AccumulateRowsToHoRows2Delta1Segment(hoLocal, segStart, segEnd, rowLoStart, isFirst, tailKw3);
        } else if (tailKw3) {
            AccumulateRowsToHoRows2Kw3(hoLocal, segStart, segEnd, rowLoStart, isFirst);
        } else {
            AccumulateRowsToHoRows2Kw2(hoLocal, segStart, segEnd, rowLoStart, isFirst);
        }
        segStart = segEnd;
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows3(int64_t hoLocal,
                                                                                            int64_t rowLoStart,
                                                                                            bool isFirst)
{
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);

    uint16_t segStart = 0;
    while (segStart < woNum) {
        uint16_t segEnd = segStart + 1;
        while (segEnd < woNum && static_cast<uint32_t>(wStartAddr[segEnd]) == static_cast<uint32_t>(wStartAddr[segEnd - 1]) + 1) {
            segEnd++;
        }
        bool tailKw3 = static_cast<uint16_t>(wKerSizeAddr[segEnd - 1]) == 3;
        if ((segEnd - segStart) >= 2) {
            AccumulateRowsToHoRows3Delta1Segment(hoLocal, segStart, segEnd, rowLoStart, isFirst, tailKw3);
        } else if (tailKw3) {
            AccumulateRowsToHoRows3Kw3(hoLocal, segStart, segEnd, rowLoStart, isFirst);
        } else {
            AccumulateRowsToHoRows3Kw2(hoLocal, segStart, segEnd, rowLoStart, isFirst);
        }
        segStart = segEnd;
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows2Delta1Segment(
    int64_t hoLocal, uint16_t woStart, uint16_t woEnd, int64_t rowLoStart, bool isFirst, bool tailKw3)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> carry0Reg;
            MicroAPI::RegTensor<float> carry1Reg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            uint32_t wStart0 = static_cast<uint32_t>(wStartAddr[woStart]);
            uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart0) * this->vlNum_;
            uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart0) * this->vlNum_;
            ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0 + this->vlNum_);
            MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1 + this->vlNum_);
            MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
            MicroAPI::DataCopy(outAddr + (outBase + static_cast<uint32_t>(woStart) * this->vlNum_), sumReg, preg);

            for (uint16_t wo = woStart + 1; wo < woEnd; wo++) {
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                sumReg = carry0Reg;
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 1) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 1) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                if (tailKw3 && wo + 1 == woEnd) {
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                wStart0 = static_cast<uint32_t>(wStartAddr[woStart]);
                rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart0) * this->vlNum_ + vfLenFp32;
                rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart0) * this->vlNum_ + vfLenFp32;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                MicroAPI::DataCopy(outAddr + (outBase + static_cast<uint32_t>(woStart) * this->vlNum_) + vfLenFp32, sumReg, preg);

                for (uint16_t wo = woStart + 1; wo < woEnd; wo++) {
                    uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_ + vfLenFp32;
                    sumReg = carry0Reg;
                    uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                    rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 1) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                    MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                    rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 1) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                    if (tailKw3 && wo + 1 == woEnd) {
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> carry0Reg;
            MicroAPI::RegTensor<float> carry1Reg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                if (tailKw3 && wo + 1 == woEnd) {
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    if (tailKw3 && wo + 1 == woEnd) {
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows3Delta1Segment(
    int64_t hoLocal, uint16_t woStart, uint16_t woEnd, int64_t rowLoStart, bool isFirst, bool tailKw3)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);
    uint16_t r2 = static_cast<uint16_t>(rowLoStart + 2);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> carry0Reg;
            MicroAPI::RegTensor<float> carry1Reg;
            MicroAPI::RegTensor<float> carry2Reg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            uint32_t wStart0 = static_cast<uint32_t>(wStartAddr[woStart]);
            uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart0) * this->vlNum_;
            uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart0) * this->vlNum_;
            uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart0) * this->vlNum_;
            ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0 + this->vlNum_);
            MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1 + this->vlNum_);
            MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, carry2Reg, preg, rowBase2 + this->vlNum_);
            MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
            MicroAPI::DataCopy(outAddr + (outBase + static_cast<uint32_t>(woStart) * this->vlNum_), sumReg, preg);

            for (uint16_t wo = woStart + 1; wo < woEnd; wo++) {
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                sumReg = carry0Reg;
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 1) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 1) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
                rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart + 1) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry2Reg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
                if (tailKw3 && wo + 1 == woEnd) {
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                wStart0 = static_cast<uint32_t>(wStartAddr[woStart]);
                rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart0) * this->vlNum_ + vfLenFp32;
                rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart0) * this->vlNum_ + vfLenFp32;
                rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart0) * this->vlNum_ + vfLenFp32;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, carry2Reg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
                MicroAPI::DataCopy(outAddr + (outBase + static_cast<uint32_t>(woStart) * this->vlNum_) + vfLenFp32, sumReg, preg);

                for (uint16_t wo = woStart + 1; wo < woEnd; wo++) {
                    uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_ + vfLenFp32;
                    sumReg = carry0Reg;
                    uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                    rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 1) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, carry0Reg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, carry0Reg, preg);
                    MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                    rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 1) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, carry1Reg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, carry1Reg, preg);
                    MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
                    rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart + 1) * this->vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, carry2Reg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, carry2Reg, preg);
                    if (tailKw3 && wo + 1 == woEnd) {
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                if (tailKw3 && wo + 1 == woEnd) {
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    rowBase2 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    if (tailKw3 && wo + 1 == woEnd) {
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows2Kw2(int64_t hoLocal,
                                                                                               uint16_t woStart,
                                                                                               uint16_t woEnd,
                                                                                               int64_t rowLoStart,
                                                                                               bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows2Kw3(int64_t hoLocal,
                                                                                               uint16_t woStart,
                                                                                               uint16_t woEnd,
                                                                                               int64_t rowLoStart,
                                                                                               bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows3Kw2(int64_t hoLocal,
                                                                                               uint16_t woStart,
                                                                                               uint16_t woEnd,
                                                                                               int64_t rowLoStart,
                                                                                               bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);
    uint16_t r2 = static_cast<uint16_t>(rowLoStart + 2);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    rowBase2 += vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    rowBase2 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoRows3Kw3(int64_t hoLocal,
                                                                                               uint16_t woStart,
                                                                                               uint16_t woEnd,
                                                                                               int64_t rowLoStart,
                                                                                               bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);
    uint16_t r2 = static_cast<uint16_t>(rowLoStart + 2);

    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    rowBase2 += vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, rowBase0);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = woStart; wo < woEnd; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
                uint32_t rowBase0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart) * this->vlNum_;
                uint32_t rowBase2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    rowBase0 += vfLenFp32;
                    rowBase1 += vfLenFp32;
                    rowBase2 += vfLenFp32;
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase0 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase1 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, rowBase2 + 2 * this->vlNum_);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

// Pass-2 helper: add 3rd column (col2) contribution for kW>2 wo positions.
// Always update mode: read outBuf partial sum, add col2 for 2 rows, write back.
// Scans [woStart, woEnd), skips kW<=2 positions via pre-built index list,
// then processes all kW>2 positions in a single VF entry.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateExtraColRows2(int64_t hoLocal,
                                                                                            uint16_t woStart,
                                                                                            uint16_t woEnd,
                                                                                            int64_t rowLoStart)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    LocalTensor<int32_t> extraWoIdxLocal = extraWoIdxBuf_.template Get<int32_t>();
    __ubuf__ int32_t* extraWoIdxAddr = (__ubuf__ int32_t*)extraWoIdxLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);

    // Pre-build list of kW>2 indices (scalar, outside VF)
    uint16_t extraCount = 0;
    for (uint16_t wo = woStart; wo < woEnd; wo++) {
        if (static_cast<uint16_t>(wKerSizeAddr[wo]) > 2) {
            extraWoIdxAddr[extraCount++] = static_cast<int32_t>(wo);
        }
    }
    if (extraCount == 0) {
        return;
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < extraCount; i++) {
            uint16_t wo = static_cast<uint16_t>(extraWoIdxAddr[i]);
            uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
            uint32_t col2Off0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 2) * this->vlNum_;
            uint32_t col2Off1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 2) * this->vlNum_;

            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off0);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off1);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off0 + vfLenFp32);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off1 + vfLenFp32);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateExtraColRows3(int64_t hoLocal,
                                                                                            uint16_t woStart,
                                                                                            uint16_t woEnd,
                                                                                            int64_t rowLoStart)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    LocalTensor<int32_t> extraWoIdxLocal = extraWoIdxBuf_.template Get<int32_t>();
    __ubuf__ int32_t* extraWoIdxAddr = (__ubuf__ int32_t*)extraWoIdxLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t r0 = static_cast<uint16_t>(rowLoStart);
    uint16_t r1 = static_cast<uint16_t>(rowLoStart + 1);
    uint16_t r2 = static_cast<uint16_t>(rowLoStart + 2);

    // Pre-build list of kW>2 indices (scalar, outside VF)
    uint16_t extraCount = 0;
    for (uint16_t wo = woStart; wo < woEnd; wo++) {
        if (static_cast<uint16_t>(wKerSizeAddr[wo]) > 2) {
            extraWoIdxAddr[extraCount++] = static_cast<int32_t>(wo);
        }
    }
    if (extraCount == 0) {
        return;
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < extraCount; i++) {
            uint16_t wo = static_cast<uint16_t>(extraWoIdxAddr[i]);
            uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;
            uint32_t col2Off0 = (static_cast<uint32_t>(r0) * this->wInAlign_ + wStart + 2) * this->vlNum_;
            uint32_t col2Off1 = (static_cast<uint32_t>(r1) * this->wInAlign_ + wStart + 2) * this->vlNum_;
            uint32_t col2Off2 = (static_cast<uint32_t>(r2) * this->wInAlign_ + wStart + 2) * this->vlNum_;

            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off0);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off1);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off2);
            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off0 + vfLenFp32);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off1 + vfLenFp32);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, col2Off2 + vfLenFp32);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHo(int64_t hoLocal,
                                                                                       int64_t rowLoStart,
                                                                                       int64_t rowLoEnd, bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wStartLocal = this->wStartBuf_.template Get<int32_t>();
    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    uint16_t rStart = static_cast<uint16_t>(rowLoStart);
    uint16_t rEnd = static_cast<uint16_t>(rowLoEnd);

    // isFirst is loop-invariant across the whole VEC_SCOPE, so hoist it out and
    // emit two branch-free straight-line paths: keeping the if inside __VEC_SCOPE__
    // breaks the software-pipeline scheduling of the vector loop.
    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = 0; wo < woNum; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

                uint32_t firstRowBase = (static_cast<uint32_t>(rStart) * this->wInAlign_ + wStart) * this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, firstRowBase);
                for (uint16_t k = 1; k < kernelW; k++) {
                    uint32_t inOff = firstRowBase + static_cast<uint32_t>(k) * this->vlNum_;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t r = rStart + 1; r < rEnd; r++) {
                    uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_;
                    for (uint16_t k = 0; k < kernelW; k++) {
                        uint32_t inOff = rowBase + static_cast<uint32_t>(k) * this->vlNum_;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    firstRowBase = (static_cast<uint32_t>(rStart) * this->wInAlign_ + wStart) * this->vlNum_ +
                                   vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, firstRowBase);
                    for (uint16_t k = 1; k < kernelW; k++) {
                        uint32_t inOff = firstRowBase + static_cast<uint32_t>(k) * this->vlNum_;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    for (uint16_t r = rStart + 1; r < rEnd; r++) {
                        uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_ +
                                           vfLenFp32;
                        for (uint16_t k = 0; k < kernelW; k++) {
                            uint32_t inOff = rowBase + static_cast<uint32_t>(k) * this->vlNum_;
                            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        }
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wo = 0; wo < woNum; wo++) {
                uint32_t wStart = static_cast<uint32_t>(wStartAddr[wo]);
                uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * this->vlNum_;

                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                for (uint16_t r = rStart; r < rEnd; r++) {
                    uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_;
                    for (uint16_t k = 0; k < kernelW; k++) {
                        uint32_t inOff = rowBase + static_cast<uint32_t>(k) * this->vlNum_;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    for (uint16_t r = rStart; r < rEnd; r++) {
                        uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_ +
                                           vfLenFp32;
                        for (uint16_t k = 0; k < kernelW; k++) {
                            uint32_t inOff = rowBase + static_cast<uint32_t>(k) * this->vlNum_;
                            ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                            MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                        }
                    }
                    MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
                }
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::TransOut(int64_t hoNum)
{
    int64_t rowNum = hoNum * static_cast<int64_t>(this->tilingData_->wOut);
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), AAP_TRANS_ADDR_LEN);

    LocalTensor<float> srcLocal = this->outBuf_.template Get<float>();
    if constexpr (IsSameType<T, float>::value) {
        LocalTensor<float> dstLocal = this->resQue1_.template AllocTensor<float>();
        this->template TransposeB32<float>(dstLocal, srcLocal, rowNumAlign, this->vlNum_);
        this->resQue1_.EnQue(dstLocal);
    } else {
        // bf16/fp16: cast fp32->T before transpose, then use B16 transpose so the
        // low-bitwidth data is moved. Numerically bit-equivalent to casting after
        // TransposeB32 (same per-element rounding, relocated ahead of transpose).
        // W↓ aliases the cast buffer onto inputQue (resQue2Size==0 flags the alias): by
        // now the whole hiBatch loop has finished and inputQue is freed, so it can be
        // borrowed, saving UB. Other paths (W↑) keep their own resQue2.
        bool reuseInputQue = (this->tilingData_->resQue2Size == 0);
        LocalTensor<T> castLocal = reuseInputQue ? this->inputQue_.template AllocTensor<T>() :
                                                   this->resQue2_.template AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castLocal, srcLocal, RoundMode::CAST_NONE, rowNumAlign * this->vlNum_);
        } else {
            Cast(castLocal, srcLocal, RoundMode::CAST_RINT, rowNumAlign * this->vlNum_);
        }
        LocalTensor<T> resLocal = this->resQue1_.template AllocTensor<T>();
        this->TransposeB16(resLocal, castLocal, rowNumAlign, this->vlNum_);
        this->resQue1_.EnQue(resLocal);
        if (reuseInputQue) {
            this->inputQue_.FreeTensor(castLocal);
        } else {
            this->resQue2_.FreeTensor(castLocal);
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CopyOut(int64_t ncIdx, int64_t ncNum,
                                                                            int64_t hoGlobal, int64_t hoNum)
{
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(hoNum) * static_cast<uint64_t>(this->tilingData_->wOut),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * this->tilingData_->ncFactor;

    LocalTensor<T> resOutLocal = this->resQue1_.template DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(hoNum * this->tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = rowNumAlign * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = this->outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    int64_t yOff = ncBase * this->outHW_ + hoGlobal * this->tilingData_->wOut;
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(this->yGm_[yOff], resOutLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    this->resQue1_.FreeTensor(resOutLocal);
}

// kW=1 fast path: when wOut%wIn==0, each wo receives exactly one wi's contribution.
// Skips ClearOutBuf; isFirst=true stores directly, isFirst=false does load+add+store.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoWUpsampleKW1(int64_t hoLocal,
                                                                                                   int64_t rowLoStart,
                                                                                                   int64_t rowLoEnd,
                                                                                                   bool isFirst)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.template Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t wiNum = static_cast<uint16_t>(this->tilingData_->wIn);
    uint16_t rStart = static_cast<uint16_t>(rowLoStart);
    uint16_t rEnd = static_cast<uint16_t>(rowLoEnd);

    // isFirst is loop-invariant across the whole VEC_SCOPE; hoist it out into two
    // branch-free straight-line paths so the vector loop's software pipeline is
    // not broken by an in-scope branch. The W-reduce part is identical in both
    // paths; only the scatter (store vs load+add+store) differs.
    if (isFirst) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wi = 0; wi < wiNum; wi++) {
                uint32_t inOff0 = (static_cast<uint32_t>(rStart) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                  this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, inOff0);
                for (uint16_t r = rStart + 1; r < rEnd; r++) {
                    uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                     this->vlNum_;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }

                uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
                uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
                for (uint16_t j = 0; j < woCount; j++) {
                    uint32_t wo = woStart + static_cast<uint32_t>(j);
                    uint32_t sumOffset = outBase + wo * this->vlNum_;
                    MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
                }

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    inOff0 = (static_cast<uint32_t>(rStart) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                 this->vlNum_ +
                             vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, inOff0);
                    for (uint16_t r = rStart + 1; r < rEnd; r++) {
                        uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                             this->vlNum_ +
                                         vfLenFp32;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    for (uint16_t j = 0; j < woCount; j++) {
                        uint32_t wo = woStart + static_cast<uint32_t>(j);
                        uint32_t sumOffset = outBase + wo * this->vlNum_ + vfLenFp32;
                        MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);
                    }
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> outReg;
            MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            for (uint16_t wi = 0; wi < wiNum; wi++) {
                uint32_t inOff0 = (static_cast<uint32_t>(rStart) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                  this->vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, inOff0);
                for (uint16_t r = rStart + 1; r < rEnd; r++) {
                    uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                     this->vlNum_;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }

                uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
                uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
                for (uint16_t j = 0; j < woCount; j++) {
                    uint32_t wo = woStart + static_cast<uint32_t>(j);
                    uint32_t sumOffset = outBase + wo * this->vlNum_;
                    MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
                }

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    inOff0 = (static_cast<uint32_t>(rStart) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                 this->vlNum_ +
                             vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, sumReg, preg, inOff0);
                    for (uint16_t r = rStart + 1; r < rEnd; r++) {
                        uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) *
                                             this->vlNum_ +
                                         vfLenFp32;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                    for (uint16_t j = 0; j < woCount; j++) {
                        uint32_t wo = woStart + static_cast<uint32_t>(j);
                        uint32_t sumOffset = outBase + wo * this->vlNum_ + vfLenFp32;
                        MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                        MicroAPI::Add(outReg, outReg, sumReg, preg);
                        MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
                    }
                }
            }
        }
    }
}

// kW=1: all wo have same divisor (kH only), hoist Duplicate+Cast out of wo loop.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalAvgOneHoKW1(int64_t kernelH, int64_t hoLocal)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBaseOffset = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) *
                             this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t kh = static_cast<int32_t>(kernelH);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> avgReg;
        MicroAPI::RegTensor<int32_t> divisorReg;
        MicroAPI::RegTensor<float> divisorCastReg;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        MicroAPI::Duplicate(divisorReg, kh);
        MicroAPI::Cast<float, int32_t, aapCastTraitI32F32>(divisorCastReg, divisorReg, calMask);

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t offset = outBaseOffset + static_cast<uint32_t>(wo) * this->vlNum_;
            MicroAPI::DataCopy(sumReg, outAddr + offset);
            MicroAPI::Div(avgReg, sumReg, divisorCastReg, calMask);
            MicroAPI::DataCopy(outAddr + offset, avgReg, calMask);

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + offset + vfLenFp32);
                MicroAPI::Div(avgReg, sumReg, divisorCastReg, calMask);
                MicroAPI::DataCopy(outAddr + offset + vfLenFp32, avgReg, calMask);
            }
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalAvgOneHoSegmented(int64_t kernelH,
                                                                                         int64_t hoLocal)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBaseOffset = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) *
                             this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t kh = static_cast<int32_t>(kernelH);

    uint16_t wo = 0;
    while (wo < woNum) {
        int32_t curKw = wKerSizeAddr[wo];
        uint16_t segEnd = wo + 1;
        while (segEnd < woNum && wKerSizeAddr[segEnd] == curKw) {
            segEnd++;
        }
        int32_t totalKer = kh * curKw;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> avgReg;
            MicroAPI::RegTensor<int32_t> divisorReg;
            MicroAPI::RegTensor<float> divisorCastReg;
            MicroAPI::MaskReg calMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate(divisorReg, totalKer);
            MicroAPI::Cast<float, int32_t, aapCastTraitI32F32>(divisorCastReg, divisorReg, calMask);

            for (uint16_t curWo = wo; curWo < segEnd; curWo++) {
                uint32_t offset = outBaseOffset + static_cast<uint32_t>(curWo) * this->vlNum_;
                MicroAPI::DataCopy(sumReg, outAddr + offset);
                MicroAPI::Div(avgReg, sumReg, divisorCastReg, calMask);
                MicroAPI::DataCopy(outAddr + offset, avgReg, calMask);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::DataCopy(sumReg, outAddr + offset + vfLenFp32);
                    MicroAPI::Div(avgReg, sumReg, divisorCastReg, calMask);
                    MicroAPI::DataCopy(outAddr + offset + vfLenFp32, avgReg, calMask);
                }
            }
        }
        wo = segEnd;
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ProcessOneBlock(const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hOut = this->tilingData_->hOut;
    int64_t wIn = this->tilingData_->wIn;
    int64_t wOut = this->tilingData_->wOut;

    bool isKW1 = (wOut > wIn) && (wOut % wIn == 0);
    bool isWDown = (wOut <= wIn);

    if (!isKW1 && !isWDown) {
        this->ClearOutBuf();
    }

    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = this->tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }
        this->CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
        this->TransInputBatch(hiBatch);

        int64_t batchLo = hiBase;
        int64_t batchHi = hiBase + hiBatch;

        int64_t hoScan = (batchLo * hOut) / hIn;
        if (hoScan < hoGlobalStart) {
            hoScan = hoGlobalStart;
        }
        for (int64_t hoGlobal = hoScan; hoGlobal < hoGlobalStart + hoNum; hoGlobal++) {
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
            if (hEnd <= batchLo) {
                continue;
            }
            if (hStart >= batchHi) {
                break;
            }
            int64_t ovLo = hStart > batchLo ? hStart : batchLo;
            int64_t ovHi = hEnd < batchHi ? hEnd : batchHi;
            int64_t rowLoStart = ovLo - batchLo;
            int64_t rowLoEnd = ovHi - batchLo;
            int64_t rowCount = rowLoEnd - rowLoStart;
            bool isFirst = (hStart >= batchLo);
            if (isKW1) {
                AccumulateRowsToHoWUpsampleKW1(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd, isFirst);
            } else if (wOut > wIn) {
                AccumulateRowsToHoWUpsample(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd);
            } else if (rowCount == 2) {
                AccumulateRowsToHoRows2(hoGlobal - hoGlobalStart, rowLoStart, isFirst);
            } else if (rowCount == 3) {
                AccumulateRowsToHoRows3(hoGlobal - hoGlobalStart, rowLoStart, isFirst);
            } else {
                AccumulateRowsToHo(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd, isFirst);
            }
        }
    }

    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
        int64_t kernelH = hEnd - hStart;
        if (isKW1 && kernelH == 1) {
            continue;
        }
        if (isKW1) {
            CalAvgOneHoKW1(kernelH, hoLocal);
        } else {
            this->CalAvgOneHo(kernelH, hoLocal, static_cast<uint32_t>(wOut));
        }
    }

    TransOut(hoNum);
    CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ScatterTransposeSlim(int64_t hoNum)
{
    LocalTensor<T> transLocal = this->transBuf_.template Get<T>();
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    int64_t wOut = this->tilingData_->wOut;
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(hoNum) * static_cast<uint64_t>(wOut),
                                          static_cast<uint64_t>(AAP_TRANS_ADDR_LEN));
    uint16_t wiNum = static_cast<uint16_t>(this->tilingData_->wIn);

    LocalTensor<T> scatterLocal = this->resQue2_.template AllocTensor<T>();

    for (uint16_t wi = 0; wi < wiNum; wi++) {
        uint32_t srcOff = static_cast<uint32_t>(wi) * this->vlNum_;
        uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
        uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
        for (uint16_t j = 0; j < woCount; j++) {
            uint32_t wo = woStart + static_cast<uint32_t>(j);
            uint32_t dstOff = wo * this->vlNum_;
            Adds(scatterLocal[dstOff], transLocal[srcOff], static_cast<T>(0), this->vlNum_);
        }
    }

    uint32_t rowElems = static_cast<uint32_t>(wOut) * this->vlNum_;
    for (int64_t ho = 1; ho < hoNum; ho++) {
        uint32_t dstOff = static_cast<uint32_t>(ho) * rowElems;
        Adds(scatterLocal[dstOff], scatterLocal[0], static_cast<T>(0), rowElems);
    }

    LocalTensor<T> resLocal = this->resQue1_.template AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        this->template TransposeB32<float>(resLocal.template ReinterpretCast<float>(),
                                           scatterLocal.template ReinterpretCast<float>(),
                                           static_cast<uint32_t>(rowNumAlign), this->vlNum_);
    } else {
        this->TransposeB16(resLocal, scatterLocal, static_cast<uint32_t>(rowNumAlign), this->vlNum_);
    }
    this->resQue1_.EnQue(resLocal);
    this->resQue2_.FreeTensor(scatterLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ProcessBlocksHIn1KW1()
{
    int64_t lastNcIdx = -1;

    BlockParam blockPara;
    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        this->CalBlockPara(curIdx, blockPara);

        if (blockPara.ncIdx != lastNcIdx) {
            this->CopyInputBatch(blockPara.ncIdx, blockPara.ncNum, 0, 1);
            this->TransInputBatch(1);
            lastNcIdx = blockPara.ncIdx;
        }

        int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
        ScatterTransposeSlim(blockPara.hoNum);
        CopyOut(blockPara.ncIdx, blockPara.ncNum, hoGlobalStart, blockPara.hoNum);
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    int64_t wIn = this->tilingData_->wIn;
    int64_t wOut = this->tilingData_->wOut;
    int64_t hOut = this->tilingData_->hOut;
    bool isSlim = (this->tilingData_->hIn == 1) && (wOut > wIn) && (wOut % wIn == 0) &&
                  (this->tilingData_->hoFactor >= hOut);

    if (!isSlim) {
        this->CalWKernelInfo();
    }
    if (wOut > wIn) {
        CalWiToWoInfo();
    }
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    if (isSlim) {
        ProcessBlocksHIn1KW1();
        return;
    }

    BlockParam blockPara;
    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        this->CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dSplitHNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
