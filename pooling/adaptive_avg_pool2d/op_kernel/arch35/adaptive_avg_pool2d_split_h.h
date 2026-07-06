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
        : Base(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Unique accumulate functions
    __aicore__ inline void AccumulateRowsToHo(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoWUpsample(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd);
    __aicore__ inline void CalWiToWoInfo();
    // Shadowed functions (compact wOut stride instead of wOutAlign_)
    __aicore__ inline void CalAvgOneHo(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void TransOut(int64_t hoNum);
    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);

    // Extra buffers unique to SplitH (wi→wo reverse mapping for W-upsampling)
    TBuf<QuePosition::VECCALC> wiWoStartBuf_;
    TBuf<QuePosition::VECCALC> wiWoCountBuf_;
};

// =============================================================================
// Init
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }
    this->inHW_ = this->tilingData_->hIn * this->tilingData_->wIn;
    this->outHW_ = this->tilingData_->hOut * this->tilingData_->wOut;

    this->vlNum_ = this->tilingData_->ncFactor;
    this->ubAlignNum_ = AAP_UB_BLOCK_SIZE / sizeof(T);
    this->wInAlign_ = ops::CeilAlign(static_cast<uint32_t>(this->tilingData_->wIn), this->ubAlignNum_);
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
        static_cast<uint64_t>(this->tilingData_->hiFactor) * this->wInAlign_,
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

    uint64_t wiBufSize = ops::CeilAlign(static_cast<uint64_t>(this->tilingData_->wIn) * sizeof(int32_t), dataBlock);
    this->pipe_->InitBuffer(wiWoStartBuf_, wiBufSize);
    this->pipe_->InitBuffer(wiWoCountBuf_, wiBufSize);
}

// =============================================================================
// CalWiToWoInfo: compute reverse mapping wi→wo for W-upsampling fast path.
// =============================================================================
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

// =============================================================================
// AccumulateRowsToHoWUpsample: fast path for wOut > wIn (W upsampling).
//   Uses compact wOut stride (not wOutAlign_).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoWUpsample(
    int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd)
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
                uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) * this->vlNum_;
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
                    uint32_t inOff = (static_cast<uint32_t>(r) * this->wInAlign_ + static_cast<uint32_t>(wi)) * this->vlNum_
                                     + vfLenFp32;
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

// =============================================================================
// AccumulateRowsToHo: reduce input rows [rowLoStart, rowLoEnd) for Ho segment.
//   Uses compact wOut stride (not wOutAlign_).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHo(
    int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst)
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
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    uint16_t rStart = static_cast<uint16_t>(rowLoStart);
    uint16_t rEnd = static_cast<uint16_t>(rowLoEnd);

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

                MicroAPI::Duplicate(sumReg, 0.0f);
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
                    MicroAPI::Duplicate(sumReg, 0.0f);
                    for (uint16_t r = rStart; r < rEnd; r++) {
                        uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_ + vfLenFp32;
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
                        uint32_t rowBase = (static_cast<uint32_t>(r) * this->wInAlign_ + wStart) * this->vlNum_ + vfLenFp32;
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

// =============================================================================
// CalAvgOneHo (shadowed): compact wOut stride (not wOutAlign_).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalAvgOneHo(int64_t kernelH, int64_t hoLocal)
{
    LocalTensor<float> outLocal = this->outBuf_.template Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = this->wKerSizeBuf_.template Get<int32_t>();

    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = AAP_V_REG_SIZE / sizeof(float);
    uint32_t outBaseOffset = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(this->tilingData_->wOut) * this->vlNum_;
    uint16_t woNum = static_cast<uint16_t>(this->tilingData_->wOut);
    int32_t kh = static_cast<int32_t>(kernelH);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> avgReg;
        MicroAPI::RegTensor<int32_t> divisorReg;
        MicroAPI::RegTensor<float> divisorCastReg;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t offset = outBaseOffset + static_cast<uint32_t>(wo) * this->vlNum_;
            int32_t totalKer = kh * wKerSizeAddr[wo];

            MicroAPI::Duplicate(divisorReg, totalKer);
            MicroAPI::Cast<float, int32_t, aapCastTraitI32F32>(divisorCastReg, divisorReg, calMask);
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

// =============================================================================
// TransOut (shadowed): compact wOut stride + early Cast for fp16/bf16.
// =============================================================================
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
        LocalTensor<T> castLocal = this->resQue2_.template AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castLocal, srcLocal, RoundMode::CAST_NONE, rowNumAlign * this->vlNum_);
        } else {
            Cast(castLocal, srcLocal, RoundMode::CAST_RINT, rowNumAlign * this->vlNum_);
        }
        LocalTensor<T> resLocal = this->resQue1_.template AllocTensor<T>();
        this->TransposeB16(resLocal, castLocal, rowNumAlign, this->vlNum_);
        this->resQue1_.EnQue(resLocal);
        this->resQue2_.FreeTensor(castLocal);
    }
}

// =============================================================================
// CopyOut (shadowed): single-block compact CopyOut per nc.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CopyOut(
    int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum)
{
    uint64_t rowNumAlign = ops::CeilAlign(
        static_cast<uint64_t>(hoNum) * static_cast<uint64_t>(this->tilingData_->wOut),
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

// =============================================================================
// ProcessOneBlock: process one (ncIdx, hoIdx) block for H downsampling.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ProcessOneBlock(
    const BlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * this->tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = this->tilingData_->hIn;
    int64_t hOut = this->tilingData_->hOut;

    this->ClearOutBuf();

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
            bool isFirst = (hStart >= batchLo);
            if (this->tilingData_->wOut > this->tilingData_->wIn) {
                AccumulateRowsToHoWUpsample(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd);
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
        CalAvgOneHo(kernelH, hoLocal);
    }

    TransOut(hoNum);
    CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

// =============================================================================
// Process: main entry point
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= this->tilingData_->useCoreNum) {
        return;
    }

    this->CalWKernelInfo();
    CalWiToWoInfo();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    BlockParam blockPara;
    for (int64_t curIdx = this->startBlockIdx_; curIdx < this->endBlockIdx_; curIdx++) {
        this->CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dSplitHNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
