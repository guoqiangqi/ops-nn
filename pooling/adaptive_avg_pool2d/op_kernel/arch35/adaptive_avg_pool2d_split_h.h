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
 *        O(hIn) down to O(hIn/hiFactor). Inherits the common pooling base for
 *        CopyIn/Transpose/W-kernel/ClearOutBuf machinery; only the accumulation
 *        loop structure and the compact outBuf layout (TransOut/CopyOut/CalAvgOneHo)
 *        differ, and are kept here (shadowing the base defaults).
 */

#ifndef ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
#define ADAPTIVE_AVG_POOL2D_SPLIT_H_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_struct.h"
#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dSplitHNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;

constexpr static uint64_t SH_TRANS_ADDR_LEN = 16;
constexpr static uint32_t SH_UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t SH_V_REG_SIZE = platform::GetVRegSize();

constexpr AscendC::MicroAPI::CastTrait shCastTraitI32F32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

// (ncIdx, hoIdx) block descriptor: aliased to the shared base type.
using SplitHBlockParam = AdaptiveAvgPool2dPoolingBaseNs::BlockParam;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dSplitH
    : public AdaptiveAvgPool2dPoolingBaseNs::AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR,
             AdaptivePool2dMultiWTilingData> {
public:
    using BaseT = AdaptiveAvgPool2dPoolingBaseNs::AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR,
                  AdaptivePool2dMultiWTilingData>;
    __aicore__ inline AdaptiveAvgPool2dSplitH(const AdaptivePool2dMultiWTilingData* tilingData, TPipe* pipe)
        : BaseT(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    using BaseT::pipe_;
    using BaseT::inputQue_;
    using BaseT::resQue1_;
    using BaseT::resQue2_;
    using BaseT::transBuf_;
    using BaseT::sumBuf_;
    using BaseT::outBuf_;
    using BaseT::wStartBuf_;
    using BaseT::wKerSizeBuf_;
    using BaseT::xGm_;
    using BaseT::yGm_;
    using BaseT::inHW_;
    using BaseT::outHW_;
    using BaseT::startBlockIdx_;
    using BaseT::endBlockIdx_;
    using BaseT::vlNum_;
    using BaseT::ubAlignNum_;
    using BaseT::wInAlign_;
    using BaseT::wOutAlign_;
    using BaseT::tilingData_;
    using typename BaseT::IndexRegType;
    // Inherited helpers used by the kept functions (base default versions).
    using BaseT::CalBlockPara;
    using BaseT::CopyInputBatch;
    using BaseT::TransInputBatch;
    using BaseT::TransposeB32;
    using BaseT::TransposeB16;
    using BaseT::ClearOutBuf;
    using BaseT::CalWKernelInfo;

    // Extra reverse-mapping buffers for the W-upsampling fast path.
    TBuf<QuePosition::VECCALC> wiWoStartBuf_; // int32_t[wIn]: first wo whose window includes wi
    TBuf<QuePosition::VECCALC> wiWoCountBuf_; // int32_t[wIn]: number of wo's whose window includes wi

    __aicore__ inline void CalWiToWoInfo();
    __aicore__ inline void AccumulateRowsToHo(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst);
    __aicore__ inline void AccumulateRowsToHoWUpsample(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd);
    // Shadowed compact-layout versions (differ from base defaults).
    __aicore__ inline void CalAvgOneHo(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void TransOut(int64_t hoNum);
    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const SplitHBlockParam& blockPara);
};

// =============================================================================
// Init
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    inHW_ = tilingData_->hIn * tilingData_->wIn;
    outHW_ = tilingData_->hOut * tilingData_->wOut;

    vlNum_ = tilingData_->ncFactor;
    ubAlignNum_ = SH_UB_BLOCK_SIZE / sizeof(T);
    wInAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wIn), ubAlignNum_);
    wOutAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wOut), ubAlignNum_);

    int64_t curHandleBlockNum = tilingData_->blockFactor;
    if (GetBlockIdx() == tilingData_->useCoreNum - 1) {
        curHandleBlockNum = tilingData_->blockTail;
    }
    startBlockIdx_ = GetBlockIdx() * tilingData_->blockFactor;
    endBlockIdx_ = startBlockIdx_ + curHandleBlockNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    uint64_t dataBlock = SH_UB_BLOCK_SIZE;
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(tilingData_->wOut) * sizeof(int32_t), dataBlock);
    uint64_t transRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hiFactor) * wInAlign_, static_cast<uint64_t>(SH_TRANS_ADDR_LEN));
    uint64_t transBufSize = transRowAlign * vlNum_ * sizeof(T);
    uint64_t sumBufSize = static_cast<uint64_t>(wOutAlign_) * vlNum_ * sizeof(float);
    uint64_t outRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hoFactor) * wOutAlign_, static_cast<uint64_t>(SH_TRANS_ADDR_LEN));
    uint64_t outBufSize = outRowAlign * vlNum_ * sizeof(float);

    pipe_->InitBuffer(inputQue_, 1, tilingData_->inputQueSize);
    pipe_->InitBuffer(resQue1_, 1, tilingData_->resQue1Size);
    pipe_->InitBuffer(resQue2_, 1, tilingData_->resQue2Size);
    pipe_->InitBuffer(transBuf_, transBufSize);
    pipe_->InitBuffer(sumBuf_, sumBufSize);
    pipe_->InitBuffer(outBuf_, outBufSize);
    pipe_->InitBuffer(wStartBuf_, wBufSize);
    pipe_->InitBuffer(wKerSizeBuf_, wBufSize);

    uint64_t wiBufSize = ops::CeilAlign(static_cast<uint64_t>(tilingData_->wIn) * sizeof(int32_t), dataBlock);
    pipe_->InitBuffer(wiWoStartBuf_, wiBufSize);
    pipe_->InitBuffer(wiWoCountBuf_, wiBufSize);
}

// =============================================================================
// CalWiToWoInfo: compute reverse mapping wi→wo for W-upsampling fast path.
//   For each wi, find the contiguous range [woStart, woStart+count) of output
//   positions whose W-window includes wi (i.e., wStart[wo] <= wi < wEnd[wo]).
//   woStart[wi] = floor(wi * wOut / wIn)  (first wo that could include wi)
//   woEnd[wi]   = ceil((wi+1) * wOut / wIn)  (exclusive upper bound)
//   count = woEnd - woStart.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalWiToWoInfo()
{
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.Get<int32_t>();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    int32_t wIn = tilingData_->wIn;
    int64_t wOutDim = tilingData_->wOut;
    int64_t wInDim = tilingData_->wIn;
    uint16_t vfLen = SH_V_REG_SIZE / sizeof(int32_t);
    uint16_t loopSize = ops::CeilDiv(static_cast<uint16_t>(wIn), vfLen);
    uint32_t dataLen = wIn;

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
            // woStart[wi] = floor(wi * wOut / wIn) = (wi * wOut) / wIn
            MicroAPI::Arange(startIdxReg, startIdx);
            MicroAPI::Adds(endIdxReg, startIdxReg, static_cast<ID_T>(1), calMask);
            MicroAPI::Muls(startIdxReg, startIdxReg, static_cast<ID_T>(wOutDim), calMask);
            MicroAPI::Muls(endIdxReg, endIdxReg, static_cast<ID_T>(wOutDim), calMask);
            // woEnd[wi] = ceil((wi+1) * wOut / wIn) = ((wi+1)*wOut + wIn - 1) / wIn
            MicroAPI::Adds(endIdxReg, endIdxReg, static_cast<ID_T>(wInDim - 1), calMask);
            // floor division for start, ceil division for end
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
//   Loop over wIn (fewer iterations than wOut), accumulate all H rows for each
//   wi in-register, then scatter the result to all wo positions whose window
//   includes this wi (using wiWoStart/wiWoCount reverse mapping).
//   ClearOutBuf has already zeroed outBuf, so += is correct for all batches.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHoWUpsample(
    int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wiWoStartLocal = wiWoStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wiWoCountLocal = wiWoCountBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoStartAddr = (__ubuf__ int32_t*)wiWoStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wiWoCountAddr = (__ubuf__ int32_t*)wiWoCountLocal.GetPhyAddr();

    uint32_t vfLenFp32 = SH_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(tilingData_->wOut) * vlNum_;
    uint16_t wiNum = static_cast<uint16_t>(tilingData_->wIn);
    uint16_t rStart = static_cast<uint16_t>(rowLoStart);
    uint16_t rEnd = static_cast<uint16_t>(rowLoEnd);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wi = 0; wi < wiNum; wi++) {
            // Step 1: H-direction accumulation in register for this wi
            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t r = rStart; r < rEnd; r++) {
                uint32_t inOff = (static_cast<uint32_t>(r) * wInAlign_ + static_cast<uint32_t>(wi)) * vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }

            // Step 2: Scatter to all wo positions whose window includes this wi
            uint32_t woStart = static_cast<uint32_t>(wiWoStartAddr[wi]);
            uint16_t woCount = static_cast<uint16_t>(wiWoCountAddr[wi]);
            for (uint16_t j = 0; j < woCount; j++) {
                uint32_t wo = woStart + static_cast<uint32_t>(j);
                uint32_t sumOffset = outBase + wo * vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t r = rStart; r < rEnd; r++) {
                    uint32_t inOff = (static_cast<uint32_t>(r) * wInAlign_ + static_cast<uint32_t>(wi)) * vlNum_
                                     + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t j = 0; j < woCount; j++) {
                    uint32_t wo = woStart + static_cast<uint32_t>(j);
                    uint32_t sumOffset = outBase + wo * vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + sumOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + sumOffset, outReg, preg);
                }
            }
        }
    }
}

// =============================================================================
// AccumulateRowsToHo: reduce the input rows [rowLoStart, rowLoEnd) (local row
//   numbers within the current transposed hiBatch) that belong to Ho segment
//   hoLocal, accumulating the W-windowed sums in-register and writing outBuf once.
// isFirst=true: this Ho's window starts in this hiBatch → accumulate from 0.
// isFirst=false: this Ho's window started in an earlier hiBatch → continue from
//   the partial sum already in outBuf. Two separate __VEC_SCOPE__ avoid a
//   scalar-if inside the scope (conservative; no hoist risk).
// Scalar W-kernel indices read directly from UB pointers (legal, sized once;
//   V_S sync done once in Process). Stack-array dynamic indexing is NOT allowed.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::AccumulateRowsToHo(
    int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = SH_V_REG_SIZE / sizeof(float);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(tilingData_->wOut) * vlNum_;
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);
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
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * vlNum_;

                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t r = rStart; r < rEnd; r++) {
                    uint32_t rowBase = (static_cast<uint32_t>(r) * wInAlign_ + wStart) * vlNum_;
                    for (uint16_t k = 0; k < kernelW; k++) {
                        uint32_t inOff = rowBase + static_cast<uint32_t>(k) * vlNum_;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::Duplicate(sumReg, 0.0f);
                    for (uint16_t r = rStart; r < rEnd; r++) {
                        uint32_t rowBase = (static_cast<uint32_t>(r) * wInAlign_ + wStart) * vlNum_ + vfLenFp32;
                        for (uint16_t k = 0; k < kernelW; k++) {
                            uint32_t inOff = rowBase + static_cast<uint32_t>(k) * vlNum_;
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
                uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * vlNum_;

                MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
                for (uint16_t r = rStart; r < rEnd; r++) {
                    uint32_t rowBase = (static_cast<uint32_t>(r) * wInAlign_ + wStart) * vlNum_;
                    for (uint16_t k = 0; k < kernelW; k++) {
                        uint32_t inOff = rowBase + static_cast<uint32_t>(k) * vlNum_;
                        ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inOff);
                        MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                    }
                }
                MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

                if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                    MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                    for (uint16_t r = rStart; r < rEnd; r++) {
                        uint32_t rowBase = (static_cast<uint32_t>(r) * wInAlign_ + wStart) * vlNum_ + vfLenFp32;
                        for (uint16_t k = 0; k < kernelW; k++) {
                            uint32_t inOff = rowBase + static_cast<uint32_t>(k) * vlNum_;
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
// CalAvgOneHo (compact layout): in-place divide outBuf segment hoLocal by
//   (kernelH * kernelW[wo]). Segment base uses compact wOut stride (NOT
//   wOutAlign_), matching the compact TransOut/CopyOut; shadows the base default.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalAvgOneHo(int64_t kernelH, int64_t hoLocal)
{
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = SH_V_REG_SIZE / sizeof(float);
    uint32_t outBaseOffset = static_cast<uint32_t>(hoLocal) * static_cast<uint32_t>(tilingData_->wOut) * vlNum_;
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);
    int32_t kh = static_cast<int32_t>(kernelH);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> avgReg;
        MicroAPI::RegTensor<int32_t> divisorReg;
        MicroAPI::RegTensor<float> divisorCastReg;
        MicroAPI::MaskReg calMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t offset = outBaseOffset + static_cast<uint32_t>(wo) * vlNum_;
            int32_t totalKer = kh * wKerSizeAddr[wo];

            MicroAPI::Duplicate(divisorReg, totalKer);
            MicroAPI::Cast<float, int32_t, shCastTraitI32F32>(divisorCastReg, divisorReg, calMask);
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
// TransOut (compact layout): outBuf_ [hoNum*wOut, VL] float (compact rows, no
//   wOutAlign padding) → resQue1_ [VL, CeilAlign(hoNum*wOut,16)]. Compact rows
//   make each nc's hoNum*wOut outputs contiguous after transpose, enabling a
//   single large MTE3 write per nc in CopyOut instead of per-Ho 20B writes.
//   For bf16/fp16, cast fp32->T before the B16 transpose so the transpose moves
//   low-bitwidth data (bit-equivalent to casting after TransposeB32).
//   Shadows the base default (padded) TransOut.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::TransOut(int64_t hoNum)
{
    int64_t rowNum = hoNum * static_cast<int64_t>(tilingData_->wOut);
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), SH_TRANS_ADDR_LEN);

    LocalTensor<float> srcLocal = outBuf_.Get<float>();
    if constexpr (IsSameType<T, float>::value) {
        LocalTensor<float> dstLocal = resQue1_.AllocTensor<float>();
        TransposeB32<float>(dstLocal, srcLocal, rowNumAlign, vlNum_);
        resQue1_.EnQue(dstLocal);
    } else {
        // bf16/fp16: cast fp32->T before transpose, then use B16 transpose so the
        // low-bitwidth data is moved. Numerically bit-equivalent to casting after
        // TransposeB32 (same per-element rounding, relocated ahead of transpose).
        LocalTensor<T> castLocal = resQue2_.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castLocal, srcLocal, RoundMode::CAST_NONE, rowNumAlign * vlNum_);
        } else {
            Cast(castLocal, srcLocal, RoundMode::CAST_RINT, rowNumAlign * vlNum_);
        }
        LocalTensor<T> resLocal = resQue1_.AllocTensor<T>();
        TransposeB16(resLocal, castLocal, rowNumAlign, vlNum_);
        resQue1_.EnQue(resLocal);
        resQue2_.FreeTensor(castLocal);
    }
}

// =============================================================================
// CopyOut (compact layout): write each nc's contiguous [hoNum*wOut] block from
//   resQue1_ to GM in ONE DataCopyPad, iterating nc via LoopMode. Compact rows
//   (written at wOut stride in outBuf) make each nc's hoNum*wOut outputs
//   contiguous in resQue1_ (per-nc pitch rowNumAlign); their GM destination is
//   likewise contiguous (consecutive Ho -> consecutive wOut segments). This
//   replaces the base per-Ho small writes (hoNum*ncNum transfers) with ncNum
//   larger transfers; when hoNum==hOut consecutive nc land back-to-back in GM
//   (loop1DstStride==blockLen), letting MTE3 coalesce. fp32/bf16/fp16 share the
//   same path (Cast already applied in TransOut). Shadows the base default.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CopyOut(
    int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum)
{
    uint64_t rowNumAlign = ops::CeilAlign(
        static_cast<uint64_t>(hoNum) * static_cast<uint64_t>(tilingData_->wOut),
        static_cast<uint64_t>(SH_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * tilingData_->ncFactor;

    LocalTensor<T> resOutLocal = resQue1_.DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(hoNum * tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = rowNumAlign * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    int64_t yOff = ncBase * outHW_ + hoGlobal * tilingData_->wOut;
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(yGm_[yOff], resOutLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    resQue1_.FreeTensor(resOutLocal);
}

// =============================================================================
// ProcessOneBlock: process one (ncIdx, hoIdx) block for H downsampling.
//   ho-driven: iterate input hiBatch outer; for each batch find the Ho windows
//   it intersects, and reduce the covered rows in-register (one outBuf write per
//   Ho per straddled batch). A Ho window's rows may span multiple hiBatch; the
//   first batch starts from 0 (isFirst), later batches continue from outBuf.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ProcessOneBlock(
    const SplitHBlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = tilingData_->hIn;
    int64_t hOut = tilingData_->hOut;

    // outBuf doubles as per-Ho accumulator; clear it once (also zeros wOutAlign
    // padding columns to keep TransOut/CopyOut clean).
    ClearOutBuf();

    // H-row range covered by this block's Ho outputs.
    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;  // exclusive

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += tilingData_->hiFactor) {
        int64_t hiBatch = tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }
        CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
        TransInputBatch(hiBatch);

        int64_t batchLo = hiBase;
        int64_t batchHi = hiBase + hiBatch;  // exclusive

        // First Ho whose window can intersect this batch. ho such that hEnd(ho) > batchLo.
        // hEnd(ho) = ceil((ho+1)*hIn/hOut). Start scanning from the Ho covering batchLo.
        int64_t hoScan = (batchLo * hOut) / hIn;
        if (hoScan < hoGlobalStart) {
            hoScan = hoGlobalStart;
        }
        for (int64_t hoGlobal = hoScan; hoGlobal < hoGlobalStart + hoNum; hoGlobal++) {
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
            if (hEnd <= batchLo) {
                continue;  // window entirely before this batch
            }
            if (hStart >= batchHi) {
                break;  // window entirely after this batch (monotonic: no later Ho intersects)
            }
            int64_t ovLo = hStart > batchLo ? hStart : batchLo;
            int64_t ovHi = hEnd < batchHi ? hEnd : batchHi;
            int64_t rowLoStart = ovLo - batchLo;
            int64_t rowLoEnd = ovHi - batchLo;
            bool isFirst = (hStart >= batchLo);  // window starts in this batch
            if (tilingData_->wOut > tilingData_->wIn) {
                AccumulateRowsToHoWUpsample(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd);
            } else {
                AccumulateRowsToHo(hoGlobal - hoGlobalStart, rowLoStart, rowLoEnd, isFirst);
            }
        }
    }

    // Compute average in-place for each Ho segment.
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
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }

    // W kernel info depends only on wIn/wOut, computed once before the block loop.
    // The single V_S sync makes the vector-written indices visible to the scalar
    // reads in AccumulateRowsToHo/CalAvgOneHo for all blocks (read-only there).
    CalWKernelInfo();
    CalWiToWoInfo();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    SplitHBlockParam blockPara;
    for (int64_t curIdx = startBlockIdx_; curIdx < endBlockIdx_; curIdx++) {
        CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dSplitHNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
