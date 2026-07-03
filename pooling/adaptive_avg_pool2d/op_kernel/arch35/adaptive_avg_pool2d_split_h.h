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
 *        O(hIn) down to O(hIn/hiFactor). Reuses MultiW's CopyIn/Transpose/W-kernel
 *        machinery; only the accumulation loop structure differs.
 */

#ifndef ADAPTIVE_AVG_POOL2D_SPLIT_H_H_
#define ADAPTIVE_AVG_POOL2D_SPLIT_H_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_struct.h"

namespace AdaptivePool2dSplitHNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;

constexpr static uint64_t SH_TRANS_ADDR_LEN = 16;
constexpr static uint64_t SH_TRANS_LEN_B32 = 8;
constexpr static uint32_t SH_UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t SH_V_REG_SIZE = platform::GetVRegSize();

constexpr AscendC::MicroAPI::CastTrait shCastTraitI32F32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

struct SplitHBlockParam {
    int64_t ncIdx;
    int64_t hoIdx;
    int64_t ncNum;
    int64_t hoNum;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dSplitH {
public:
    __aicore__ inline AdaptiveAvgPool2dSplitH(const AdaptivePool2dMultiWTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalBlockPara(int64_t curBlockIdx, SplitHBlockParam& blockPara);
    __aicore__ inline void CopyInputBatch(int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch);
    __aicore__ inline void TransInputBatch(int64_t hiBatch);
    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void ClearOutBuf();
    __aicore__ inline void AccumulateRowsToHo(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd, bool isFirst);
    __aicore__ inline void CalWKernelInfo();
    __aicore__ inline void CalWiToWoInfo();
    __aicore__ inline void AccumulateRowsToHoWUpsample(int64_t hoLocal, int64_t rowLoStart, int64_t rowLoEnd);
    __aicore__ inline void CalAvgOneHo(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void TransOut(int64_t hoNum);
    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const SplitHBlockParam& blockPara);

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inputQue_;    // CopyIn: [VL, hiFactor*wInAlign] T
    TQue<QuePosition::VECOUT, 1> resQue1_;    // TransOut dest: [VL, hoNum*wOutAlign] float
    TQue<QuePosition::VECOUT, 1> resQue2_;    // CopyOut cast: [VL, hoNum*wOutAlign] T
    TBuf<QuePosition::VECCALC> transBuf_;     // transpose: [hiFactor*wInAlign, VL] T
    TBuf<QuePosition::VECCALC> sumBuf_;       // reserved (kept for tiling UB-budget parity)
    TBuf<QuePosition::VECCALC> outBuf_;       // per-Ho accumulator + output: [hoFactor*wOutAlign, VL] float
    TBuf<QuePosition::VECCALC> wStartBuf_;    // W start indices
    TBuf<QuePosition::VECCALC> wKerSizeBuf_;  // W kernel sizes
    TBuf<QuePosition::VECCALC> wiWoStartBuf_; // int32_t[wIn]: first wo whose window includes wi
    TBuf<QuePosition::VECCALC> wiWoCountBuf_; // int32_t[wIn]: number of wo's whose window includes wi

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int64_t inHW_ = 1;
    int64_t outHW_ = 1;
    int64_t startBlockIdx_ = 0;
    int64_t endBlockIdx_ = 0;

    uint32_t vlNum_;
    uint32_t ubAlignNum_;
    uint32_t wInAlign_;
    uint32_t wOutAlign_;

    const AdaptivePool2dMultiWTilingData* tilingData_;
    using IndexRegType = typename std::conditional<IsSameType<ID_T, int64_t>::value,
                         typename AscendC::MicroAPI::RegTensor<int64_t, AscendC::MicroAPI::RegTraitNumTwo>,
                         typename AscendC::MicroAPI::RegTensor<int32_t>>::type;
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
// Block parameter calculation
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalBlockPara(
    int64_t curBlockIdx, SplitHBlockParam& blockPara)
{
    blockPara.ncIdx = curBlockIdx / tilingData_->hoOuter;
    blockPara.ncNum = (blockPara.ncIdx == (tilingData_->ncOuter - 1)) ? tilingData_->ncTail : tilingData_->ncFactor;

    blockPara.hoIdx = curBlockIdx % tilingData_->hoOuter;
    blockPara.hoNum = (blockPara.hoIdx == (tilingData_->hoOuter - 1)) ? tilingData_->hoTail : tilingData_->hoFactor;
}

// =============================================================================
// CopyIn: load a batch of hiBatch contiguous H-rows for VL NC channels.
// UB layout [VL, hiBatch, wInAlign] in T. (Identical to MultiW.)
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CopyInputBatch(
    int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();

    int64_t gmOffset = ncIdx * tilingData_->ncFactor * inHW_ + hiStart * tilingData_->wIn;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hiBatch),
        static_cast<uint32_t>(tilingData_->wIn * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = hiBatch * wInAlign_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm_[gmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

// =============================================================================
// Transpose helpers (identical to MultiW)
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
template <typename U>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::TransposeB32(
    LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SH_TRANS_ADDR_LEN];
    uint64_t srcList[SH_TRANS_ADDR_LEN];
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = SH_UB_BLOCK_SIZE / sizeof(U);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / SH_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = SH_TRANS_ADDR_LEN * sizeof(U) / SH_UB_BLOCK_SIZE;
        transDataParams.srcRepStride = SH_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < SH_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < SH_TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<U>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / SH_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < SH_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * SH_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < SH_TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SH_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SH_TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SH_TRANS_ADDR_LEN];
    uint64_t srcList[SH_TRANS_ADDR_LEN];
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubAlignNum_;

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / SH_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = SH_TRANS_ADDR_LEN * sizeof(T) / SH_UB_BLOCK_SIZE;
        transDataParams.srcRepStride = SH_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < SH_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / SH_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < SH_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * SH_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SH_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

// =============================================================================
// TransInputBatch: [VL, hiBatch*wInAlign] → [hiBatch*wInAlign, VL] (identical to MultiW)
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::TransInputBatch(int64_t hiBatch)
{
    LocalTensor<T> xLocal = inputQue_.DeQue<T>();
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    uint32_t colNum = static_cast<uint32_t>(hiBatch) * wInAlign_;
    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(transLocal, xLocal, vlNum_, colNum);
    } else {
        TransposeB16(transLocal, xLocal, vlNum_, colNum);
    }
    inputQue_.FreeTensor(xLocal);
}

// =============================================================================
// CalWKernelInfo: compute W-direction window start/size for all wOut outputs
//   (identical to MultiW)
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::CalWKernelInfo()
{
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    int32_t wOut = tilingData_->wOut;
    int64_t wIn = tilingData_->wIn;
    int64_t wOutDim = tilingData_->wOut;
    uint16_t vfLen = SH_V_REG_SIZE / sizeof(int32_t);
    uint16_t loopSize = ops::CeilDiv(static_cast<uint16_t>(wOut), vfLen);
    uint32_t dataLen = wOut;

    __VEC_SCOPE__
    {
        IndexRegType startIdxReg;
        IndexRegType endIdxReg;
        IndexRegType kerSizeReg;
        IndexRegType dupReg;
        MicroAPI::RegTensor<int32_t> startDstReg;
        MicroAPI::RegTensor<int32_t> kSizeDstReg;
        MicroAPI::MaskReg calMask;

        MicroAPI::Duplicate(dupReg, static_cast<ID_T>(wOutDim));
        for (uint16_t i = 0; i < loopSize; i++) {
            if constexpr (IsSameType<ID_T, int64_t>::value) {
                calMask = MicroAPI::UpdateMask<ID_T, MicroAPI::RegTraitNumTwo>(dataLen);
            } else {
                calMask = MicroAPI::UpdateMask<ID_T>(dataLen);
            }
            ID_T startIdx = i * vfLen;
            MicroAPI::Arange(startIdxReg, startIdx);
            MicroAPI::Adds(endIdxReg, startIdxReg, static_cast<ID_T>(1), calMask);
            MicroAPI::Muls(startIdxReg, startIdxReg, static_cast<ID_T>(wIn), calMask);
            MicroAPI::Muls(endIdxReg, endIdxReg, static_cast<ID_T>(wIn), calMask);
            MicroAPI::Adds(endIdxReg, endIdxReg, static_cast<ID_T>(wOutDim - 1), calMask);

            MicroAPI::Div(startIdxReg, startIdxReg, dupReg, calMask);
            MicroAPI::Div(endIdxReg, endIdxReg, dupReg, calMask);
            MicroAPI::Sub(kerSizeReg, endIdxReg, startIdxReg, calMask);

            if constexpr (IsSameType<ID_T, int64_t>::value) {
                startDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)startIdxReg.reg[0];
                kSizeDstReg = (AscendC::MicroAPI::RegTensor<int32_t>&)kerSizeReg.reg[0];
                MicroAPI::DataCopy(wStartAddr + i * vfLen, startDstReg, calMask);
                MicroAPI::DataCopy(wKerSizeAddr + i * vfLen, kSizeDstReg, calMask);
            } else {
                MicroAPI::DataCopy(wStartAddr + i * vfLen, startIdxReg, calMask);
                MicroAPI::DataCopy(wKerSizeAddr + i * vfLen, kerSizeReg, calMask);
            }
        }
    }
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
// ClearOutBuf: zero the accumulator region of outBuf [hoNum*wOutAlign, VL] float.
//   (identical to MultiW)
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitH<T, ID_T, NC_FACTOR>::ClearOutBuf()
{
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t totalCount = static_cast<uint32_t>(tilingData_->hoFactor) * wOutAlign_ * vlNum_;
    uint32_t vfLenFp32 = SH_V_REG_SIZE / sizeof(float);
    uint16_t loopSize = ops::CeilDiv(totalCount, vfLenFp32);
    uint32_t remaining = totalCount;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, 0.0f);
        for (uint16_t i = 0; i < loopSize; i++) {
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<float>(i, vfLenFp32);
            MicroAPI::DataCopy(outAddr, zeroReg, offset, mask);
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
// CalAvgOneHo: in-place divide outBuf segment hoLocal by (kernelH * kernelW[wo]).
//   (identical to MultiW)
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
// TransOut: outBuf_ [hoNum*wOut, VL] float (compact rows, no wOutAlign padding)
//   → resQue1_ [VL, CeilAlign(hoNum*wOut,16)]. Compact rows make each nc's
//   hoNum*wOut outputs contiguous after transpose, enabling a single large
//   MTE3 write per nc in CopyOut instead of per-Ho 20B writes.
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
// CopyOut: write [VL, hoNum*wOutAlign] from resQue1_ to GM (identical to MultiW)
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

    // Compact layout (rows written at wOut stride in outBuf): after transpose each
    // nc's hoNum*wOut outputs are contiguous in resQue1_ (per-nc pitch rowNumAlign).
    // The GM destination for these hoNum rows is also contiguous (consecutive Ho ->
    // consecutive wOut segments), so the whole [hoNum*wOut] block is copied per nc in
    // ONE DataCopyPad. LoopMode iterates nc. This replaces the previous per-Ho 20B
    // writes (hoNum * ncNum small transfers) with ncNum larger hoNum*wOut transfers,
    // and consecutive nc land back-to-back in GM (loop1DstStride == blockLen when
    // hoNum == hOut), letting MTE3 coalesce. fp32/bf16/fp16 share the same path.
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