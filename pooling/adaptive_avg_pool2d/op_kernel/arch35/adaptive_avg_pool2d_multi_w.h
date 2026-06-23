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
 * \file adaptive_avg_pool2d_multi_w.h
 * \brief MultiW template: optimized for wIn small + wOut large (W upsampling)
 *        Loads entire input W row once per Hi, batch-processes all Wo outputs.
 */

#ifndef ADAPTIVE_AVG_POOL2D_MULTI_W_H_
#define ADAPTIVE_AVG_POOL2D_MULTI_W_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_struct.h"

namespace AdaptivePool2dMultiWNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;

constexpr static uint64_t MW_TRANS_ADDR_LEN = 16;
constexpr static uint64_t MW_TRANS_LEN_B32 = 8;
constexpr static uint32_t MW_UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t MW_V_REG_SIZE = platform::GetVRegSize();

constexpr AscendC::MicroAPI::CastTrait mwCastTraitI32F32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

struct MultiWBlockParam {
    int64_t ncIdx;
    int64_t hoIdx;
    int64_t ncNum;
    int64_t hoNum;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dMultiW {
public:
    __aicore__ inline AdaptiveAvgPool2dMultiW(const AdaptivePool2dMultiWTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalBlockPara(int64_t curBlockIdx, MultiWBlockParam& blockPara);
    __aicore__ inline void CopyInputBatch(int64_t ncIdx, int64_t ncNum, int64_t hiStart, int64_t hiBatch);
    __aicore__ inline void TransInputBatch(int64_t hiBatch);
    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void ClearOutBuf();
    __aicore__ inline void AccumulateW(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void WReduceAndScatter(int64_t rowOffset, int64_t hoStart, int64_t hoCount);
    __aicore__ inline void CalWKernelInfo();
    __aicore__ inline void CalAvgOneHo(int64_t kernelH, int64_t hoLocal);
    __aicore__ inline void TransOut(int64_t hoNum);
    __aicore__ inline void CopyOut(int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum);
    __aicore__ inline void ProcessOneBlock(const MultiWBlockParam& blockPara);

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inputQue_;    // CopyIn: [VL, hiFactor*wInAlign] T
    TQue<QuePosition::VECOUT, 1> resQue1_;    // TransOut dest: [VL, hoNum*wOutAlign] float
    TQue<QuePosition::VECOUT, 1> resQue2_;    // CopyOut cast: [VL, hoNum*wOutAlign] T
    TBuf<QuePosition::VECCALC> transBuf_;     // transpose: [hiFactor*wInAlign, VL] T
    TBuf<QuePosition::VECCALC> sumBuf_;       // reserved (kept for tiling UB-budget parity; unused after H-row-reuse)
    TBuf<QuePosition::VECCALC> outBuf_;       // per-Ho accumulator + output: [hoFactor*wOutAlign, VL] float
    TBuf<QuePosition::VECCALC> wStartBuf_;    // W start indices
    TBuf<QuePosition::VECCALC> wKerSizeBuf_;  // W kernel sizes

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
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    inHW_ = tilingData_->hIn * tilingData_->wIn;
    outHW_ = tilingData_->hOut * tilingData_->wOut;

    vlNum_ = tilingData_->ncFactor;
    ubAlignNum_ = MW_UB_BLOCK_SIZE / sizeof(T);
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

    uint64_t dataBlock = MW_UB_BLOCK_SIZE;
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(tilingData_->wOut) * sizeof(int32_t), dataBlock);
    // transBuf holds a whole batched H window: [hiFactor*wInAlign, VL] T, rowNum 16-aligned
    uint64_t transRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hiFactor) * wInAlign_, static_cast<uint64_t>(MW_TRANS_ADDR_LEN));
    uint64_t transBufSize = transRowAlign * vlNum_ * sizeof(T);
    uint64_t sumBufSize = static_cast<uint64_t>(wOutAlign_) * vlNum_ * sizeof(float);
    uint64_t outRowAlign = ops::CeilAlign(
        static_cast<uint64_t>(tilingData_->hoFactor) * wOutAlign_, static_cast<uint64_t>(MW_TRANS_ADDR_LEN));
    uint64_t outBufSize = outRowAlign * vlNum_ * sizeof(float);

    pipe_->InitBuffer(inputQue_, 1, tilingData_->inputQueSize);
    pipe_->InitBuffer(resQue1_, 1, tilingData_->resQue1Size);
    pipe_->InitBuffer(resQue2_, 1, tilingData_->resQue2Size);
    pipe_->InitBuffer(transBuf_, transBufSize);
    pipe_->InitBuffer(sumBuf_, sumBufSize);
    pipe_->InitBuffer(outBuf_, outBufSize);
    pipe_->InitBuffer(wStartBuf_, wBufSize);
    pipe_->InitBuffer(wKerSizeBuf_, wBufSize);
}

// =============================================================================
// Block parameter calculation
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::CalBlockPara(
    int64_t curBlockIdx, MultiWBlockParam& blockPara)
{
    blockPara.ncIdx = curBlockIdx / tilingData_->hoOuter;
    blockPara.ncNum = (blockPara.ncIdx == (tilingData_->ncOuter - 1)) ? tilingData_->ncTail : tilingData_->ncFactor;

    blockPara.hoIdx = curBlockIdx % tilingData_->hoOuter;
    blockPara.hoNum = (blockPara.hoIdx == (tilingData_->hoOuter - 1)) ? tilingData_->hoTail : tilingData_->hoFactor;
}

// =============================================================================
// CopyIn: load a batch of hiBatch contiguous H-rows for VL NC channels.
// UB layout [VL, hiBatch, wInAlign] in T. GM H-rows are contiguous (stride wIn);
// each block is auto-padded to wInAlign in UB (DataCopyPad), so blocks land at
// wInAlign spacing within one nc. NC dimension handled by LoopMode loop1.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::CopyInputBatch(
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
// Transpose helpers
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
template <typename U>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::TransposeB32(
    LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[MW_TRANS_ADDR_LEN];
    uint64_t srcList[MW_TRANS_ADDR_LEN];
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = MW_UB_BLOCK_SIZE / sizeof(U);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / MW_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = MW_TRANS_ADDR_LEN * sizeof(U) / MW_UB_BLOCK_SIZE;
        transDataParams.srcRepStride = MW_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < MW_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < MW_TRANS_LEN_B32; i++) {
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / MW_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < MW_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * MW_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < MW_TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * MW_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * MW_TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[MW_TRANS_ADDR_LEN];
    uint64_t srcList[MW_TRANS_ADDR_LEN];
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubAlignNum_;

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / MW_TRANS_ADDR_LEN;
        transDataParams.dstRepStride = MW_TRANS_ADDR_LEN * sizeof(T) / MW_UB_BLOCK_SIZE;
        transDataParams.srcRepStride = MW_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < MW_TRANS_ADDR_LEN; i++) {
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / MW_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < MW_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * MW_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * MW_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

// =============================================================================
// TransInputBatch: [VL, hiBatch*wInAlign] in inputQue_ → [hiBatch*wInAlign, VL] in transBuf_
//   Row hi of the transposed buffer starts at (hi*wInAlign)*VL.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::TransInputBatch(int64_t hiBatch)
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
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::CalWKernelInfo()
{
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    int32_t wOut = tilingData_->wOut;
    int64_t wIn = tilingData_->wIn;
    int64_t wOutDim = tilingData_->wOut;
    uint16_t vfLen = MW_V_REG_SIZE / sizeof(int32_t);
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
// ClearOutBuf: zero out the accumulator region of outBuf [hoNum*wOutAlign, VL] float.
//   outBuf doubles as the per-Ho accumulator: input row hi is loaded once and its
//   W-reduced contribution is added into outBuf[ho] for every Ho whose H window
//   covers hi (H-row reuse for H-upsampling).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::ClearOutBuf()
{
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    uint32_t totalCount = static_cast<uint32_t>(tilingData_->hoFactor) * wOutAlign_ * vlNum_;
    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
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
// AccumulateW: for one transposed H row (at rowOffset = hi*wInAlign), for each wo
//   sum input[rowOffset + wStart : +wEnd] into outBuf[hoLocal segment][wo*VL].
// Input: transBuf_ has [hiBatch*wInAlign, VL] in T (batched, transposed)
// Output: outBuf_ [hoNum*wOutAlign, VL] float; segment hoLocal is this Ho's
//   accumulator (accumulated across all input rows covering it by the caller).
// =============================================================================
// Accumulate: for each Wo, sum its W window into outBuf segment. Scalar W-kernel
// indices are read directly from UB pointers inside __VEC_SCOPE__ (legal,
// mirroring SmallKernel CalAvg's hKerSizeAddr[idx] usage). Stack-array dynamic
// indexing is NOT allowed in the scope (causes "Unsupported Inst must be hoisted").
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::AccumulateW(int64_t rowOffset, int64_t hoLocal)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint32_t outBase = static_cast<uint32_t>(hoLocal) * wOutAlign_ * vlNum_;
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);

    // Scalar W-kernel indices are read directly from UB pointers inside the
    // vector scope (legal, mirroring SmallKernel CalAvg). The V_S sync between
    // CalWKernelInfo and this loop is done once in ProcessOneBlock. One scope
    // covers all Wo to amortize scope start/stop overhead.
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);
            uint32_t sumOffset = outBase + static_cast<uint32_t>(wo) * vlNum_;

            // Load current accumulator and add kernelW W-window elements
            MicroAPI::DataCopy(sumReg, outAddr + sumOffset);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }
            MicroAPI::DataCopy(outAddr + sumOffset, sumReg, preg);

            // Handle NC_FACTOR_128 (fp16/bf16 with double VL): second half-register
            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::DataCopy(sumReg, outAddr + sumOffset + vfLenFp32);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                MicroAPI::DataCopy(outAddr + sumOffset + vfLenFp32, sumReg, preg);
            }
        }
    }
}

// =============================================================================
// WReduceAndScatter: fused W pre-reduction + scatter to multiple Ho.
//   For each wo, compute W-reduction in register, then immediately scatter
//   to all hoCount Ho outputs starting from hoStart. Keeps sumReg in register
//   across Ho iterations, eliminating redundant LoadOneTensorForDtypeT calls
//   when multiple Ho share the same input row (H upsampling).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::WReduceAndScatter(
    int64_t rowOffset, int64_t hoStart, int64_t hoCount)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wStartLocal = wStartBuf_.Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ T* inputAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
    uint32_t rowBase = static_cast<uint32_t>(rowOffset);
    uint16_t woNum = static_cast<uint16_t>(tilingData_->wOut);
    uint16_t hoCnt = static_cast<uint16_t>(hoCount);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

        for (uint16_t wo = 0; wo < woNum; wo++) {
            uint32_t baseOffset = (rowBase + static_cast<uint32_t>(wStartAddr[wo])) * vlNum_;
            uint16_t kernelW = static_cast<uint16_t>(wKerSizeAddr[wo]);

            // W-reduction: sum kernelW input elements into sumReg
            MicroAPI::Duplicate(sumReg, 0.0f);
            for (uint16_t k = 0; k < kernelW; k++) {
                uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_;
                ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                MicroAPI::Add(sumReg, sumReg, inputReg, preg);
            }

            // Scatter: add sumReg (kept in register) to all Ho positions
            for (uint16_t j = 0; j < hoCnt; j++) {
                uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) *
                                     wOutAlign_ * vlNum_ + static_cast<uint32_t>(wo) * vlNum_;
                MicroAPI::DataCopy(outReg, outAddr + outOffset);
                MicroAPI::Add(outReg, outReg, sumReg, preg);
                MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
            }

            if constexpr (NC_FACTOR == TPL_NC_FACTOR_128) {
                MicroAPI::Duplicate(sumReg, 0.0f);
                for (uint16_t k = 0; k < kernelW; k++) {
                    uint32_t inputOffset = baseOffset + static_cast<uint32_t>(k) * vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(inputAddr, inputReg, preg, inputOffset);
                    MicroAPI::Add(sumReg, sumReg, inputReg, preg);
                }
                for (uint16_t j = 0; j < hoCnt; j++) {
                    uint32_t outOffset = (static_cast<uint32_t>(hoStart) + static_cast<uint32_t>(j)) *
                                         wOutAlign_ * vlNum_ + static_cast<uint32_t>(wo) * vlNum_ + vfLenFp32;
                    MicroAPI::DataCopy(outReg, outAddr + outOffset);
                    MicroAPI::Add(outReg, outReg, sumReg, preg);
                    MicroAPI::DataCopy(outAddr + outOffset, outReg, preg);
                }
            }
        }
    }
}

// =============================================================================
// CalAvgOneHo: in-place divide outBuf segment hoLocal by (kernelH * kernelW[wo]).
//   The accumulator already lives in outBuf (filled by AccumulateW across rows).
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::CalAvgOneHo(int64_t kernelH, int64_t hoLocal)
{
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.Get<int32_t>();

    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();

    uint32_t vfLenFp32 = MW_V_REG_SIZE / sizeof(float);
    uint32_t outBaseOffset = static_cast<uint32_t>(hoLocal) * wOutAlign_ * vlNum_;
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
            MicroAPI::Cast<float, int32_t, mwCastTraitI32F32>(divisorCastReg, divisorReg, calMask);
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
// TransOut: outBuf_ [hoNum*wOutAlign, VL] float → resQue1_ [VL, hoNum*wOutAlign]
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::TransOut(int64_t hoNum)
{
    int64_t rowNum = hoNum * wOutAlign_;
    uint64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), MW_TRANS_ADDR_LEN);

    LocalTensor<float> srcLocal = outBuf_.Get<float>();
    LocalTensor<float> dstLocal = resQue1_.AllocTensor<float>();
    TransposeB32<float>(dstLocal, srcLocal, rowNumAlign, vlNum_);
    resQue1_.EnQue(dstLocal);
}

// =============================================================================
// CopyOut: write [VL, hoNum*wOutAlign] from resQue1_ to GM
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::CopyOut(
    int64_t ncIdx, int64_t ncNum, int64_t hoGlobal, int64_t hoNum)
{
    uint64_t hwOutStride = ops::CeilAlign(
        static_cast<uint64_t>(hoNum * wOutAlign_), static_cast<uint64_t>(MW_TRANS_ADDR_LEN));
    int64_t ncBase = ncIdx * tilingData_->ncFactor;

    LocalTensor<float> resOutLocal = resQue1_.DeQue<float>();

    // Per-Ho copy (blockCount=1): the cross-Ho gap (wOutAlign-wOut) floats cannot be expressed
    // via UB-side srcStride (datablock-granular), so each Ho row is copied separately at
    // src offset ho*wOutAlign. The nc/VL dimension is handled by LoopMode loop1.
    DataCopyExtParams valueParams;
    valueParams.blockCount = 1;
    valueParams.blockLen = static_cast<uint32_t>(tilingData_->wOut * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = 0;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncNum;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = hwOutStride * sizeof(T);
    loopModeParams.loop2SrcStride = 0;
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = 0;

    if constexpr (IsSameType<T, float>::value) {
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        for (int64_t ho = 0; ho < hoNum; ho++) {
            int64_t yOff = ncBase * outHW_ + (hoGlobal + ho) * tilingData_->wOut;
            uint64_t srcOff = static_cast<uint64_t>(ho) * wOutAlign_;
            DataCopyPad(yGm_[yOff], resOutLocal[srcOff], valueParams);
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else {
        LocalTensor<T> castOutLocal = resQue2_.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(castOutLocal, resOutLocal, RoundMode::CAST_NONE, ncNum * hwOutStride);
        } else {
            Cast(castOutLocal, resOutLocal, RoundMode::CAST_RINT, ncNum * hwOutStride);
        }
        resQue2_.EnQue(castOutLocal);
        castOutLocal = resQue2_.DeQue<T>();
        SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
        for (int64_t ho = 0; ho < hoNum; ho++) {
            int64_t yOff = ncBase * outHW_ + (hoGlobal + ho) * tilingData_->wOut;
            uint64_t srcOff = static_cast<uint64_t>(ho) * wOutAlign_;
            DataCopyPad(yGm_[yOff], castOutLocal[srcOff], valueParams);
        }
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        resQue2_.FreeTensor(castOutLocal);
    }
    resQue1_.FreeTensor(resOutLocal);
}

// =============================================================================
// ProcessOneBlock: process one (ncIdx, hoIdx) block.
//   hi-outer loop: each input H-row in the block's covered range is CopyIn'd
//   exactly once (no repeated loads for H-upsampling), and its W-reduced
//   contribution is accumulated into outBuf segment(s) for every Ho whose H
//   window covers that row. A sliding hoCursor keeps the row->Ho mapping at
//   O(hiRange + hoNum) using the monotonicity of StartIndex/EndIndex.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::ProcessOneBlock(
    const MultiWBlockParam& blockPara)
{
    int64_t ncIdx = blockPara.ncIdx;
    int64_t ncNum = blockPara.ncNum;
    int64_t hoGlobalStart = blockPara.hoIdx * tilingData_->hoFactor;
    int64_t hoNum = blockPara.hoNum;
    int64_t hIn = tilingData_->hIn;
    int64_t hOut = tilingData_->hOut;

    // W kernel info is W-only (independent of ncIdx/hoIdx), computed once in
    // Process() before the block loop. Clear all per-Ho accumulators in outBuf.
    ClearOutBuf();

    // H-row range covered by this block's Ho outputs (StartIndex of first Ho .. EndIndex of last Ho).
    int64_t hiMin = (hoGlobalStart * hIn) / hOut;
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;  // exclusive

    // Sliding lower bound of Ho that may still cover the current input row.
    int64_t hoCursor = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += tilingData_->hiFactor) {
        int64_t hiBatch = tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }
        CopyInputBatch(ncIdx, ncNum, hiBase, hiBatch);
        TransInputBatch(hiBatch);

        for (int64_t hiOff = 0; hiOff < hiBatch; hiOff++) {
            int64_t hi = hiBase + hiOff;

            // Drop Ho whose H window has fully ended at or before hi (monotonic, permanent).
            while (hoCursor < hoNum) {
                int64_t hoGlobal = hoGlobalStart + hoCursor;
                int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
                if (hEnd <= hi) {
                    hoCursor++;
                } else {
                    break;
                }
            }

            // Accumulate this row into every Ho (from hoCursor) whose window starts at/before hi.
            // For ho >= hoCursor, hEnd(ho) > hi already holds, so hStart(ho) <= hi means coverage.
            // When H upsampling (hOut>hIn), multiple Ho share the same hi; use WReduceAndScatter
            // to do W-reduction once and scatter the result, avoiding redundant fp16/bf16->fp32 casts.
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
                WReduceAndScatter(hiOff * wInAlign_, hoScatterStart, hoScatterCount);
            } else if (hoScatterCount == 1) {
                AccumulateW(hiOff * wInAlign_, hoScatterStart);
            }
        }
    }

    // Compute average in-place for each Ho segment of outBuf.
    for (int64_t hoLocal = 0; hoLocal < hoNum; hoLocal++) {
        int64_t hoGlobal = hoGlobalStart + hoLocal;
        int64_t hStart = (hoGlobal * hIn) / hOut;
        int64_t hEnd = ((hoGlobal + 1) * hIn + hOut - 1) / hOut;
        int64_t kernelH = hEnd - hStart;
        CalAvgOneHo(kernelH, hoLocal);
    }

    // Transpose and CopyOut all hoNum rows at once
    TransOut(hoNum);
    CopyOut(ncIdx, ncNum, hoGlobalStart, hoNum);
}

// =============================================================================
// Process: main entry point
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dMultiW<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }

    // W kernel info (wStart/wKerSize) depends only on wIn/wOut, not on the block
    // index, so compute it once here before the block loop. The single V_S sync
    // makes the vector-written indices visible to the scalar reads in
    // AccumulateW/CalAvgOneHo for all blocks (which only read these buffers).
    CalWKernelInfo();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    MultiWBlockParam blockPara;
    for (int64_t curIdx = startBlockIdx_; curIdx < endBlockIdx_; curIdx++) {
        CalBlockPara(curIdx, blockPara);
        ProcessOneBlock(blockPara);
    }
}

} // namespace AdaptivePool2dMultiWNamespace
#endif // ADAPTIVE_AVG_POOL2D_MULTI_W_H_