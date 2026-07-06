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
 * \file adaptive_avg_pool2d_split_w.h
 * \brief SplitW template: optimized for downsampling with large kernel windows
 *        (wOut<=wIn && hOut<=hIn, kernelH*kernelW>=128). wIn is small enough that
 *        whole input H-rows are loaded; the W-window per output is reduced by the
 *        inner k<kernelW accumulate loop, so arbitrarily large kernels are handled
 *        without the SmallKernel kernel<128 restriction (which would otherwise fall
 *        through to the slow scalar BigKernel path).
 */

#ifndef ADAPTIVE_AVG_POOL2D_SPLIT_W_H_
#define ADAPTIVE_AVG_POOL2D_SPLIT_W_H_

#include "adaptive_avg_pool2d_pooling_base.h"

namespace AdaptivePool2dSplitWNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;
using namespace AdaptiveAvgPool2dPoolingBaseNs;

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dSplitW
    : protected AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitWTilingData> {
    using Base = AdaptiveAvgPool2dPoolingBase<T, ID_T, NC_FACTOR, AdaptivePool2dSplitWTilingData>;
public:
    __aicore__ inline AdaptiveAvgPool2dSplitW(const AdaptivePool2dSplitWTilingData* tilingData, TPipe* pipe)
        : Base(tilingData, pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void AccumulateW(int64_t rowOffset, int64_t hoLocal);
    __aicore__ inline void ProcessOneBlock(const BlockParam& blockPara);
};

// =============================================================================
// Init
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitW<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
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
}

// =============================================================================
// AccumulateW: for one transposed H row (at rowOffset = hi*wInAlign), for each wo
//   sum input[rowOffset + wStart : +wEnd] into outBuf[hoLocal segment][wo*VL].
//   The inner k<kernelW loop handles arbitrarily large downsampling W windows.
//   Scalar W-kernel indices are read directly from UB pointers inside the vector
//   scope (legal; stack-array dynamic indexing would trigger "Unsupported Inst
//   must be hoisted").
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitW<T, ID_T, NC_FACTOR>::AccumulateW(int64_t rowOffset, int64_t hoLocal)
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
// ProcessOneBlock: process one (ncIdx, hoIdx) block.
// =============================================================================
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dSplitW<T, ID_T, NC_FACTOR>::ProcessOneBlock(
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
    int64_t hiMax = ((hoGlobalStart + hoNum) * hIn + hOut - 1) / hOut;  // exclusive

    int64_t hoCursor = 0;

    for (int64_t hiBase = hiMin; hiBase < hiMax; hiBase += this->tilingData_->hiFactor) {
        int64_t hiBatch = this->tilingData_->hiFactor;
        if (hiBase + hiBatch > hiMax) {
            hiBatch = hiMax - hiBase;
        }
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

            for (int64_t hoLocal = hoCursor; hoLocal < hoNum; hoLocal++) {
                int64_t hoGlobal = hoGlobalStart + hoLocal;
                int64_t hStart = (hoGlobal * hIn) / hOut;
                if (hStart <= hi) {
                    AccumulateW(hiOff * this->wInAlign_, hoLocal);
                } else {
                    break;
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
__aicore__ inline void AdaptiveAvgPool2dSplitW<T, ID_T, NC_FACTOR>::Process()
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

} // namespace AdaptivePool2dSplitWNamespace
#endif // ADAPTIVE_AVG_POOL2D_SPLIT_W_H_
