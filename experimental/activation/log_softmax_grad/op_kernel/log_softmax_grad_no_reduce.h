/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_no_reduce.h
 * \brief
 */
#ifndef __LOG_SOFTMAX_GRAD_NO_REDUCE_H__
#define __LOG_SOFTMAX_GRAD_NO_REDUCE_H__

#include "log_softmax_grad_base.h"

namespace NsLogSoftmaxGrad {

template <typename T>
class LogSoftmaxGradNoReduce : public LogSoftmaxGradBase<T> {
public:
    __aicore__ inline LogSoftmaxGradNoReduce() = default;

    __aicore__ inline void Init(LogSoftmaxGradTilingData& tiling, TPipe* pipePtr) {
        this->BaseInit(tiling);
        pipePtr_ = pipePtr;
        auto singleBufSize = this->ubMaxElems_ * sizeof(float);
        pipePtr_->InitBuffer(inQueDy_, DOUBLE_BUF, singleBufSize);
        pipePtr_->InitBuffer(inQueX_, DOUBLE_BUF, singleBufSize);
        pipePtr_->InitBuffer(outQueZ_, DOUBLE_BUF, singleBufSize);

        copyParams_.blockCount = DEFAULT_DATA_COPY_NBURST;
        copyParams_.srcStride = DEFAULT_DATA_COPY_STRIDE;
        copyParams_.dstStride = DEFAULT_DATA_COPY_STRIDE;
    }

    __aicore__ inline void Process(GM_ADDR dy, GM_ADDR x, GM_ADDR z) {
        uint64_t blockNum = GetBlockNum();
        uint64_t blockIdx = GetBlockIdx();
        uint64_t jumpStride = this->ubMaxElems_ * blockNum;
        this->dyGM_.SetGlobalBuffer((__gm__ T*)dy, this->totalElems_);
        this->xGM_.SetGlobalBuffer((__gm__ T*)x, this->totalElems_);
        this->zGM_.SetGlobalBuffer((__gm__ T*)z, this->totalElems_);
        for (uint64_t i = blockIdx * this->ubMaxElems_; i < this->totalElems_; i += jumpStride) {
            uint64_t procNum = this->GetMin(this->totalElems_ - i, this->ubMaxElems_);
            copyParams_.blockLen = procNum * sizeof(T);
            CopyInDy(i, procNum);
            CopyInX(i, procNum);
            Compute(procNum);
            CopyOutZ(i, procNum);
        }
    }

private:
    __aicore__ inline void CopyInDy(uint64_t offset, uint64_t count) {
        LocalTensor<float> dyFloatIn = inQueDy_.AllocTensor<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> dyIn = dyFloatIn.ReinterpretCast<T>()[this->ubMaxElems_];
            DataCopyPad(dyIn, this->dyGM_[offset], copyParams_, this->padParams_);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(evtId);
            WaitFlag<HardEvent::MTE2_V>(evtId);
            Cast(dyFloatIn, dyIn, RoundMode::CAST_NONE, count);
        } else {
            DataCopyPad(dyFloatIn, this->dyGM_[offset], copyParams_, this->padParams_);
        }

        inQueDy_.EnQue(dyFloatIn);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint64_t count) {
        LocalTensor<float> xFloatIn = inQueX_.AllocTensor<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> xIn = xFloatIn.ReinterpretCast<T>()[this->ubMaxElems_];
            DataCopyPad(xIn, this->xGM_[offset], copyParams_, this->padParams_);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(evtId);
            WaitFlag<HardEvent::MTE2_V>(evtId);
            Cast(xFloatIn, xIn, RoundMode::CAST_NONE, count);
        } else {
            DataCopyPad(xFloatIn, this->xGM_[offset], copyParams_, this->padParams_);
        }
        inQueX_.EnQue(xFloatIn);
    }

    __aicore__ inline void CopyOutZ(uint64_t offset, uint64_t count) {
        LocalTensor<float> zFloatOut = outQueZ_.DeQue<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> zOut = zFloatOut.ReinterpretCast<T>();
            Cast(zOut, zFloatOut, RoundMode::CAST_RINT, count);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(evtId);
            WaitFlag<HardEvent::V_MTE3>(evtId);
            DataCopyPad(this->zGM_[offset], zOut, copyParams_);
        } else {
            DataCopyPad(this->zGM_[offset], zFloatOut, copyParams_);
        }
        outQueZ_.FreeTensor(zFloatOut);
    }

    __aicore__ inline void Compute(uint64_t count) {
        LocalTensor<float> x = inQueX_.DeQue<float>();
        LocalTensor<float> dy = inQueDy_.DeQue<float>();
        LocalTensor<float> z = outQueZ_.AllocTensor<float>();
        Exp(x, x, count);
        Mul(x, dy, x, count);
        Sub(z, dy, x, count);
        inQueX_.FreeTensor(x);
        inQueDy_.FreeTensor(dy);
        outQueZ_.EnQue(z);
    }

private:
    TPipe* pipePtr_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueDy_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueX_;
    TQue<QuePosition::VECOUT, DOUBLE_BUF> outQueZ_;

    DataCopyExtParams copyParams_;
};

}  // namespace NsLogSoftmaxGrad
#endif  // __LOG_SOFTMAX_GRAD_NO_REDUCE_H__