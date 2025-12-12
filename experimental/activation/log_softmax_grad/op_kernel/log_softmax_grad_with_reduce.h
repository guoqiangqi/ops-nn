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
 * \file log_softmax_grad_with_reduce.h
 * \brief
 */
#ifndef __LOG_SOFTMAX_GRAD_WITH_REDUCE_H__
#define __LOG_SOFTMAX_GRAD_WITH_REDUCE_H__

#include "log_softmax_grad_base.h"

namespace NsLogSoftmaxGrad {

template <typename T>
class LogSoftmaxGradWithReduce : public LogSoftmaxGradBase<T> {
public:
    __aicore__ inline LogSoftmaxGradWithReduce() = default;

    __aicore__ inline void Init(LogSoftmaxGradTilingData& tiling, TPipe* pipePtr) {
        this->BaseInit(tiling);
        pipePtr_ = pipePtr;
        auto singleBufSize = this->ubMaxElems_ * sizeof(float);
        pipePtr_->InitBuffer(inQueDy_, DOUBLE_BUF, singleBufSize);
        pipePtr_->InitBuffer(inQueX_, DOUBLE_BUF, singleBufSize);
        pipePtr_->InitBuffer(outQueZ_, DOUBLE_BUF, singleBufSize);
        pipePtr_->InitBuffer(tempBuf_, singleBufSize);
        t1_ = tempBuf_.Get<float>();

        dim2Bytes_ = this->mergedDim2_ * sizeof(T);
        copyInParams_.dstStride = DEFAULT_DATA_COPY_STRIDE;
        copyOutParams_.srcStride = DEFAULT_DATA_COPY_STRIDE;
    }

    __aicore__ inline void Process(GM_ADDR dy, GM_ADDR x, GM_ADDR z) {
        uint64_t blockNum = GetBlockNum();
        uint64_t blockIdx = GetBlockIdx();

        uint64_t dim0Avg = this->mergedDim0_ / blockNum;
        uint64_t dim0Mod = this->mergedDim0_ - dim0Avg * blockNum;
        uint64_t procNum = blockIdx < dim0Mod ? (dim0Avg + 1) : dim0Avg;
        uint64_t dim0Start = blockIdx < dim0Mod ? (procNum * blockIdx) : (procNum * blockIdx + dim0Mod);
        uint64_t dim0End = dim0Start + procNum;
        uint64_t dim0Stride = this->mergedDim1_ * this->mergedDim2_;
        __gm__ T* dyAddrOffset = (__gm__ T*)dy + dim0Start * dim0Stride;
        __gm__ T* xAddrOffset = (__gm__ T*)x + dim0Start * dim0Stride;
        __gm__ T* zAddrOffset = (__gm__ T*)z + dim0Start * dim0Stride;

        printf("[kernel_log]dim0Start:%lu, dim0End:%lu\n", dim0Start, dim0End);
        for (uint64_t i = dim0Start; i < dim0End; i++) {
            this->dyGM_.SetGlobalBuffer(dyAddrOffset, dim0Stride);
            this->xGM_.SetGlobalBuffer(xAddrOffset, dim0Stride);
            this->zGM_.SetGlobalBuffer(zAddrOffset, dim0Stride);
            uint64_t dim2Offset = 0;

            copyInParams_.blockLen = this->dim2Tile_ * sizeof(T);
            copyInParams_.srcStride = dim2Bytes_ - copyInParams_.blockLen;
            copyOutParams_.blockLen = copyInParams_.blockLen;
            copyOutParams_.dstStride = copyInParams_.srcStride;
            for (uint64_t j = 0; j < this->dim2LoopTime_; j++) {
                ProcPartialDim2(dim2Offset, this->dim2Tile_);
                dim2Offset += this->dim2Tile_;
            }
            copyInParams_.blockLen = this->dim2Remained_ * sizeof(T);
            copyInParams_.srcStride = dim2Bytes_ - copyInParams_.blockLen;
            copyOutParams_.blockLen = copyInParams_.blockLen;
            copyOutParams_.dstStride = copyInParams_.srcStride;
            if (this->dim2Remained_) {
                ProcPartialDim2(dim2Offset, this->dim2Remained_);
            }
            dyAddrOffset += dim0Stride;
            xAddrOffset += dim0Stride;
            zAddrOffset += dim0Stride;
        }
    }

private:
    __aicore__ inline void CopyInDy(uint64_t offset, uint64_t h, uint64_t wAlign) {
        LocalTensor<float> dyFloatIn = inQueDy_.AllocTensor<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> dyIn = dyFloatIn.ReinterpretCast<T>()[this->ubMaxElems_];
            DataCopyPad(dyIn, this->dyGM_[offset], copyInParams_, this->padParams_);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(evtId);
            WaitFlag<HardEvent::MTE2_V>(evtId);
            Cast(dyFloatIn, dyIn, RoundMode::CAST_NONE, h * wAlign);
        } else {
            DataCopyPad(dyFloatIn, this->dyGM_[offset], copyInParams_, this->padParams_);
        }
        inQueDy_.EnQue(dyFloatIn);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint64_t h, uint64_t wAlign) {
        LocalTensor<float> xFloatIn = inQueX_.AllocTensor<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> xIn = xFloatIn.ReinterpretCast<T>()[this->ubMaxElems_];
            DataCopyPad(xIn, this->xGM_[offset], copyInParams_, this->padParams_);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(evtId);
            WaitFlag<HardEvent::MTE2_V>(evtId);
            Cast(xFloatIn, xIn, RoundMode::CAST_NONE, h * wAlign);
        } else {
            DataCopyPad(xFloatIn, this->xGM_[offset], copyInParams_, this->padParams_);
        }
        inQueX_.EnQue(xFloatIn);
    }

    __aicore__ inline void CopyOutZ(uint64_t offset, uint64_t h, uint64_t wAlign) {
        LocalTensor<float> zFloatOut = outQueZ_.DeQue<float>();
        if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
            LocalTensor<T> zOut = zFloatOut.ReinterpretCast<T>();
            Cast(zOut, zFloatOut, RoundMode::CAST_RINT, h * wAlign);
            int32_t evtId = static_cast<int32_t>(pipePtr_->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(evtId);
            WaitFlag<HardEvent::V_MTE3>(evtId);
            DataCopyPad(this->zGM_[offset], zOut, copyOutParams_);
        } else {
            DataCopyPad(this->zGM_[offset], zFloatOut, copyOutParams_);
        }
        outQueZ_.FreeTensor(zFloatOut);
    }

    __aicore__ inline void ProcPartialDim2(uint64_t dim2Offset, uint64_t w) {
        uint64_t dim1Offset = dim2Offset;
        constexpr uint64_t elemsPerBlock = BLOCK_SIZE / sizeof(T);
        uint64_t wAlign = AlignUp(w, elemsPerBlock);
        uint64_t calcElems = this->dim1Tile_ * wAlign;
        uint64_t tempStride = this->dim1Tile_ * this->mergedDim2_;
        Duplicate(t1_, float(0.0), calcElems);
        copyInParams_.blockCount = this->dim1Tile_;
        copyOutParams_.blockCount = copyInParams_.blockCount;
        printf("[kernel_log]dim2Offset:%lu, w:%lu, wAlign:%lu, calcElems:%lu, tempStride:%lu\n", dim2Offset, w, wAlign,
               calcElems, tempStride);
        for (uint64_t i = 0; i < this->dim1LoopTime_; i++) {
            CopyInDy(dim1Offset, this->dim1Tile_, wAlign);
            LocalTensor<float> dy = inQueDy_.DeQue<float>();
            DumpTensor(dy, 111, calcElems);
            Add(t1_, t1_, dy, calcElems);
            inQueDy_.FreeTensor(dy);
            dim1Offset += tempStride;
        }
        copyInParams_.blockCount = this->dim1Remained_;
        copyOutParams_.blockCount = copyInParams_.blockCount;
        if (this->dim1Remained_) {
            CopyInDy(dim1Offset, this->dim1Remained_, wAlign);
            LocalTensor<float> dy = inQueDy_.DeQue<float>();
            calcElems = this->dim1Remained_ * wAlign;
            Add(t1_, t1_, dy, calcElems);
            inQueDy_.FreeTensor(dy);
        }
        TransAndReduceDy(this->dim1Tile_, w, wAlign);
        dim1Offset = dim2Offset;
        copyInParams_.blockCount = this->dim1Tile_;
        copyOutParams_.blockCount = copyInParams_.blockCount;
        for (uint64_t i = 0; i < this->dim1LoopTime_; i++) {
            CopyInDy(dim1Offset, this->dim1Tile_, wAlign);
            CopyInX(dim1Offset, this->dim1Tile_, wAlign);
            Compute(this->dim1Tile_, wAlign);
            CopyOutZ(dim1Offset, this->dim1Tile_, wAlign);
            dim1Offset += tempStride;
        }
        copyInParams_.blockCount = this->dim1Remained_;
        copyOutParams_.blockCount = copyInParams_.blockCount;
        if (this->dim1Remained_) {
            CopyInDy(dim1Offset, this->dim1Remained_, wAlign);
            CopyInX(dim1Offset, this->dim1Remained_, wAlign);
            Compute(this->dim1Remained_, wAlign);
            CopyOutZ(dim1Offset, this->dim1Remained_, wAlign);
        }
    }

    __aicore__ inline void TransAndReduceDy(uint64_t h, uint64_t w, uint64_t wAlign) {
        TransDataTo5HDParams transParams;
        constexpr uint8_t ARR_LEN = 16;
        constexpr uint64_t elemsPerBlock = BLOCK_SIZE / sizeof(float);
        constexpr uint64_t elemsPerRepeat = REPEAT_SIZE / sizeof(float);
        uint64_t hAlign = AlignUp(h, ARR_LEN);
        transParams.repeatTimes = static_cast<uint8_t>(hAlign / ARR_LEN);
        if (transParams.repeatTimes != 1) {
            auto tempVal = ARR_LEN / elemsPerBlock;
            transParams.srcRepStride = tempVal * wAlign;
            transParams.dstRepStride = tempVal;
        } else {
            transParams.srcRepStride = 0;
            transParams.dstRepStride = 0;
        }

        LocalTensor<float> dyIn = inQueDy_.AllocTensor<float>();
        uint64_t srcLocalList[ARR_LEN];
        uint64_t dstLocalList[ARR_LEN];
        for (uint64_t wOffset = 0; wOffset < wAlign; wOffset += elemsPerBlock) {
            for (int i = 0; i < ARR_LEN; i++) {
                srcLocalList[i] = t1_.GetPhyAddr(wOffset + i * wAlign);
            }
            auto tempOffset = wOffset * hAlign;
            for (int i = 0; i < ARR_LEN; i += 2) {
                dstLocalList[i] = dyIn.GetPhyAddr(tempOffset);
                dstLocalList[i + 1] = dyIn.GetPhyAddr(tempOffset + 8);
                tempOffset += hAlign;
            }
            TransDataTo5HD<float>(dstLocalList, srcLocalList, transParams);
        }
        DumpTensor(dyIn, 222, h * wAlign);
        uint64_t loopTime = h / elemsPerRepeat;
        uint64_t remained = h - loopTime * elemsPerRepeat;
        uint64_t srcOffset = 0;
        uint64_t hAlignBlkCnt = hAlign / elemsPerBlock;
        printf("[kernel_log]TransAndReduceDy, h:%lu, hAlign:%lu, loopTime:%lu, remained:%lu\n", h, hAlign, loopTime,
               remained);
        Duplicate(t1_, float(0.0), wAlign);
        for (uint64_t i = 0; i < loopTime; i++) {
            WholeReduceSum(t1_[wAlign], dyIn[srcOffset], static_cast<int32_t>(elemsPerRepeat), static_cast<int32_t>(w),
                           1, 1, hAlignBlkCnt);
            srcOffset += elemsPerRepeat;
            Add(t1_, t1_, t1_[wAlign], wAlign);
        }
        if (remained) {
            WholeReduceSum(t1_[wAlign], dyIn[srcOffset], static_cast<int32_t>(remained), static_cast<int32_t>(w), 1, 1,
                           hAlignBlkCnt);
            Add(t1_, t1_, t1_[wAlign], wAlign);
        }
        inQueDy_.FreeTensor(dyIn);
    }

    __aicore__ inline void Compute(uint64_t h, uint64_t wAlign) {
        uint64_t calcNum = h * wAlign;
        LocalTensor<float> x = inQueX_.DeQue<float>();
        DumpTensor(x, 333, calcNum);
        Exp(x, x, calcNum);
        constexpr uint64_t elemsPerBlock = BLOCK_SIZE / sizeof(float);
        constexpr uint64_t elemsPerRepeat = REPEAT_SIZE / sizeof(float);
        uint8_t wAlignBlkCnt = static_cast<uint8_t>(wAlign / elemsPerBlock);
        uint64_t loopTime = wAlign / elemsPerRepeat;
        uint64_t remained = wAlign - loopTime * elemsPerRepeat;
        uint64_t offset = 0;
        DumpTensor(t1_, 444, wAlign);
        DumpTensor(x, 555, calcNum);
        printf("[kernel_log]Compute, h:%lu, wAlign:%lu, loopTime:%lu, remained:%lu\n", h, wAlign, loopTime, remained);
        for (uint64_t i = 0; i < loopTime; i++) {
            Mul(x[offset], t1_[offset], x[offset], elemsPerRepeat, h, {1, 1, 1, wAlignBlkCnt, 0, wAlignBlkCnt});
            offset += elemsPerRepeat;
        }
        if (remained) {
            Mul(x[offset], t1_[offset], x[offset], remained, h, {1, 1, 1, wAlignBlkCnt, 0, wAlignBlkCnt});
        }
        DumpTensor(x, 666, calcNum);

        LocalTensor<float> dy = inQueDy_.DeQue<float>();
        LocalTensor<float> z = outQueZ_.AllocTensor<float>();
        Sub(z, dy, x, calcNum);
        inQueX_.FreeTensor(x);
        inQueDy_.FreeTensor(dy);
        outQueZ_.EnQue(z);
    }

private:
    TPipe* pipePtr_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueDy_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueX_;
    TQue<QuePosition::VECOUT, DOUBLE_BUF> outQueZ_;
    TBuf<QuePosition::VECCALC> tempBuf_;
    LocalTensor<float> t1_;
    DataCopyExtParams copyInParams_;
    DataCopyExtParams copyOutParams_;

    uint64_t dim2Bytes_;
};

}  // namespace NsLogSoftmaxGrad
#endif  // __LOG_SOFTMAX_GRAD_WITH_REDUCE_H__