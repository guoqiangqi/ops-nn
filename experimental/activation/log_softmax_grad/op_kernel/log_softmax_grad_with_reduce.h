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
        dim2Bytes_ = this->mergedDim2_ * sizeof(T);

        auto singleBufSize = this->ubMaxElems_ * sizeof(float);
        pipePtr->InitBuffer(inQueDy_, DOUBLE_BUF, singleBufSize);
        pipePtr->InitBuffer(inQueX_, SINGLE_BUF, singleBufSize);
        pipePtr->InitBuffer(outQueZ_, SINGLE_BUF, singleBufSize);
        pipePtr->InitBuffer(tempBuf_, singleBufSize);
        t1 = tempBuf_.Get<float>();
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
        __gm__ T* dyAddrOffset = (__gm__ T*)dy;
        __gm__ T* xAddrOffset = (__gm__ T*)x;
        __gm__ T* zAddrOffset = (__gm__ T*)z;

        printf("dim0Start:%lu, dim0End:%lu\n", dim0Start, dim0End);
        for (uint64_t i = dim0Start; i < dim0End; i++) {
            this->dyGM_.SetGlobalBuffer(dyAddrOffset, dim0Stride);
            this->xGM_.SetGlobalBuffer(xAddrOffset, dim0Stride);
            this->zGM_.SetGlobalBuffer(zAddrOffset, dim0Stride);
            uint64_t dim2Offset = 0;

            this->copyParams_.blockLen = this->dim2Tile_ * sizeof(float);
            this->copyParams_.srcStride = dim2Bytes_ - this->copyParams_.blockLen;
            for (uint64_t j = 0; j < this->dim2LoopTime_; j++) {
                ProcPartialDim2(dim2Offset, this->dim2Tile_);
                dim2Offset += this->dim2Tile_;
            }
            this->copyParams_.blockLen = this->dim2Remained_ * sizeof(float);
            this->copyParams_.srcStride = dim2Bytes_ - this->copyParams_.blockLen;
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
#if defined(ORIG_DTYPE_INPUT_DY) && ORIG_DTYPE_INPUT_DY != DT_FLOAT
        LocalTensor<T> dyIn = dyFloatIn.ReinterpretCast<T>();
        DataCopyPad(dyIn[this->ubMaxElems_], this->dyGM_[offset], this->copyParams_, this->padParams_);
        Cast(dyFloatIn, dyIn, RoundMode::CAST_NONE, h * wAlign);
#else
        DataCopyPad(dyFloatIn, this->dyGM_[offset], this->copyParams_, this->padParams_);
#endif
        inQueDy_.EnQue(dyFloatIn);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint64_t h, uint64_t wAlign) {
        LocalTensor<float> xFloatIn = inQueX_.AllocTensor<float>();
#if defined(ORIG_DTYPE_INPUT_DY) && ORIG_DTYPE_INPUT_DY != DT_FLOAT
        LocalTensor<T> xIn = xFloatIn.ReinterpretCast<T>();
        DataCopyPad(xIn[this->ubMaxElems_], this->xGM_[offset], this->copyParams_, this->padParams_);
        Cast(xFloatIn, xIn, RoundMode::CAST_NONE, h * wAlign);
#else
        DataCopyPad(xFloatIn, this->xGM_[offset], this->copyParams_, this->padParams_);
#endif
        inQueX_.EnQue(xFloatIn);
    }

    __aicore__ inline void CopyOutZ(uint64_t offset, uint64_t h, uint64_t wAlign) {
        LocalTensor<float> zFloatOut = outQueZ_.DeQue<float>();
#if defined(ORIG_DTYPE_INPUT_DY) && ORIG_DTYPE_INPUT_DY != DT_FLOAT
        LocalTensor<T> zOut = zFloatOut.ReinterpretCast<T>();
        Cast(zOut, zFloatOut, RoundMode::CAST_RINT, h * wAlign);
        DataCopyPad(this->zGM_[offset], zOut, this->copyParams_);
#else
        DataCopyPad(this->zGM_[offset], zFloatOut, this->copyParams_);
#endif
        outQueZ_.FreeTensor(zFloatOut);
    }

    __aicore__ inline void ProcPartialDim2(uint64_t dim2Offset, uint64_t dim2CurTile) {
        uint64_t dim1Offset = dim2Offset;
        uint64_t dim2TileAlign = AlignUp(dim2CurTile, this->elemsPerBlock_);
        uint64_t tileElems = this->dim1Tile_ * dim2TileAlign;
        uint64_t tempStride = this->dim1Tile_ * this->mergedDim2_;
        Duplicate(t1, float(0.0), tileElems);
        this->copyParams_.blockCount = this->dim1Tile_;
        printf("dim1Offset:%lu, dim2TileAlign:%lu, tileElems:%lu, tempStride:%lu\n", dim1Offset, dim2TileAlign,
               tileElems, tempStride);
        for (uint64_t i = 0; i < this->dim1LoopTime_; i++) {
            CopyInDy(dim1Offset, this->dim1Tile_, dim2TileAlign);
            LocalTensor<float> dy = inQueDy_.DeQue<float>();
            DumpTensor(dy, 1111, 7 * 24);
            Add(t1, t1, dy, tileElems);
            inQueDy_.FreeTensor(dy);
            dim1Offset += tempStride;
        }
        this->copyParams_.blockCount = this->dim1Remained_;
        if (this->dim1Remained_) {
            CopyInDy(dim1Offset, this->dim1Remained_, dim2TileAlign);
            LocalTensor<float> dy = inQueDy_.DeQue<float>();
            const auto remainedElems = this->dim1Remained_ * dim2TileAlign;
            Add(t1, t1, dy, remainedElems);
            inQueDy_.FreeTensor(dy);
        }
        TransAndReduceDy(this->dim1Tile_, dim2CurTile, dim2TileAlign);
        dim1Offset = dim2Offset;
        this->copyParams_.blockCount = this->dim1Tile_;
        for (uint64_t i = 0; i < this->dim1LoopTime_; i++) {
            CopyInDy(dim1Offset, this->dim1Tile_, dim2TileAlign);
            CopyInX(dim1Offset, this->dim1Tile_, dim2TileAlign);
            Compute(this->dim1Tile_, dim2TileAlign);
            CopyOutZ(dim1Offset, this->dim1Tile_, dim2TileAlign);
            dim1Offset += tempStride;
        }
        this->copyParams_.blockCount = this->dim1Remained_;
        if (this->dim1Remained_) {
            CopyInDy(dim1Offset, this->dim1Remained_, dim2TileAlign);
            CopyInX(dim1Offset, this->dim1Remained_, dim2TileAlign);
            Compute(this->dim1Remained_, dim2TileAlign);
            CopyOutZ(dim1Offset, this->dim1Remained_, dim2TileAlign);
        }
    }

    __aicore__ inline void TransAndReduceDy(uint64_t h, uint64_t w, uint64_t wAlign) {
        TransDataTo5HDParams transParams;
        constexpr uint8_t ARR_LEN = 16;
        uint64_t hAlign = AlignUp(h, ARR_LEN);
        transParams.repeatTimes = static_cast<uint8_t>(hAlign / ARR_LEN);
        if (transParams.repeatTimes != 1) {
            auto tempVal = ARR_LEN / this->elemsPerBlock_;
            transParams.srcRepStride = tempVal * wAlign;
            transParams.dstRepStride = tempVal;
        } else {
            transParams.srcRepStride = 0;
            transParams.dstRepStride = 0;
        }

        printf("hAlign:%lu, wAlign:%lu\n", hAlign, wAlign);
        LocalTensor<float> dyIn = inQueDy_.AllocTensor<float>();
        uint64_t srcLocalList[ARR_LEN];
        uint64_t dstLocalList[ARR_LEN];
        for (uint64_t wOffset = 0; wOffset < wAlign; wOffset += this->elemsPerBlock_) {
            for (int i = 0; i < ARR_LEN; i++) {
                srcLocalList[i] = t1.GetPhyAddr(wOffset + i * wAlign);
            }
            auto tempOffset = wOffset * hAlign;
            for (int i = 0; i < ARR_LEN; i += 2) {
                dstLocalList[i] = dyIn.GetPhyAddr(tempOffset);
                dstLocalList[i + 1] = dyIn.GetPhyAddr(tempOffset + 8);
                tempOffset += hAlign;
            }
            TransDataTo5HD<float>(dstLocalList, srcLocalList, transParams);
        }
        // DumpTensor(dyIn, 222, 24 * 16);
        uint64_t loopTime = h / this->elemsPerRepeat_;
        uint64_t remained = h - loopTime * this->elemsPerRepeat_;
        uint64_t srcOffset = 0;
        uint64_t hAlignBlockCount = hAlign / this->elemsPerBlock_;
        Duplicate(t1, float(0.0), wAlign);
        for (uint64_t i = 0; i < loopTime; i++) {
            WholeReduceSum(t1[wAlign], dyIn[srcOffset], static_cast<int32_t>(this->elemsPerRepeat_),
                           static_cast<int32_t>(w), 1, 1, hAlignBlockCount);
            srcOffset += this->elemsPerRepeat_;
            Add(t1, t1, t1[wAlign], wAlign);
        }
        if (remained) {
            WholeReduceSum(t1[wAlign], dyIn[srcOffset], static_cast<int32_t>(remained), static_cast<int32_t>(w), 1, 1,
                           hAlignBlockCount);
            Add(t1, t1, t1[wAlign], wAlign);
        }
        DumpTensor(t1, 333, 24);
        inQueDy_.FreeTensor(dyIn);
    }

    __aicore__ inline void Compute(uint64_t h, uint64_t wAlign) {
        uint64_t calcNum = h * wAlign;
        LocalTensor<float> x = inQueX_.DeQue<float>();
        Exp(x, x, calcNum);
        uint8_t wBlockCount = static_cast<uint8_t>(wAlign / this->elemsPerBlock_);
        uint64_t loopTime = wAlign / this->elemsPerRepeat_;
        uint64_t remained = wAlign - loopTime * this->elemsPerRepeat_;
        uint64_t offset = 0;
        for (; offset < wAlign; offset += this->elemsPerRepeat_) {
            Mul(x[offset], t1[offset], x[offset], this->elemsPerRepeat_, h, {1, 1, 1, wBlockCount, 0, wBlockCount});
            offset += this->elemsPerRepeat_;
        }
        if (remained) {
            Mul(x[offset], t1[offset], x[offset], remained, h, {1, 1, 1, wBlockCount, 0, wBlockCount});
        }

        LocalTensor<float> dy = inQueDy_.DeQue<float>();
        LocalTensor<float> z = outQueZ_.AllocTensor<float>();

        Sub(z, dy, x, calcNum);
        inQueX_.FreeTensor(x);
        inQueDy_.FreeTensor(dy);
        outQueZ_.EnQue(z);
    }

private:
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueDy_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueX_;
    TQue<QuePosition::VECOUT, DOUBLE_BUF> outQueZ_;
    TBuf<QuePosition::VECCALC> tempBuf_;
    LocalTensor<float> t1;

    uint64_t dim2Bytes_;
};

}  // namespace NsLogSoftmaxGrad
#endif  // __LOG_SOFTMAX_GRAD_WITH_REDUCE_H__