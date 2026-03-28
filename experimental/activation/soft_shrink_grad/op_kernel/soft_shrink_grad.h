/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025-2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Chen Zhanxi <@yourealize>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef SOFT_SHRINK_GRAD_H
#define SOFT_SHRINK_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "soft_shrink_grad_tiling_data.h"
#include "soft_shrink_grad_tiling_key.h"

namespace NsSoftShrinkGrad {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class SoftShrinkGrad {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    // bf16/fp16 needs promotion to fp32 for vector compute (Compares/Select)
    static constexpr bool NEED_CAST = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using ComputeType = std::conditional_t<NEED_CAST, float, T>;

public:
    __aicore__ inline SoftShrinkGrad() {};
    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self,
        GM_ADDR gradInput, const SoftShrinkGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> maskBuf;

    GlobalTensor<T> gradOutputGM;
    GlobalTensor<T> selfGM;
    GlobalTensor<T> gradInputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float lambd_;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftShrinkGrad<T, BUFFER_MODE>::Init(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
    const SoftShrinkGradTilingData* tilingData)
{
    int64_t remainderLength =
        tilingData->totalNum - tilingData->blockFactor * GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor)
        ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    lambd_ = tilingData->lambd;

    int64_t offset = tilingData->blockFactor * GetBlockIdx();
    gradOutputGM.SetGlobalBuffer((__gm__ T*)gradOutput + offset, blockLength_);
    selfGM.SetGlobalBuffer((__gm__ T*)self + offset, blockLength_);
    gradInputGM.SetGlobalBuffer((__gm__ T*)gradInput + offset, blockLength_);

    pipe.InitBuffer(gradOutputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(selfQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(gradInputQueue, BUFFER_NUM, ubLength_ * sizeof(T));

    if constexpr (NEED_CAST) {
        pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(float));
    } else {
        pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(T));
    }

    int64_t maskBytes = (ubLength_ + 7) / 8;
    maskBytes = (maskBytes + 255) / 256 * 256;
    pipe.InitBuffer(maskBuf, maskBytes);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftShrinkGrad<T, BUFFER_MODE>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> gradOutLocal = gradOutputQueue.template AllocTensor<T>();
    LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(gradOutLocal, gradOutputGM[progress * ubLength_], copyParams,
        {false, 0, 0, 0});
    DataCopyPad(selfLocal, selfGM[progress * ubLength_], copyParams,
        {false, 0, 0, 0});

    gradOutputQueue.EnQue(gradOutLocal);
    selfQueue.EnQue(selfLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftShrinkGrad<T, BUFFER_MODE>::Compute(
    int64_t currentNum)
{
    LocalTensor<T> gradOutLocal = gradOutputQueue.template DeQue<T>();
    LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
    LocalTensor<T> resultLocal = gradInputQueue.template AllocTensor<T>();

    constexpr int64_t ALIGN_ELEM = 256 / static_cast<int64_t>(sizeof(ComputeType));
    int64_t alignedNum = (currentNum + ALIGN_ELEM - 1) / ALIGN_ELEM * ALIGN_ELEM;

    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();

    if constexpr (NEED_CAST) {
        // fp16/bf16 path: cast to fp32, compute, cast back
        LocalTensor<float> fp32Buf = tmpBuf.Get<float>();

        // Cast self to fp32 and compute |self|
        Cast(fp32Buf, selfLocal, RoundMode::CAST_NONE, alignedNum);
        PipeBarrier<PIPE_V>();
        Abs(fp32Buf, fp32Buf, alignedNum);
        // |self| > lambd → mask (Abs→Compares same pipe, RAW implicit)
        Compares(maskLocal, fp32Buf, lambd_, CMPMODE::GT, alignedNum);
        PipeBarrier<PIPE_V>();

        // Cast gradOut to fp32 (reuse fp32Buf since abs(self) no longer needed)
        Cast(fp32Buf, gradOutLocal, RoundMode::CAST_NONE, alignedNum);
        PipeBarrier<PIPE_V>();

        // Select + cast back
        Select(fp32Buf, maskLocal, fp32Buf, 0.0f,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
        PipeBarrier<PIPE_V>();
        Cast(resultLocal, fp32Buf, RoundMode::CAST_ROUND, alignedNum);
        PipeBarrier<PIPE_V>();
    } else {
        // fp32 path: compute directly
        LocalTensor<T> tmpLocal = tmpBuf.Get<T>();

        // |self| > lambd → pass gradient, else zero
        Abs(tmpLocal, selfLocal, alignedNum);
        // Abs→Compares: same PIPE_V, RAW on tmpLocal handled implicitly
        Compares(maskLocal, tmpLocal, lambd_, CMPMODE::GT, alignedNum);
        PipeBarrier<PIPE_V>();
        // Compares writes mask, Select reads mask: need barrier between mask write and read
        Select(resultLocal, maskLocal, gradOutLocal, (T)0.0,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
        PipeBarrier<PIPE_V>();
    }

    gradInputQueue.template EnQue<T>(resultLocal);
    gradOutputQueue.FreeTensor(gradOutLocal);
    selfQueue.FreeTensor(selfLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftShrinkGrad<T, BUFFER_MODE>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> resultLocal = gradInputQueue.template DeQue<T>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(gradInputGM[progress * ubLength_], resultLocal, copyParams);
    gradInputQueue.FreeTensor(resultLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftShrinkGrad<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;

    if constexpr (BUFFER_NUM == 2) {
        // Double-buffer pipeline: overlap CopyIn/Compute/CopyOut across iterations
        int64_t curNum0 = (loopCount == 1) ? blockLength_ : ubLength_;
        if (loopCount >= 2) {
            // Prologue: start first CopyIn
            CopyIn(0, curNum0);
            for (int64_t i = 1; i < loopCount; i++) {
                int64_t prevNum = (i == 1) ? curNum0 :
                    ((i - 1 == loopCount - 1) ? (blockLength_ - ubLength_ * (i - 1)) : ubLength_);
                int64_t curNum = (i == loopCount - 1)
                    ? (blockLength_ - ubLength_ * i) : ubLength_;
                CopyIn(i, curNum);      // MTE2: fetch next batch
                Compute(prevNum);       // Vector: process previous batch
                CopyOut(i - 1, prevNum); // MTE3: write previous result
            }
            // Epilogue: process last batch
            int64_t lastNum = blockLength_ - ubLength_ * (loopCount - 1);
            Compute(lastNum);
            CopyOut(loopCount - 1, lastNum);
        } else if (loopCount == 1) {
            CopyIn(0, curNum0);
            Compute(curNum0);
            CopyOut(0, curNum0);
        }
    } else {
        // Single-buffer: sequential execution
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = (i == (loopCount - 1))
                ? (blockLength_ - ubLength_ * i) : ubLength_;
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
    }
}

} // namespace NsSoftShrinkGrad
#endif // SOFT_SHRINK_GRAD_H
