/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#ifndef SOFTSHRINK_GRAD_H
#define SOFTSHRINK_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softshrink_grad_tiling_data.h"
#include "softshrink_grad_tiling_key.h"

namespace NsSoftShrinkGrad {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class SoftShrinkGrad {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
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
        LocalTensor<float> fp32Buf = tmpBuf.Get<float>();

        Cast(fp32Buf, selfLocal, RoundMode::CAST_NONE, alignedNum);
        PipeBarrier<PIPE_V>();
        Abs(fp32Buf, fp32Buf, alignedNum);
        Compares(maskLocal, fp32Buf, lambd_, CMPMODE::GT, alignedNum);
        PipeBarrier<PIPE_V>();

        Cast(fp32Buf, gradOutLocal, RoundMode::CAST_NONE, alignedNum);
        PipeBarrier<PIPE_V>();

        Select(fp32Buf, maskLocal, fp32Buf, 0.0f,
            SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
        PipeBarrier<PIPE_V>();
        Cast(resultLocal, fp32Buf, RoundMode::CAST_ROUND, alignedNum);
        PipeBarrier<PIPE_V>();
    } else {
        LocalTensor<T> tmpLocal = tmpBuf.Get<T>();

        Abs(tmpLocal, selfLocal, alignedNum);
        Compares(maskLocal, tmpLocal, lambd_, CMPMODE::GT, alignedNum);
        PipeBarrier<PIPE_V>();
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
        int64_t curNum0 = (loopCount == 1) ? blockLength_ : ubLength_;
        if (loopCount >= 2) {
            CopyIn(0, curNum0);
            for (int64_t i = 1; i < loopCount; i++) {
                int64_t prevNum = (i == 1) ? curNum0 :
                    ((i - 1 == loopCount - 1) ? (blockLength_ - ubLength_ * (i - 1)) : ubLength_);
                int64_t curNum = (i == loopCount - 1)
                    ? (blockLength_ - ubLength_ * i) : ubLength_;
                CopyIn(i, curNum);
                Compute(prevNum);
                CopyOut(i - 1, prevNum);
            }
            int64_t lastNum = blockLength_ - ubLength_ * (loopCount - 1);
            Compute(lastNum);
            CopyOut(loopCount - 1, lastNum);
        } else if (loopCount == 1) {
            CopyIn(0, curNum0);
            Compute(curNum0);
            CopyOut(0, curNum0);
        }
    } else {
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
#endif // SOFTSHRINK_GRAD_H
