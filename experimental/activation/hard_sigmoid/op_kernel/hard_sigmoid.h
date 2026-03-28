/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

/*!
 * \file hard_sigmoid.h
 * \brief HardSigmoid 算子 kernel 类定义（arch32 架构）
 *
 * 算子公式：
 *   if x <= -3, HardSigmoid(x) = 0
 *   if x >= 3,  HardSigmoid(x) = 1
 *   if -3 < x < 3, HardSigmoid(x) = (x + 3) / 6
 *
 * 模板参数说明：
 *   - T: 数据类型（float/half）
 *   - BUFFER_MODE: 缓冲模式（0=单缓冲, 1=双缓冲）
 */
#ifndef HARD_SIGMOID_H
#define HARD_SIGMOID_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_sigmoid_tiling_data.h"
#include "hard_sigmoid_tiling_key.h"

namespace NsHardSigmoid {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class HardSigmoid {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline HardSigmoid(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const HardSigmoidTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardSigmoid<T, BUFFER_MODE>::Init(GM_ADDR x, GM_ADDR y, const HardSigmoidTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardSigmoid<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueueX.EnQue(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardSigmoid<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardSigmoid<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    // 实现 HardSigmoid 公式
    // if x <= -3: y = 0
    // if x >= 3: y = 1
    // if -3 < x < 3: y = (x + 3) / 6

    // 创建临时tensor
    AscendC::LocalTensor<T> tmpLocal = inputQueueX.template AllocTensor<T>();

    // 计算 (x + 3)
    T addValue = static_cast<T>(3.0);
    AscendC::Adds(tmpLocal, xLocal, addValue, currentNum);

    // 计算 (x + 3) / 6
    T divValue = static_cast<T>(6.0);
    AscendC::Muls(yLocal, tmpLocal, static_cast<T>(1.0) / divValue, currentNum);

    // 应用上下界限制：max(0, min(1, (x+3)/6))
    T lowerBound = static_cast<T>(0.0);
    T upperBound = static_cast<T>(1.0);
    AscendC::Maxs(yLocal, yLocal, lowerBound, currentNum);
    AscendC::Mins(yLocal, yLocal, upperBound, currentNum);

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueX.FreeTensor(tmpLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardSigmoid<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsHardSigmoid
#endif // HARD_SIGMOID_H
