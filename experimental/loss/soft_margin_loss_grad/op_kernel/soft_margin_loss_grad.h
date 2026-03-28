/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#ifndef SOFT_MARGIN_LOSS_GRAD_H
#define SOFT_MARGIN_LOSS_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "soft_margin_loss_grad_tiling_data.h"
#include "soft_margin_loss_grad_tiling_key.h"

namespace NsSoftMarginLossGrad {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class SoftMarginLossGrad {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline SoftMarginLossGrad(){};

    __aicore__ inline void Init(GM_ADDR grad_output, GM_ADDR predict, GM_ADDR target,
                                 GM_ADDR grad_input, const SoftMarginLossGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> predictQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;

    GlobalTensor<T> gradOutputGM;
    GlobalTensor<T> predictGM;
    GlobalTensor<T> targetGM;
    GlobalTensor<T> gradInputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    T scale_ = static_cast<T>(1.0);
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftMarginLossGrad<T, BUFFER_MODE>::Init(
    GM_ADDR grad_output, GM_ADDR predict, GM_ADDR target, GM_ADDR grad_input,
    const SoftMarginLossGradTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    gradOutputGM.SetGlobalBuffer((__gm__ T*)grad_output + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    predictGM.SetGlobalBuffer((__gm__ T*)predict + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    targetGM.SetGlobalBuffer((__gm__ T*)target + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    gradInputGM.SetGlobalBuffer((__gm__ T*)grad_input + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(gradOutputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(predictQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(targetQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(gradInputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftMarginLossGrad<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> gradOutputLocal = gradOutputQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> predictLocal = predictQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> targetLocal = targetQueue.template AllocTensor<T>();

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::DataCopyPad(gradOutputLocal, gradOutputGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(predictLocal, predictGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(targetLocal, targetGM[progress * ubLength_], copyParams, {false, 0, 0, 0});

    gradOutputQueue.EnQue(gradOutputLocal);
    predictQueue.EnQue(predictLocal);
    targetQueue.EnQue(targetLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftMarginLossGrad<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> gradInputLocal = gradInputQueue.template DeQue<T>();

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::DataCopyPad(gradInputGM[progress * ubLength_], gradInputLocal, copyParams);
    gradInputQueue.FreeTensor(gradInputLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftMarginLossGrad<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> gradOutputLocal = gradOutputQueue.template DeQue<T>();
    AscendC::LocalTensor<T> predictLocal = predictQueue.template DeQue<T>();
    AscendC::LocalTensor<T> targetLocal = targetQueue.template DeQue<T>();
    AscendC::LocalTensor<T> gradInputLocal = gradInputQueue.template AllocTensor<T>();

    // 分配临时tensor
    AscendC::LocalTensor<T> tmp1 = predictQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> tmp2 = predictQueue.template AllocTensor<T>();

    // 计算 target * predict
    AscendC::Mul(tmp1, targetLocal, predictLocal, currentNum);

    // 计算 exp(target * predict)
    AscendC::Exp(tmp2, tmp1, currentNum);

    // 计算 1 + exp(target * predict)
    T one = static_cast<T>(1.0);
    AscendC::Adds(tmp1, tmp2, one, currentNum);

    // 计算 1 / (1 + exp(target * predict))
    AscendC::Div(tmp2, one, tmp1, currentNum);

    // 计算 -target
    T negOne = static_cast<T>(-1.0);
    AscendC::Muls(tmp1, targetLocal, negOne, currentNum);

    // 计算 -target / (1 + exp(target * predict))
    AscendC::Mul(tmp2, tmp1, tmp2, currentNum);

    // 乘以 grad_output
    AscendC::Mul(gradInputLocal, gradOutputLocal, tmp2, currentNum);

    // 应用 scale (用于 reduction)
    if (scale_ != static_cast<T>(1.0)) {
        AscendC::Muls(gradInputLocal, gradInputLocal, scale_, currentNum);
    }

    gradInputQueue.template EnQue<T>(gradInputLocal);
    gradOutputQueue.FreeTensor(gradOutputLocal);
    predictQueue.FreeTensor(predictLocal);
    targetQueue.FreeTensor(targetLocal);
    predictQueue.FreeTensor(tmp1);
    predictQueue.FreeTensor(tmp2);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void SoftMarginLossGrad<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSoftMarginLossGrad

#endif // SOFT_MARGIN_LOSS_GRAD_H
