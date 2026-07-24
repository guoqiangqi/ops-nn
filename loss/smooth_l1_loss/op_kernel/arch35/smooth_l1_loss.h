/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SMOOTH_L1_LOSS_H
#define SMOOTH_L1_LOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "smooth_l1_loss_tilingdata.h"
#ifndef __CCE_KT_TEST__
#include "smooth_l1_loss_tiling_key.h"
#endif

namespace SmoothL1Loss {

using namespace AscendC;

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
class KernelSmoothL1Loss {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    static constexpr bool NEED_CAST = !std::is_same<T_IN, T_COMPUTE>::value;

public:
    __aicore__ inline KernelSmoothL1Loss() {}

    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR label, GM_ADDR loss,
                                const SmoothL1LossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueLabel_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueLoss_;

    GlobalTensor<T_IN> predictGm_;
    GlobalTensor<T_IN> labelGm_;
    GlobalTensor<T_IN> lossGm_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float sigma_ = 1.0f;
    float multiplyValue_ = 1.0f;
    float addsValue_ = -0.5f;
};

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
__aicore__ inline void KernelSmoothL1Loss<T_IN, T_COMPUTE, BUFFER_MODE>::Init(
    GM_ADDR predict, GM_ADDR label, GM_ADDR loss, const SmoothL1LossTilingData* tilingData)
{
    int64_t startOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t remaining = tilingData->totalNum - startOffset;
    if (remaining <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        return;
    }
    blockLength_ = (remaining > tilingData->blockFactor) ? tilingData->blockFactor : remaining;
    ubLength_ = tilingData->ubFactor;
    sigma_ = tilingData->Sigma;
    multiplyValue_ = tilingData->MultiplyValue;
    addsValue_ = tilingData->AddsValue;

    predictGm_.SetGlobalBuffer((__gm__ T_IN*)predict + startOffset, blockLength_);
    labelGm_.SetGlobalBuffer((__gm__ T_IN*)label + startOffset, blockLength_);
    lossGm_.SetGlobalBuffer((__gm__ T_IN*)loss + startOffset, blockLength_);

    int64_t typeSize = sizeof(T_IN);
    int64_t computeTypeSize = sizeof(T_COMPUTE);
    int64_t alignElements = 256 / typeSize;

    if (ubLength_ < alignElements) {
        ubLength_ = alignElements;
    }

    pipe_.InitBuffer(inQueuePredict_, BUFFER_NUM, ubLength_ * typeSize);
    pipe_.InitBuffer(inQueueLabel_, BUFFER_NUM, ubLength_ * typeSize);
    pipe_.InitBuffer(outQueueLoss_, BUFFER_NUM, ubLength_ * typeSize);
}

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
__aicore__ inline void KernelSmoothL1Loss<T_IN, T_COMPUTE, BUFFER_MODE>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    int64_t loopTimes = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopTimes; i++) {
        int64_t currentNum = (blockLength_ - i * ubLength_) > ubLength_ ? ubLength_ : (blockLength_ - i * ubLength_);
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
__aicore__ inline void KernelSmoothL1Loss<T_IN, T_COMPUTE, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto predictLocal = inQueuePredict_.template AllocTensor<T_IN>();
    auto labelLocal = inQueueLabel_.template AllocTensor<T_IN>();
    DataCopy(predictLocal, predictGm_[progress * ubLength_], currentNum);
    DataCopy(labelLocal, labelGm_[progress * ubLength_], currentNum);
    inQueuePredict_.EnQue(predictLocal);
    inQueueLabel_.EnQue(labelLocal);
}

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
__aicore__ inline void KernelSmoothL1Loss<T_IN, T_COMPUTE, BUFFER_MODE>::Compute(int64_t currentNum)
{
    auto predictLocal = inQueuePredict_.template DeQue<T_IN>();
    auto labelLocal = inQueueLabel_.template DeQue<T_IN>();
    auto lossLocal = outQueueLoss_.template AllocTensor<T_IN>();

    if constexpr (NEED_CAST) {
        auto predictCast = predictLocal.template ReinterpretCast<T_COMPUTE>();
        auto labelCast = labelLocal.template ReinterpretCast<T_COMPUTE>();
        auto lossCast = lossLocal.template ReinterpretCast<T_COMPUTE>();
        Sub(lossCast, predictCast, labelCast, currentNum);
        Abs(lossCast, lossCast, currentNum);
        T_COMPUTE multiplyVal = static_cast<T_COMPUTE>(multiplyValue_);
        T_COMPUTE addsVal = static_cast<T_COMPUTE>(addsValue_);

        LocalTensor<T_COMPUTE> tmpTensor = lossLocal.template ReinterpretCast<T_COMPUTE>();
        Muls(tmpTensor, lossCast, multiplyVal, currentNum);

        LocalTensor<T_COMPUTE> quadraticTensor = outQueueLoss_.template AllocTensor<T_IN>().template ReinterpretCast<T_COMPUTE>();
        Mul(quadraticTensor, tmpTensor, lossCast, currentNum);

        Adds(lossCast, lossCast, addsVal, currentNum);

        LocalTensor<T_COMPUTE> sigmaTensor = predictLocal.template ReinterpretCast<T_COMPUTE>();
        Duplicate(sigmaTensor, static_cast<T_COMPUTE>(sigma_), currentNum);

        LocalTensor<uint8_t> maskTensor = predictLocal.template ReinterpretCast<uint8_t>();
        Compare(maskTensor, lossCast, sigmaTensor, CMPMODE::LT, currentNum);

        Select(lossCast, maskTensor, quadraticTensor, lossCast, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
        Cast(lossLocal, lossCast, RoundMode::CAST_ROUND, currentNum);
    } else {
        Sub(lossLocal, predictLocal, labelLocal, currentNum);
        Abs(lossLocal, lossLocal, currentNum);
        T_IN multiplyVal = static_cast<T_IN>(multiplyValue_);
        T_IN addsVal = static_cast<T_IN>(addsValue_);

        LocalTensor<T_IN> tmpTensor = inQueuePredict_.template AllocTensor<T_IN>();
        Muls(tmpTensor, lossLocal, multiplyVal, currentNum);
        Mul(tmpTensor, tmpTensor, lossLocal, currentNum);

        Adds(lossLocal, lossLocal, addsVal, currentNum);

        LocalTensor<T_IN> sigmaTensor = inQueueLabel_.template AllocTensor<T_IN>();
        Duplicate(sigmaTensor, static_cast<T_IN>(sigma_), currentNum);

        LocalTensor<uint8_t> maskTensor = predictLocal.template ReinterpretCast<uint8_t>();
        Compare(maskTensor, lossLocal, sigmaTensor, CMPMODE::LT, currentNum);
        Select(lossLocal, maskTensor, tmpTensor, lossLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
    }

    inQueuePredict_.FreeTensor(predictLocal);
    inQueueLabel_.FreeTensor(labelLocal);
    outQueueLoss_.EnQue(lossLocal);
}

template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
__aicore__ inline void KernelSmoothL1Loss<T_IN, T_COMPUTE, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto lossLocal = outQueueLoss_.template DeQue<T_IN>();
    DataCopy(lossGm_[progress * ubLength_], lossLocal, currentNum);
    outQueueLoss_.FreeTensor(lossLocal);
}

} // namespace SmoothL1Loss

#endif // SMOOTH_L1_LOSS_H
