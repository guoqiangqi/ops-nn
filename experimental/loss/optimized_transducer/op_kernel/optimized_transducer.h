/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file optimized_transducer.h
 * \brief
 */
#ifndef __OPTIMIZED_TRANSDUCER_H__
#define __OPTIMIZED_TRANSDUCER_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "optimized_transducer_tiling_data.h"
#include "optimized_transducer_tiling_key.h"

namespace NsOptimizedTransducer {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class OptimizedTransducer {
public:
    __aicore__ inline OptimizedTransducer(){};

    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR targets, GM_ADDR logitLengths, GM_ADDR targetLengths,
                                GM_ADDR loss, GM_ADDR grad, const OptimizedTransducerTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueLogits;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueGrad;

    GlobalTensor<T> logitsGm;
    GlobalTensor<int32_t> targetsGm;
    GlobalTensor<int32_t> logitLengthsGm;
    GlobalTensor<int32_t> targetLengthsGm;
    GlobalTensor<T> lossGm;
    GlobalTensor<T> gradGm;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
    int64_t blank_ = 0;
    float clamp_ = -1.0f;
    bool fusedLogSoftmax_ = true;
};

template <typename T>
__aicore__ inline void OptimizedTransducer<T>::Init(GM_ADDR logits, GM_ADDR targets, GM_ADDR logitLengths,
                                                     GM_ADDR targetLengths, GM_ADDR loss, GM_ADDR grad,
                                                     const OptimizedTransducerTilingData* tilingData)
{
    blockLength_ = tilingData->totalLength / AscendC::GetBlockNum();
    tileNum_ = tilingData->tileNum;
    tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;
    blank_ = tilingData->blank;
    clamp_ = tilingData->clamp;
    fusedLogSoftmax_ = tilingData->fusedLogSoftmax;

    logitsGm.SetGlobalBuffer((__gm__ T*)logits + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    gradGm.SetGlobalBuffer((__gm__ T*)grad + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    lossGm.SetGlobalBuffer((__gm__ T*)loss, 1);
    targetsGm.SetGlobalBuffer((__gm__ int32_t*)targets, 1);
    logitLengthsGm.SetGlobalBuffer((__gm__ int32_t*)logitLengths, 1);
    targetLengthsGm.SetGlobalBuffer((__gm__ int32_t*)targetLengths, 1);

    pipe.InitBuffer(inputQueueLogits, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueGrad, BUFFER_NUM, tileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void OptimizedTransducer<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> logitsLocal = inputQueueLogits.AllocTensor<T>();
    AscendC::DataCopy(logitsLocal, logitsGm[progress * tileLength_], tileLength_);
    inputQueueLogits.EnQue(logitsLocal);
}

template <typename T>
__aicore__ inline void OptimizedTransducer<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> logitsLocal = inputQueueLogits.DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = outputQueueGrad.AllocTensor<T>();

    // 占位计算: todo实现 RNN-T Loss 前向/反向计算
    AscendC::DataCopy(gradLocal, logitsLocal, tileLength_);

    outputQueueGrad.EnQue<T>(gradLocal);
    inputQueueLogits.FreeTensor(logitsLocal);
}

template <typename T>
__aicore__ inline void OptimizedTransducer<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> gradLocal = outputQueueGrad.DeQue<T>();
    AscendC::DataCopy(gradGm[progress * tileLength_], gradLocal, tileLength_);
    outputQueueGrad.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void OptimizedTransducer<T>::Process()
{
    int32_t loopCount = tileNum_ * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsOptimizedTransducer
#endif // __OPTIMIZED_TRANSDUCER_H__