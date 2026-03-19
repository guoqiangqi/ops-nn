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
 * \file sigmoid_cross_entropy_with_logits.h
 * \brief Sigmoid Cross Entropy With Logits 算子实现（对标 celu_v2）
 */
#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_cross_entropy_with_logits_tiling_data.h"
#include "sigmoid_cross_entropy_with_logits_tiling_key.h"

namespace NsSigmoidCrossEntropyWithLogits {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class SigmoidCrossEntropyWithLogits {
public:
    __aicore__ inline SigmoidCrossEntropyWithLogits() {}
    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR labels, GM_ADDR loss,
                               const SigmoidCrossEntropyWithLogitsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,BUFFER_NUM> logitsQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> labelsQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> lossQueue;

    GlobalTensor<T> logitsGM;
    GlobalTensor<T> labelsGM;
    GlobalTensor<T> lossGM;

    TBuf<QuePosition::VECCALC> tmpBuf1; // logitsF
    TBuf<QuePosition::VECCALC> tmpBuf2; // labelsF
    TBuf<QuePosition::VECCALC> tmpBuf3; // resF
    TBuf<QuePosition::VECCALC> tmpBuf4; // tmpF

    uint32_t coreDataNum;      // 当前 core 的总数据量（big 或 small）
    uint32_t tileNum;          // 当前 core 的 tile 循环次数
    uint32_t tileDataNum;      // 对齐后的 tile 元素数（用于 UB 和 vec 指令）
    uint32_t tailDataNum;      // 最后一个 tile 的实际元素数（用于 DataCopy）
    uint32_t processDataNum;   // 当前 tile 的有效长度（= tileDataNum 或 tailDataNum）
    uint32_t reduction;
    
};

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogits<T>::Init(
    GM_ADDR logits, GM_ADDR labels, GM_ADDR loss,
    const SigmoidCrossEntropyWithLogitsTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = GetBlockIdx();
    uint32_t globalBufferIndex = static_cast<uint32_t>(tilingData->bigCoreDataNum) * coreIdx;

    this->tileDataNum = static_cast<uint32_t>(tilingData->tileDataNum);
    this->reduction = tilingData->reduction;

    if (coreIdx < static_cast<uint32_t>(tilingData->tailBlockNum)) {
        this->coreDataNum = static_cast<uint32_t>(tilingData->bigCoreDataNum);
        this->tileNum = static_cast<uint32_t>(tilingData->finalBigTileNum);
        this->tailDataNum = static_cast<uint32_t>(tilingData->bigTailDataNum);
    } else {
        this->coreDataNum = static_cast<uint32_t>(tilingData->smallCoreDataNum);
        this->tileNum = static_cast<uint32_t>(tilingData->finalSmallTileNum);
        this->tailDataNum = static_cast<uint32_t>(tilingData->smallTailDataNum);
        // 调整 global index：跳过 big-core 多出的部分
        uint32_t diff = static_cast<uint32_t>(tilingData->bigCoreDataNum - tilingData->smallCoreDataNum);
        uint32_t offset = (coreIdx - static_cast<uint32_t>(tilingData->tailBlockNum)) * diff;
        globalBufferIndex -= offset;
    }

    logitsGM.SetGlobalBuffer((__gm__ T*)logits + globalBufferIndex, this->coreDataNum);
    labelsGM.SetGlobalBuffer((__gm__ T*)labels + globalBufferIndex, this->coreDataNum);
    lossGM.SetGlobalBuffer((__gm__ T*)loss + globalBufferIndex, this->coreDataNum);

    uint32_t bufferSize = this->tileDataNum * sizeof(T);
    pipe.InitBuffer(logitsQueue, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(labelsQueue, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(lossQueue, BUFFER_NUM, bufferSize);

    // 临时 buffer 用 float（即使 T 是 half）
    pipe.InitBuffer(tmpBuf1, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf2, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf3, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf4, this->tileDataNum * sizeof(float));
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogits<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> logitsLocal = logitsQueue.AllocTensor<T>();
    LocalTensor<T> labelsLocal = labelsQueue.AllocTensor<T>();

    DataCopy(logitsLocal, logitsGM[progress * this->tileDataNum], this->processDataNum * sizeof(T));
    DataCopy(labelsLocal, labelsGM[progress * this->tileDataNum], this->processDataNum * sizeof(T));

    logitsQueue.EnQue(logitsLocal);
    labelsQueue.EnQue(labelsLocal);
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogits<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> lossLocal = lossQueue.DeQue<T>();
    DataCopy(lossGM[progress * this->tileDataNum], lossLocal, this->processDataNum * sizeof(T));
    lossQueue.FreeTensor(lossLocal);
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogits<T>::Compute(int32_t progress)
{
    LocalTensor<T> logitsLocal = logitsQueue.DeQue<T>();
    LocalTensor<T> labelsLocal = labelsQueue.DeQue<T>();
    LocalTensor<T> lossLocal = lossQueue.AllocTensor<T>();

    LocalTensor<float> logitsF = tmpBuf1.Get<float>();
    LocalTensor<float> labelsF = tmpBuf2.Get<float>();
    LocalTensor<float> resF    = tmpBuf3.Get<float>();
    LocalTensor<float> tmpF    = tmpBuf4.Get<float>();

    // Cast to float
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(logitsF, logitsLocal, this->tileDataNum * sizeof(float));
        DataCopy(labelsF, labelsLocal, this->tileDataNum * sizeof(float));
    } else {
        Cast(logitsF, logitsLocal, RoundMode::CAST_NONE, this->tileDataNum);
        Cast(labelsF, labelsLocal, RoundMode::CAST_NONE, this->tileDataNum);
    }
    PipeBarrier<PIPE_V>();

    // max(logits, 0)
    Maxs(resF, logitsF, 0.0f, this->tileDataNum);
    // logits * labels
    Mul(tmpF, logitsF, labelsF, this->tileDataNum);
    Sub(resF, resF, tmpF, this->tileDataNum);
    PipeBarrier<PIPE_V>();

    // log(1 + exp(-|logits|))
    Abs(tmpF, logitsF, this->tileDataNum);
    Muls(tmpF, tmpF, -1.0f, this->tileDataNum);
    Exp(tmpF, tmpF, this->tileDataNum);
    Adds(tmpF, tmpF, 1.0f, this->tileDataNum);
    Ln(tmpF, tmpF, this->tileDataNum);
    PipeBarrier<PIPE_V>();

    Add(resF, resF, tmpF, this->tileDataNum);
    PipeBarrier<PIPE_V>();

    // Cast back
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(lossLocal, resF, this->tileDataNum * sizeof(float));
    } else {
        Cast(lossLocal, resF, RoundMode::CAST_NONE, this->tileDataNum);
    }

    lossQueue.EnQue(lossLocal);
    logitsQueue.FreeTensor(logitsLocal);
    labelsQueue.FreeTensor(labelsLocal);
}

template <typename T>
__aicore__ inline void SigmoidCrossEntropyWithLogits<T>::Process()
{
    for (int32_t i = 0; i < static_cast<int32_t>(this->tileNum); ++i) {
        this->processDataNum = (i == static_cast<int32_t>(this->tileNum) - 1) 
                               ? this->tailDataNum 
                               : this->tileDataNum;
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsSigmoidCrossEntropyWithLogits
#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_H