/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIGMOID_CUSTOM_H
#define SIGMOID_CUSTOM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_custom_tiling_data.h"
#include "sigmoid_custom_tiling_key.h"

namespace NsSigmoidCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t QUEUE_DEPTH = 2;

template <typename T>
class SigmoidCustom {
public:
    __aicore__ inline SigmoidCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                uint32_t totalLength, uint32_t blockDim,
                                uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
                                uint32_t finalSmallTileNum, uint32_t finalBigTileNum,
                                uint32_t tileDataNum, uint32_t smallTailDataNum,
                                uint32_t bigTailDataNum, uint32_t tailBlockNum,
                                GM_ADDR bias = nullptr);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessFused();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyInBias(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void ComputeFused(int32_t progress);
    __aicore__ inline void AssignCoreParams(uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
                                            uint32_t finalSmallTileNum, uint32_t finalBigTileNum,
                                            uint32_t tileDataNum, uint32_t smallTailDataNum,
                                            uint32_t bigTailDataNum, uint32_t tailBlockNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> inQueueX;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> inQueueBias;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> outQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> biasGm;

    uint32_t blockIdx = 0;
    uint32_t coreDataNum = 0;
    uint32_t tileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t processDataNum = 0;
    uint32_t globalBufferIndex = 0;
};

template <typename T>
__aicore__ inline void SigmoidCustom<T>::AssignCoreParams(
    uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
    uint32_t finalSmallTileNum, uint32_t finalBigTileNum,
    uint32_t tileDataNum, uint32_t smallTailDataNum,
    uint32_t bigTailDataNum, uint32_t tailBlockNum)
{
    this->tileDataNum = tileDataNum;
    this->blockIdx = GetBlockIdx();
    this->globalBufferIndex = bigCoreDataNum * this->blockIdx;

    if (this->blockIdx < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        this->globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (this->blockIdx - tailBlockNum);
    }
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::Init(GM_ADDR x, GM_ADDR y,
    uint32_t totalLength, uint32_t blockDim,
    uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
    uint32_t finalSmallTileNum, uint32_t finalBigTileNum,
    uint32_t tileDataNum, uint32_t smallTailDataNum,
    uint32_t bigTailDataNum, uint32_t tailBlockNum,
    GM_ADDR bias)
{
    AssignCoreParams(smallCoreDataNum, bigCoreDataNum,
                     finalSmallTileNum, finalBigTileNum,
                     tileDataNum, smallTailDataNum,
                     bigTailDataNum, tailBlockNum);

    xGm.SetGlobalBuffer((__gm__ T*)x + this->globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ T*)y + this->globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(tmpBuf, this->tileDataNum * sizeof(float));

    if (bias != nullptr) {
        biasGm.SetGlobalBuffer((__gm__ T*)bias + this->globalBufferIndex, this->coreDataNum);
        pipe.InitBuffer(inQueueBias, BUFFER_NUM, this->tileDataNum * sizeof(T));
    }
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::Compute(int32_t progress)
{
    LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

    if constexpr (std::is_same_v<T, float>) {
        Sigmoid(yLocal, xLocal, this->processDataNum);
    } else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        auto tmpLocal = tmpBuf.Get<float>();
        Cast(tmpLocal, xLocal, RoundMode::CAST_RINT, this->processDataNum);
        Sigmoid(tmpLocal, tmpLocal, this->processDataNum);
        Cast(yLocal, tmpLocal, RoundMode::CAST_RINT, this->processDataNum);
    }

    outQueueY.EnQue<T>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::CopyInBias(int32_t progress)
{
    LocalTensor<T> biasLocal = inQueueBias.AllocTensor<T>();
    DataCopy(biasLocal, biasGm[progress * this->tileDataNum], this->processDataNum);
    inQueueBias.EnQue(biasLocal);
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::ComputeFused(int32_t progress)
{
    LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    LocalTensor<T> biasLocal = inQueueBias.DeQue<T>();
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

    if constexpr (std::is_same_v<T, float>) {
        Sigmoid(yLocal, xLocal, this->processDataNum);
        Add(yLocal, yLocal, biasLocal, this->processDataNum);
    } else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        auto tmpLocal = tmpBuf.Get<float>();
        Cast(tmpLocal, xLocal, RoundMode::CAST_RINT, this->processDataNum);
        Sigmoid(tmpLocal, tmpLocal, this->processDataNum);
        Cast(yLocal, tmpLocal, RoundMode::CAST_RINT, this->processDataNum);
        Add(yLocal, yLocal, biasLocal, this->processDataNum);
    }

    outQueueY.EnQue<T>(yLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueBias.FreeTensor(biasLocal);
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void SigmoidCustom<T>::Process()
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

template <typename T>
__aicore__ inline void SigmoidCustom<T>::ProcessFused()
{
    for (int32_t i = 0; i < static_cast<int32_t>(this->tileNum); ++i) {
        this->processDataNum = (i == static_cast<int32_t>(this->tileNum) - 1)
                                   ? this->tailDataNum
                                   : this->tileDataNum;
        CopyIn(i);
        CopyInBias(i);
        ComputeFused(i);
        CopyOut(i);
    }
}

} // namespace NsSigmoidCustom

#endif // SIGMOID_CUSTOM_H
