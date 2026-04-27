/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef THRESHOLD_V2_H_
#define THRESHOLD_V2_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "threshold_v2_tiling_data.h"

namespace NsThresholdV2 {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ThresholdV2 {
public:
    __aicore__ inline ThresholdV2(){};
    __aicore__ inline void Init(
        GM_ADDR self, GM_ADDR threshold, GM_ADDR value, GM_ADDR out, const ThresholdV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueSelf;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueOut;
    GlobalTensor<T> inputGMSelf;
    GlobalTensor<T> outputGMOut;
    GlobalTensor<T> thresholdGM;
    GlobalTensor<T> valueGM;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    T thresholdScalar;
    T valueScalar;
};

template <typename T>
__aicore__ inline void ThresholdV2<T>::Init(
    GM_ADDR self, GM_ADDR threshold, GM_ADDR value, GM_ADDR out, const ThresholdV2TilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = AscendC::GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * coreIdx;
    this->tileDataNum = tilingData->tileDataNum;

    if (coreIdx < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -=
            (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreIdx - tilingData->tailBlockNum);
    }

    inputGMSelf.SetGlobalBuffer((__gm__ T*)self + globalBufferIndex, this->coreDataNum);
    outputGMOut.SetGlobalBuffer((__gm__ T*)out + globalBufferIndex, this->coreDataNum);
    thresholdGM.SetGlobalBuffer((__gm__ T*)threshold, 1);
    valueGM.SetGlobalBuffer((__gm__ T*)value, 1);

    this->thresholdScalar = thresholdGM.GetValue(0);
    this->valueScalar = valueGM.GetValue(0);

    pipe.InitBuffer(inputQueueSelf, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueOut, BUFFER_NUM, this->tileDataNum * sizeof(T));
}

template <typename T>
__aicore__ inline void ThresholdV2<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> selfLocal = inputQueueSelf.AllocTensor<T>();
    DataCopy(selfLocal, inputGMSelf[progress * this->tileDataNum], this->processDataNum);
    inputQueueSelf.EnQue(selfLocal);
}

template <typename T>
__aicore__ inline void ThresholdV2<T>::Compute(int32_t)
{
    LocalTensor<T> selfLocal = inputQueueSelf.DeQue<T>();
    LocalTensor<T> outLocal = outputQueueOut.AllocTensor<T>();

    for (uint32_t i = 0; i < this->processDataNum; i++) {
        T x = selfLocal.GetValue(i);
        outLocal.SetValue(i, (x > this->thresholdScalar) ? x : this->valueScalar);
    }

    outputQueueOut.EnQue<T>(outLocal);
    inputQueueSelf.FreeTensor(selfLocal);
}

template <typename T>
__aicore__ inline void ThresholdV2<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> outLocal = outputQueueOut.DeQue<T>();
    DataCopy(outputGMOut[progress * this->tileDataNum], outLocal, this->processDataNum);
    outputQueueOut.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void ThresholdV2<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount; i++) {
        if (i == this->tileNum - 1) {
            this->processDataNum = this->tailDataNum;
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}
} // namespace NsThresholdV2

#endif // THRESHOLD_V2_H_
