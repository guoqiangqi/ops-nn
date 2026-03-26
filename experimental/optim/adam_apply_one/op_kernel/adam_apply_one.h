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
 * \file adam_apply_one.h
 * \brief
 * */
#ifndef ADAM_APPLY_ONE_H
#define ADAM_APPLY_ONE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adam_apply_one_tiling_key.h"
#include "adam_apply_one_tiling_data.h"
#include "kernel_operator.h"
namespace NsAdamApplyOne {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
template <typename T>
class AdamApplyOne {
public:
    __aicore__ inline AdamApplyOne(){};

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR activation, GM_ADDR z, const AdamApplyOneTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inputQueueActivation;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp0, tmp1, tmp2;

    AscendC::GlobalTensor<T> inputGMY;
    AscendC::GlobalTensor<T> inputGMActivation;
    AscendC::GlobalTensor<T> outputGMZ;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Init(
    GM_ADDR grad, GM_ADDR activation, GM_ADDR z, const AdamApplyOneTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

    uint32_t coreNum = AscendC::GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;
    if (coreNum < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) *
                             (AscendC::GetBlockIdx() - tilingData->tailBlockNum);
    }

    inputGMY.SetGlobalBuffer((__gm__ T*)grad + globalBufferIndex, this->coreDataNum);
    inputGMActivation.SetGlobalBuffer((__gm__ T*)activation + globalBufferIndex, this->coreDataNum);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inputQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(inputQueueActivation, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(T));

    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        pipe.InitBuffer(tmp0, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> gradLocal = inputQueueY.AllocTensor<T>();
    AscendC::LocalTensor<T> activationLocal = inputQueueActivation.AllocTensor<T>();

    AscendC::DataCopy(gradLocal, inputGMY[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(activationLocal, inputGMActivation[progress * this->tileDataNum], this->processDataNum);

    inputQueueY.EnQue(gradLocal);
    inputQueueActivation.EnQue(activationLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    AscendC::DataCopy(outputGMZ[progress * this->tileDataNum], zLocal, this->processDataNum);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> gradLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> activationLocal = inputQueueActivation.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    int len = this->processDataNum;
    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) { // fp16 or bf16
        AscendC::LocalTensor<float> tGradLocal = tmp0.Get<float>();
        AscendC::LocalTensor<float> tActivationLocal = tmp1.Get<float>();
        AscendC::LocalTensor<float> tzLocal = tmp2.Get<float>();

        AscendC::Cast(tGradLocal, gradLocal, AscendC::RoundMode::CAST_NONE, len);
        AscendC::Cast(tActivationLocal, activationLocal, AscendC::RoundMode::CAST_NONE, len);

        AscendC::Mins(tActivationLocal, tActivationLocal, 0.f, len);
        AscendC::Adds(tzLocal, tActivationLocal, 1.f, len);
        AscendC::Mul(tzLocal, tzLocal, tGradLocal, len);

        AscendC::Cast(zLocal, tzLocal, AscendC::RoundMode::CAST_RINT, len);

    } else {
        AscendC::Mins(activationLocal, activationLocal, 0.f, len);
        AscendC::Adds(zLocal, activationLocal, 1.f, len);
        AscendC::Mul(zLocal, gradLocal, zLocal, len);
    }

    inputQueueY.FreeTensor(gradLocal);
    inputQueueActivation.FreeTensor(activationLocal);
    outputQueueZ.EnQue(zLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}
} // namespace NsAdamApplyOne
#endif // AdamApplyOne_H

