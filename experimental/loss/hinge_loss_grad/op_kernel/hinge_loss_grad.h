/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hinge_loss_grad.h
 * \brief HingeLossGrad算子Kernel实现（支持float/float16/bfloat16）
 *
 * 公式: margin = 1 - target * predict
 *       grad_input = (margin > 0) ? (-target * grad_output) : 0
 */
#ifndef HINGE_LOSS_GRAD_H
#define HINGE_LOSS_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hinge_loss_grad_tiling_data.h"
#include "hinge_loss_grad_tiling_key.h"

namespace NsHingeLossGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template<typename T>
class HingeLossGrad {
public:
    __aicore__ inline HingeLossGrad() {}

    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR target, GM_ADDR gradOutput, GM_ADDR gradInput,
                                 const HingeLossGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint64_t progress);
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut(uint64_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> predictQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> castTmpBuf0;
    TBuf<QuePosition::VECCALC> castTmpBuf1;
    TBuf<QuePosition::VECCALC> castTmpBuf2;
    TBuf<QuePosition::VECCALC> castTmpBuf3;

    GlobalTensor<T> predictGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> gradInputGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t ubPartDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template<typename T>
__aicore__ inline void HingeLossGrad<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR gradOutput, GM_ADDR gradInput,
    const HingeLossGradTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreIdx = AscendC::GetBlockIdx();
    uint64_t globalOffset = tilingData->bigCoreDataNum * coreIdx;
    this->ubPartDataNum = tilingData->ubPartDataNum;

    if (tilingData->tailBlockNum > 0) {
        if (coreIdx < tilingData->tailBlockNum) {
            this->coreDataNum = tilingData->bigCoreDataNum;
            this->tileNum = tilingData->bigCoreLoopNum;
            this->tailDataNum = tilingData->bigCoreTailDataNum;
        } else {
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->smallCoreLoopNum;
            this->tailDataNum = tilingData->smallCoreTailDataNum;
            globalOffset -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreIdx - tilingData->tailBlockNum);
        }
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->smallCoreLoopNum;
        this->tailDataNum = tilingData->smallCoreTailDataNum;
        globalOffset = tilingData->smallCoreDataNum * coreIdx;
    }

    predictGm.SetGlobalBuffer((__gm__ T*)predict + globalOffset, this->coreDataNum);
    targetGm.SetGlobalBuffer((__gm__ T*)target + globalOffset, this->coreDataNum);
    gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput + globalOffset, this->coreDataNum);
    gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput + globalOffset, this->coreDataNum);

    pipe.InitBuffer(predictQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(targetQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(gradOutputQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(gradInputQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(tmpBuf0, this->ubPartDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf1, this->ubPartDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf2, this->ubPartDataNum * sizeof(float));

    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        pipe.InitBuffer(castTmpBuf0, this->ubPartDataNum * sizeof(float));
        pipe.InitBuffer(castTmpBuf1, this->ubPartDataNum * sizeof(float));
        pipe.InitBuffer(castTmpBuf2, this->ubPartDataNum * sizeof(float));
        pipe.InitBuffer(castTmpBuf3, this->ubPartDataNum * sizeof(float));
    }
}

template<typename T>
__aicore__ inline void HingeLossGrad<T>::Process()
{
    this->processDataNum = this->ubPartDataNum;
    for (uint64_t index = 0; index < this->tileNum; ++index) {
        if (index == this->tileNum - 1) {
            this->processDataNum = this->tailDataNum;
        }
        CopyIn(index);
        Compute();
        CopyOut(index);
    }
}

template<typename T>
__aicore__ inline void HingeLossGrad<T>::CopyIn(uint64_t progress)
{
    LocalTensor<T> predictLocal = predictQueue.AllocTensor<T>();
    LocalTensor<T> targetLocal = targetQueue.AllocTensor<T>();
    LocalTensor<T> gradOutputLocal = gradOutputQueue.AllocTensor<T>();

    DataCopy(predictLocal, predictGm[progress * this->ubPartDataNum], this->processDataNum);
    DataCopy(targetLocal, targetGm[progress * this->ubPartDataNum], this->processDataNum);
    DataCopy(gradOutputLocal, gradOutputGm[progress * this->ubPartDataNum], this->processDataNum);

    predictQueue.EnQue(predictLocal);
    targetQueue.EnQue(targetLocal);
    gradOutputQueue.EnQue(gradOutputLocal);
}

template<typename T>
__aicore__ inline void HingeLossGrad<T>::Compute()
{
    LocalTensor<T> predictLocal = predictQueue.DeQue<T>();
    LocalTensor<T> targetLocal = targetQueue.DeQue<T>();
    LocalTensor<T> gradOutputLocal = gradOutputQueue.DeQue<T>();
    LocalTensor<T> gradInputLocal = gradInputQueue.AllocTensor<T>();

    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        // 半精度路径：Cast到float计算，再Cast回半精度
        LocalTensor<float> predictFloat = castTmpBuf0.AllocTensor<float>();
        LocalTensor<float> targetFloat = castTmpBuf1.AllocTensor<float>();
        LocalTensor<float> gradOutputFloat = castTmpBuf2.AllocTensor<float>();
        LocalTensor<float> resultFloat = castTmpBuf3.AllocTensor<float>();

        Cast(predictFloat, predictLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(targetFloat, targetLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);

        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float predictVal = predictFloat.GetValue(i);
            float targetVal = targetFloat.GetValue(i);
            float gradOutputVal = gradOutputFloat.GetValue(i);
            float margin = 1.0f - targetVal * predictVal;
            float gradInputVal = (margin > 0.0f) ? (-targetVal * gradOutputVal) : 0.0f;
            resultFloat.SetValue(i, gradInputVal);
        }

        Cast(gradInputLocal, resultFloat, RoundMode::CAST_RINT, this->processDataNum);

        castTmpBuf0.FreeTensor(predictFloat);
        castTmpBuf1.FreeTensor(targetFloat);
        castTmpBuf2.FreeTensor(gradOutputFloat);
        castTmpBuf3.FreeTensor(resultFloat);
    } else {
        // 全精度路径：直接使用float计算
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            float predictVal = predictLocal.GetValue(i);
            float targetVal = targetLocal.GetValue(i);
            float gradOutputVal = gradOutputLocal.GetValue(i);
            float margin = 1.0f - targetVal * predictVal;
            float gradInputVal = (margin > 0.0f) ? (-targetVal * gradOutputVal) : 0.0f;
            gradInputLocal.SetValue(i, gradInputVal);
        }
    }

    gradInputQueue.EnQue<T>(gradInputLocal);
    predictQueue.FreeTensor(predictLocal);
    targetQueue.FreeTensor(targetLocal);
    gradOutputQueue.FreeTensor(gradOutputLocal);
}

template<typename T>
__aicore__ inline void HingeLossGrad<T>::CopyOut(uint64_t progress)
{
    LocalTensor<T> gradInputLocal = gradInputQueue.DeQue<T>();
    DataCopy(gradInputGm[progress * this->ubPartDataNum], gradInputLocal, this->processDataNum);
    gradInputQueue.FreeTensor(gradInputLocal);
}

} // namespace NsHingeLossGrad
#endif // HINGE_LOSS_GRAD_H
