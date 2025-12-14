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
 * \file swish_grad.h
 * \brief
 */
#ifndef __SWISH_GRAD_H__
#define __SWISH_GRAD_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "swish_grad_tiling_data.h"
#include "swish_grad_tiling_key.h"

namespace NsSwishGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BITS_PER_INT16 = 16;
constexpr uint32_t MAX_TILEDATA = 6144;

template <typename T>
class SwishGrad {
public:
    __aicore__ inline SwishGrad(){};

    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR gradX, SwishGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGrad, inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> tmp;

    GlobalTensor<T> gradGm, xGm, yGm;
    GlobalTensor<T> outGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t maskTileDataNum;
    float scale;
};

template <typename T>
__aicore__ inline void SwishGrad<T>::Init(GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR gradX, SwishGradTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = GetBlockIdx();
    uint64_t globalBufferIndex = tilingData->bigCoreDataNum * GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;
    if (coreId < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (GetBlockIdx() - tilingData->tailBlockNum);
    }
    this->maskTileDataNum = tilingData->maskTileDataNum;
    this->scale = beta;

    gradGm.SetGlobalBuffer((__gm__ T*)grad + globalBufferIndex, this->coreDataNum);
    xGm.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum);
    outGm.SetGlobalBuffer((__gm__ T*)gradX + globalBufferIndex, this->coreDataNum);

    pipeIn->InitBuffer(inQueueX, BUFFER_NUM, 3 * this->tileDataNum * sizeof(T));
    pipeIn->InitBuffer(outQueue, BUFFER_NUM, this->tileDataNum * sizeof(T));

    if constexpr((std::is_same_v<T, float16_t>) || (std::is_same_v<T, bfloat16_t>)) {
        pipeIn->InitBuffer(tmp, 4 * this->tileDataNum * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void SwishGrad<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> inLocal = inQueueX.AllocTensor<T>();
    DataCopy(inLocal, gradGm[progress * this->tileDataNum], this->processDataNum);
    DataCopy(inLocal[this->tileDataNum], xGm[progress * this->processDataNum], this->processDataNum);
    DataCopy(inLocal[2 * this->tileDataNum], yGm[progress * this->processDataNum], this->processDataNum);
    inQueueX.EnQue(inLocal);
}

template <typename T>
__aicore__ inline void SwishGrad<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> outLocal = outQueue.DeQue<T>();
    DataCopy(outGm[progress * this->tileDataNum], outLocal, this->processDataNum);
    outQueue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void SwishGrad<T>::Compute(int32_t progress)
{
    LocalTensor<T> inLocal = inQueueX.DeQue<T>();
    LocalTensor<T> gradLocal = inLocal;
    LocalTensor<T> xLocal = inLocal[this->tileDataNum];
    LocalTensor<T> yLocal = inLocal[2 * this->tileDataNum];
    LocalTensor<T> gradXLocal = outQueue.AllocTensor<T>();
    
    if (std::is_same<T, float>::value) {
        Muls(xLocal, xLocal, this->scale, this->processDataNum);
        Muls(yLocal, yLocal, this->scale, this->processDataNum);

        Muls(xLocal, xLocal, -1, this->processDataNum);
        Exp(xLocal, xLocal, this->processDataNum);
        Adds(xLocal, xLocal, 1, this->processDataNum);
        Reciprocal(xLocal, xLocal, this->processDataNum);
        
        Muls(gradXLocal, xLocal, -1, this->processDataNum);
        Adds(gradXLocal, gradXLocal, 1, this->processDataNum);
        Mul(gradXLocal, gradXLocal, yLocal, this->processDataNum);
        Add(gradXLocal, gradXLocal, xLocal, this->processDataNum);
    }
    if (std::is_same<T, half>::value) {
        LocalTensor<float> tmpLocal = tmp.Get<float>();
        LocalTensor<float> p1 = tmpLocal;
        LocalTensor<float> p2 = tmpLocal[this->tileDataNum];
        LocalTensor<float> p3 = tmpLocal[2 * this->tileDataNum];
        LocalTensor<float> p4 = tmpLocal[3 * this->tileDataNum];
        Cast(p1, gradLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(p2, xLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(p3, yLocal, RoundMode::CAST_NONE, this->processDataNum);
    
        Muls(p2, p2, this->scale, this->processDataNum);
        Muls(p3, p3, this->scale, this->processDataNum);

        Muls(p2, p2, -1, this->processDataNum);
        Exp(p2, p2, this->processDataNum);
        Adds(p2, p2, 1, this->processDataNum);
        Reciprocal(p2, p2, this->processDataNum);
        
        Muls(p4, p2, -1, this->processDataNum);
        Adds(p4, p4, 1, this->processDataNum);
        Mul(p4, p4, p3, this->processDataNum);
        Add(p4, p4, p2, this->processDataNum);
        
        Cast(gradXLocal, p4, RoundMode::CAST_ODD, this->processDataNum);
    }
    
    if (std::is_same<T, bfloat16_t>::value) {
        LocalTensor<float> tmpLocal = tmp.Get<float>();
        LocalTensor<float> p1 = tmpLocal;
        LocalTensor<float> p2 = tmpLocal[this->tileDataNum];
        LocalTensor<float> p3 = tmpLocal[2 * this->tileDataNum];
        LocalTensor<float> p4 = tmpLocal[3 * this->tileDataNum];
        Cast(p1, gradLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(p2, xLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(p3, yLocal, RoundMode::CAST_NONE, this->processDataNum);
    
        Muls(p2, p2, this->scale, this->processDataNum);
        Muls(p3, p3, this->scale, this->processDataNum);

        Muls(p2, p2, -1, this->processDataNum);
        Exp(p2, p2, this->processDataNum);
        Adds(p2, p2, 1, this->processDataNum);
        Reciprocal(p2, p2, this->processDataNum);
        
        Muls(p4, p2, -1, this->processDataNum);
        Adds(p4, p4, 1, this->processDataNum);
        Mul(p4, p4, p3, this->processDataNum);
        Add(p4, p4, p2, this->processDataNum);
        
        Cast(gradXLocal, p4, RoundMode::CAST_RINT, this->processDataNum);
    }

    outQueue.EnQue<T>(gradXLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void SwishGrad<T>::Process()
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

} // namespace NsSwishGrad
#endif // SWISH_GRAD_H