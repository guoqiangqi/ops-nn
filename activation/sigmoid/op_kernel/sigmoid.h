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
 * \file sigmoid.h
 * \brief
 */
#ifndef SIGMOID_H
#define SIGMOID_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_tiling_data.h"
#include "sigmoid_tiling_key.h"

namespace MySigmoid {

using namespace AscendC;

template <typename TYPE_X, uint64_t BUFFER_NUM>
class KernelSigmoid {
public:
    __aicore__ inline KernelSigmoid() {};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, const SigmoidTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute();

private:
    TPipe* pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    
    TBuf<QuePosition::VECCALC> tmpCommon;
    TBuf<QuePosition::VECCALC> tmpForCast;

    GlobalTensor<TYPE_X> xGm;
    GlobalTensor<TYPE_X> yGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_X, uint64_t BUFFER_NUM>
__aicore__ inline void KernelSigmoid<TYPE_X, BUFFER_NUM>::Init(
    GM_ADDR x, GM_ADDR y, const SigmoidTilingData* tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    uint64_t coreId = GetBlockIdx();
    uint64_t globalBufferIndex = tilingData->bigCoreDataNum * coreId;
    this->tileDataNum = tilingData->tileDataNum;

    if (coreId < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreId - tilingData->tailBlockNum);
    }

    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferIndex, this->coreDataNum);

    this->pipe = pipeIn;
    pipe->InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));

    if constexpr (std::is_same_v<TYPE_X, bfloat16_t> || std::is_same_v<TYPE_X, half> || std::is_same_v<TYPE_X, int16_t>) { 
        pipe->InitBuffer(tmpForCast, tileDataNum * sizeof(float));
        pipe->InitBuffer(tmpCommon, tileDataNum * sizeof(float));
        LocalTensor<float> oneLocal = tmpCommon.Get<float>();
        
        Duplicate(oneLocal, 1.0f, tileDataNum);
    } else if constexpr (std::is_same_v<TYPE_X, float>){ 
        pipe->InitBuffer(tmpCommon, tileDataNum * sizeof(float));
        LocalTensor<float> oneLocal = tmpCommon.Get<float>();
        
        Duplicate(oneLocal, 1.0f, tileDataNum);
    } else if constexpr (std::is_same_v<TYPE_X, int8_t> || std::is_same_v<TYPE_X, uint8_t>) { 
        pipe->InitBuffer(tmpForCast, tileDataNum * sizeof(half));
        pipe->InitBuffer(tmpCommon, tileDataNum * sizeof(half));
        LocalTensor<half> oneLocal = tmpCommon.Get<half>();
        
        Duplicate(oneLocal, static_cast<half>(1.0f), tileDataNum);
    }
}

template <typename TYPE_X, uint64_t BUFFER_NUM>
__aicore__ inline void KernelSigmoid<TYPE_X, BUFFER_NUM>::CopyIn(int32_t progress)
{
    LocalTensor<TYPE_X> xLocal = inQueueX.template AllocTensor<TYPE_X>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.template EnQue(xLocal);
}

template <typename TYPE_X, uint64_t BUFFER_NUM>
__aicore__ inline void KernelSigmoid<TYPE_X, BUFFER_NUM>::CopyOut(int32_t progress)
{
    LocalTensor<TYPE_X> yLocal = outQueueY.template DeQue<TYPE_X>();
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.template FreeTensor(yLocal);
}

template <typename TYPE_X, uint64_t BUFFER_NUM>
__aicore__ inline void KernelSigmoid<TYPE_X, BUFFER_NUM>::Compute()
{
    LocalTensor<TYPE_X> xLocal = inQueueX.template DeQue<TYPE_X>();
    LocalTensor<TYPE_X> yLocal = outQueueY.template AllocTensor<TYPE_X>();

    if constexpr (std::is_same_v<TYPE_X, bfloat16_t> || std::is_same_v<TYPE_X, half> || 
                    std::is_same_v<TYPE_X, int16_t>) {
        LocalTensor<float> computeTensor = tmpForCast.Get<float>();
        LocalTensor<float> oneLocal = tmpCommon.Get<float>();
        
        Cast(computeTensor, xLocal, RoundMode::CAST_NONE, processDataNum);

        Muls(computeTensor, computeTensor, -1.0f, processDataNum);
        Exp(computeTensor, computeTensor, processDataNum);
        Adds(computeTensor, computeTensor, 1.0f, processDataNum);
        Div(computeTensor, oneLocal, computeTensor, processDataNum);
        
        // if constexpr (std::is_same_v<TYPE_X, bfloat16_t> || std::is_same_v<TYPE_X, half>) {
            Cast(yLocal, computeTensor, RoundMode::CAST_ROUND, processDataNum);
        // }
        // if constexpr (std::is_same_v<TYPE_X, int16_t>) {
        //     Cast(yLocal, computeTensor, RoundMode::CAST_TRUNC, processDataNum);
        // }

    } else if constexpr (std::is_same_v<TYPE_X, float>){
        LocalTensor<float> oneLocal = tmpCommon.Get<float>();
        Muls(xLocal, xLocal, -1.0f, processDataNum);
        Exp(xLocal, xLocal, processDataNum);
        Adds(xLocal, xLocal, 1.0f, processDataNum);
        Div(yLocal, oneLocal, xLocal, processDataNum);
    } else if constexpr (std::is_same_v<TYPE_X, int8_t> || std::is_same_v<TYPE_X, uint8_t>) {
        LocalTensor<half> computeTensor = tmpForCast.Get<half>();
        LocalTensor<half> oneLocal = tmpCommon.Get<half>();
        
        Cast(computeTensor, xLocal, RoundMode::CAST_NONE, processDataNum);

        Muls(computeTensor, computeTensor, static_cast<half>(-1.0f), processDataNum);
        Exp(computeTensor, computeTensor, processDataNum);
        Adds(computeTensor, computeTensor, static_cast<half>(1.0f), processDataNum);
        Div(computeTensor, oneLocal, computeTensor, processDataNum);
        
        // Cast(yLocal, computeTensor, RoundMode::CAST_TRUNC, processDataNum);
        Cast(yLocal, computeTensor, RoundMode::CAST_ROUND, processDataNum);
    }

    outQueueY.template EnQue<TYPE_X>(yLocal);
    inQueueX.template FreeTensor(xLocal);
}

template <typename TYPE_X, uint64_t BUFFER_NUM>
__aicore__ inline void KernelSigmoid<TYPE_X, BUFFER_NUM>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute();
        CopyOut(i);
    }
    
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute();
    CopyOut(loopCount - 1);
}

} // namespace MySigmoid
#endif // SIGMOID_H