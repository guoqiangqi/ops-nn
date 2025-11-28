/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad.h
 * \brief
 */
#ifndef SIGMOID_GRAD_H
#define SIGMOID_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_grad_tiling_data.h"
#include "sigmoid_grad_tiling_key.h"

namespace MySigmoidGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X>
class KernelSigmoidGrad {
public:
    __aicore__ inline KernelSigmoidGrad(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNuma);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp3;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;
    AscendC::GlobalTensor<TYPE_X> zGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_X>
__aicore__ inline void KernelSigmoidGrad<TYPE_X>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
    }
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferIndex, this->coreDataNum);
    zGm.SetGlobalBuffer((__gm__ TYPE_X*)z + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
    if constexpr (!std::is_same_v<TYPE_X, float32_t>) {
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
    }
}

template <typename TYPE_X>
__aicore__ inline void KernelSigmoidGrad<TYPE_X>::CopyIn(int32_t progress)
{
    uint32_t offset = progress * this->tileDataNum;
    uint32_t remain = this->coreDataNum - offset;
    uint32_t cpSize = (this->processDataNum < remain) ? this->processDataNum : remain;
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = inQueueY.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[offset], cpSize);
    AscendC::DataCopy(yLocal, yGm[offset], cpSize);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSigmoidGrad<TYPE_X>::CopyOut(int32_t progress)
{
    uint32_t offset = progress * this->tileDataNum;
    uint32_t remain = this->coreDataNum - offset;
    uint32_t cpSize = (this->processDataNum < remain) ? this->processDataNum : remain;
    AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.DeQue<TYPE_X>();
    AscendC::DataCopy(zGm[offset], zLocal, cpSize);
    outQueueZ.FreeTensor(zLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSigmoidGrad<TYPE_X>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = inQueueY.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> zLocal = outQueueZ.AllocTensor<TYPE_X>();
    AscendC::LocalTensor<float> p1 = tmp1.Get<float>();
    AscendC::Duplicate(p1, 1.0f, this->processDataNum);
    if constexpr (!std::is_same_v<TYPE_X, float32_t>) {
        AscendC::LocalTensor<float> xFP32 = tmp2.Get<float>();
        AscendC::LocalTensor<float> yFP32 = tmp3.Get<float>();
        AscendC::Cast(xFP32, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yFP32, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(p1, p1, yFP32, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(p1, p1, yFP32, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(xFP32, xFP32, p1, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zLocal, xFP32, AscendC::RoundMode::CAST_RINT, this->processDataNum);
    } else {
        AscendC::Sub(p1, p1, yLocal, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(p1, p1, yLocal, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(zLocal, xLocal, p1, this->processDataNum);
    }
    outQueueZ.EnQue<TYPE_X>(zLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSigmoidGrad<TYPE_X>::Process()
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

} // namespace MySigmoidGrad
#endif // SIGMOID_GRAD_H
