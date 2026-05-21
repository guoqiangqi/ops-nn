/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file silu_grad.h
 */
#ifndef SILU_GRAD_H
#define SILU_GRAD_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_grad_tiling_data.h"
#include "silu_grad_tiling_key.h"

namespace NsSiluGrad {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelSiluGrad {
public:
    __aicore__ inline KernelSiluGrad() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDY_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDX_;

    TBuf<QuePosition::VECCALC> tmpBuf1_;
    TBuf<QuePosition::VECCALC> tmpBuf2_;

    TBuf<QuePosition::VECCALC> castDYBuf_;
    TBuf<QuePosition::VECCALC> castXBuf_;
    TBuf<QuePosition::VECCALC> castDXBuf_;

    GlobalTensor<T> dyGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> dxGm_;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename T>
__aicore__ inline void KernelSiluGrad<T>::Init(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = GetBlockIdx();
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
    dyGm_.SetGlobalBuffer((__gm__ T*)dy + globalBufferIndex, this->coreDataNum);
    xGm_.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    dxGm_.SetGlobalBuffer((__gm__ T*)dx + globalBufferIndex, this->coreDataNum);

    if constexpr (!std::is_same_v<T, float>) {
        pipe_.InitBuffer(castDYBuf_, this->tileDataNum * sizeof(float));
        pipe_.InitBuffer(castXBuf_, this->tileDataNum * sizeof(float));
        pipe_.InitBuffer(castDXBuf_, this->tileDataNum * sizeof(float));
    }
    pipe_.InitBuffer(inQueueDY_, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe_.InitBuffer(inQueueX_, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe_.InitBuffer(outQueueDX_, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe_.InitBuffer(tmpBuf1_, this->tileDataNum * sizeof(float));
    pipe_.InitBuffer(tmpBuf2_, this->tileDataNum * sizeof(float));
}

template <typename T>
__aicore__ inline void KernelSiluGrad<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> dyLocal = inQueueDY_.AllocTensor<T>();
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopy(dyLocal, dyGm_[progress * this->tileDataNum], this->processDataNum);
    DataCopy(xLocal, xGm_[progress * this->tileDataNum], this->processDataNum);
    inQueueDY_.EnQue(dyLocal);
    inQueueX_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelSiluGrad<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> dxLocal = outQueueDX_.DeQue<T>();
    DataCopy(dxGm_[progress * this->tileDataNum], dxLocal, this->processDataNum);
    outQueueDX_.FreeTensor(dxLocal);
}

template <typename T>
__aicore__ inline void KernelSiluGrad<T>::Compute(int32_t progress)
{
    (void)progress;
    if constexpr (std::is_same_v<T, float>) {
        LocalTensor<float> dyLocal = inQueueDY_.DeQue<float>();
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        LocalTensor<float> dxLocal = outQueueDX_.AllocTensor<float>();
        LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2_.Get<float>();

        // SiLU 梯度公式: dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        Muls(tmp1, xLocal, -1.0f, this->processDataNum);
        Exp(tmp1, tmp1, this->processDataNum);
        Adds(tmp1, tmp1, 1.0f, this->processDataNum);
        Duplicate(dxLocal, 1.0f, this->processDataNum);
        Div(tmp2, dxLocal, tmp1, this->processDataNum);
        Duplicate(dxLocal, 1.0f, this->processDataNum);
        Sub(tmp1, dxLocal, tmp2, this->processDataNum);
        Mul(tmp1, xLocal, tmp1, this->processDataNum);
        Adds(tmp1, tmp1, 1.0f, this->processDataNum);
        Mul(tmp1, tmp2, tmp1, this->processDataNum);
        Mul(dxLocal, dyLocal, tmp1, this->processDataNum);

        outQueueDX_.EnQue<float>(dxLocal);
        inQueueDY_.FreeTensor(dyLocal);
        inQueueX_.FreeTensor(xLocal);
    } else {
        LocalTensor<T> dyLocal = inQueueDY_.DeQue<T>();
        LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
        LocalTensor<T> dxLocal = outQueueDX_.AllocTensor<T>();
        LocalTensor<float> dyCalc = castDYBuf_.Get<float>();
        LocalTensor<float> xCalc = castXBuf_.Get<float>();
        LocalTensor<float> dxCalc = castDXBuf_.Get<float>();
        LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2_.Get<float>();

        Cast(dyCalc, dyLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(xCalc, xLocal, RoundMode::CAST_NONE, this->processDataNum);

        // SiLU 梯度公式: dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        Muls(tmp1, xCalc, -1.0f, this->processDataNum);
        Exp(tmp1, tmp1, this->processDataNum);
        Adds(tmp1, tmp1, 1.0f, this->processDataNum);
        Duplicate(dxCalc, 1.0f, this->processDataNum);
        Div(tmp2, dxCalc, tmp1, this->processDataNum);
        Duplicate(dxCalc, 1.0f, this->processDataNum);
        Sub(tmp1, dxCalc, tmp2, this->processDataNum);
        Mul(tmp1, xCalc, tmp1, this->processDataNum);
        Adds(tmp1, tmp1, 1.0f, this->processDataNum);
        Mul(tmp1, tmp2, tmp1, this->processDataNum);
        Mul(dxCalc, dyCalc, tmp1, this->processDataNum);

        Cast(dxLocal, dxCalc, RoundMode::CAST_RINT, this->processDataNum);
        outQueueDX_.EnQue<T>(dxLocal);
        inQueueDY_.FreeTensor(dyLocal);
        inQueueX_.FreeTensor(xLocal);
    }
}

template <typename T>
__aicore__ inline void KernelSiluGrad<T>::Process()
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

} // namespace NsSiluGrad

#endif // SILU_GRAD_H
