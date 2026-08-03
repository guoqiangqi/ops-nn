/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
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
 * \file squared_relu.h
 * \brief SquaredRelu算子Kernel实现
 *
 * 计算公式： y = relu(x)^2 = (max(x, 0))^2
 */

#ifndef SQUARED_RELU_H_
#define SQUARED_RELU_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "squared_relu_tiling_data.h"
#include "squared_relu_tiling_key.h"

namespace NsSquaredRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelSquaredRelu {
public:
    __aicore__ inline KernelSquaredRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquaredReluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;

    GlobalTensor<T> xGM;
    GlobalTensor<T> yGM;

    uint32_t coreDataNum = 0;
    uint32_t tileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t processDataNum = 0;
};

template <typename T>
__aicore__ inline void KernelSquaredRelu<T>::Init(GM_ADDR x, GM_ADDR y, const SquaredReluTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = GetBlockIdx();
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
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) *
                             (coreIdx - tilingData->tailBlockNum);
    }

    xGM.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    yGM.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(xQueue, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(yQueue, BUFFER_NUM, this->tileDataNum * sizeof(T));
}

template <typename T>
__aicore__ inline void KernelSquaredRelu<T>::Process()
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

template <typename T>
__aicore__ inline void KernelSquaredRelu<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> xLocal = xQueue.AllocTensor<T>();
    // 使用DataCopyPad支持尾部tile非32B对齐搬运，blockLen按实际元素字节数精确搬运
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
    DataCopyPad(xLocal, xGM[progress * this->tileDataNum], copyParams, padParams);
    xQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelSquaredRelu<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> yLocal = yQueue.DeQue<T>();
    // 使用DataCopyPad支持尾部tile非32B对齐搬运，仅写回实际有效元素，避免覆盖后续数据
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->processDataNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGM[progress * this->tileDataNum], yLocal, copyParams);
    yQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelSquaredRelu<T>::Compute(int32_t progress)
{
    LocalTensor<T> xLocal = xQueue.DeQue<T>();
    LocalTensor<T> yLocal = yQueue.AllocTensor<T>();

    // x = max(x, 0)，原地 relu（用法同 activation/relu/op_kernel/relu.h）
    Relu(xLocal, xLocal, this->processDataNum);
    // y = relu(x) * relu(x)
    Mul(yLocal, xLocal, xLocal, this->processDataNum);

    yQueue.EnQue(yLocal);
    xQueue.FreeTensor(xLocal);
}

} // namespace NsSquaredRelu

#endif // SQUARED_RELU_H_
