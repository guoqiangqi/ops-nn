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

constexpr int32_t BUFFER_NUM = 2;

template <uint32_t schMode>
class KernelSigmoid {
public:
    __aicore__ inline KernelSigmoid() {};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute();
    __aicore__ inline void ComputePoly();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    
    TBuf<QuePosition::VECCALC> tmpCommon;
    // 专门用于类型转换的 buffer (bf16/fp16 -> float)
    TBuf<QuePosition::VECCALC> tmpForCast;
    // 用于 需要类型转换 计算路径中的 1.0 (float)
    LocalTensor<float> ones_float;
    // 用于 保持原类型 计算路径中的 1.0
    LocalTensor<DTYPE_X> ones;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <uint32_t schMode>
__aicore__ inline void KernelSigmoid<schMode>::Init(
    GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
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

    xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_Y));

    if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> || std::is_same_v<DTYPE_X, half>) { 
        // 这里的条件包含了 bf16，或者特定情况下的 fp16，都需要 cast 为 float 计算
        pipe.InitBuffer(tmpForCast, tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpCommon, tileDataNum * sizeof(float));
        ones_float = tmpCommon.Get<float>();
        
        constexpr float one_val = 1.0f;
        Duplicate(ones_float, one_val, tileDataNum); // 初始化浮点数 1.0, 用于最后取倒数
    } else if constexpr (std::is_same_v<DTYPE_X, float>){ 
        // 直接使用原类型计算 (fp16 / fp32)
        pipe.InitBuffer(tmpCommon, tileDataNum * sizeof(DTYPE_X));
        ones = tmpCommon.Get<DTYPE_X>();
        
        DTYPE_X one_val = static_cast<DTYPE_X>(1.0f); // DTYPE_X 可能为half， half不是基础数据类型，不支持constexpr
        Duplicate(ones, one_val, tileDataNum);
    }
}

template <uint32_t schMode>
__aicore__ inline void KernelSigmoid<schMode>::CopyIn(int32_t progress)
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <uint32_t schMode>
__aicore__ inline void KernelSigmoid<schMode>::CopyOut(int32_t progress)
{
    LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

// 标准 Sigmoid 计算 (1 / (1 + exp(-x)))
template <uint32_t schMode>
__aicore__ inline void KernelSigmoid<schMode>::Compute()
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
    LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

    // 处理 需要类型转换 情况
    if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> || 
        std::is_same_v<DTYPE_X, half>) {
        // 获取 float 类型的临时 buffer
        LocalTensor<float> computeTensor = tmpForCast.Get<float>();
        
        Cast(computeTensor, xLocal, RoundMode::CAST_NONE, processDataNum);

        // 计算 Sigmoid (float)
        // x = -x
        Muls(computeTensor, computeTensor, -1.0f, processDataNum);
        // x = exp(x)
        Exp(computeTensor, computeTensor, processDataNum);
        // x = x + 1
        Adds(computeTensor, computeTensor, 1.0f, processDataNum);
        // y = 1 / x (使用 ones_float)
        Div(computeTensor, ones_float, computeTensor, processDataNum);

        Cast(yLocal, computeTensor, RoundMode::CAST_ROUND, processDataNum);

    } else if constexpr (std::is_same_v<DTYPE_X, float>){
        // 类型不变
        DTYPE_X n_one_val = static_cast<DTYPE_X>(-1.0f);
        DTYPE_X one_val = static_cast<DTYPE_X>(1.0f);

        Muls(xLocal, xLocal, n_one_val, processDataNum);
        Exp(xLocal, xLocal, processDataNum);
        Adds(xLocal, xLocal, one_val, processDataNum);
        Div(yLocal, ones, xLocal, processDataNum);
    }

    outQueueY.EnQue<DTYPE_Y>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <uint32_t schMode>
__aicore__ inline void KernelSigmoid<schMode>::Process()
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