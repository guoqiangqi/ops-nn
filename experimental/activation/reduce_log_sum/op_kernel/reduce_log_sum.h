/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file reduce_log_sum.h
 * \brief
 */

#ifndef REDUCE_LOG_SUM_H
#define REDUCE_LOG_SUM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_tiling_data.h"
#include "reduce_log_sum_tiling_key.h"

// 添加数学函数头文件用于Ln
#include "math.h"

namespace MyReduceLogSum{

using namespace AscendC;
using namespace std;

constexpr int32_t BUFFER_NUM = 2;
constexpr size_t MAX_DIM_NUM = 20;
constexpr int32_t MAX_GATHERMASK_NUM = 512;
    
template <typename TYPE_X, typename TYPE_Y>
class KernelReduceLogSum {
public:
    __aicore__ inline KernelReduceLogSum(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, ReduceLogSumTilingData& tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t Offset);
    __aicore__ inline void CopyOut(uint32_t Offset);
    __aicore__ inline void Compute();
    __aicore__ inline void CalOffset(uint32_t i, uint32_t k, uint32_t l, uint32_t &Offset);

private:
    TPipe pipe;
    
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> sumBuf;
    
    GlobalTensor<TYPE_X> xGm;
    GlobalTensor<TYPE_Y> yGm;    
    LocalTensor<float> sum; 
    
    uint32_t cycleDataNum;
    uint32_t cycleNum;
    uint32_t coreDataNum;
    uint32_t tileDataNum;
    uint32_t tileNum;
    uint32_t tailDataNum;
    uint32_t axesNum;
    uint32_t shapeDimNum;
    uint32_t inputNum;
    uint32_t processDataNum;
    uint32_t globalBufferIndex; 
    
    int32_t axes[MAX_DIM_NUM];
    int32_t shapeNum[MAX_DIM_NUM];
    int32_t reduceMask[MAX_DIM_NUM];
    int32_t strides[MAX_DIM_NUM];
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::Init(GM_ADDR x, GM_ADDR y, ReduceLogSumTilingData& tiling)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreId = GetBlockIdx();
    globalBufferIndex = (tiling.coreDataNum + 1) * coreId;
    if (coreId < tiling.tailCoreNum) {
        this->coreDataNum = tiling.coreDataNum + 1;
    } else {
        this->coreDataNum = tiling.coreDataNum;
        globalBufferIndex -= (coreId - tiling.tailCoreNum);
    }
    // 加载tiling参数
    this->tileDataNum = tiling.tileDataNum;
    this->tileNum = tiling.tileNum;
    this->tailDataNum = tiling.tailDataNum;
    this->cycleDataNum = tiling.cycleDataNum;
    this->cycleNum = tiling.cycleNum;
    this->inputNum = tiling.inputNum;
    this->shapeDimNum = tiling.shapeDimNum;
    this->axesNum = tiling.axesNum;

    for (int32_t i = 0; i < MAX_DIM_NUM; i++) {
        this->shapeNum[i] = tiling.shapeNum[i];
        this->strides[i] = tiling.strides[i];
        this->reduceMask[i] = tiling.reduceMask[i];
        this->axes[i] = tiling.axes[i];
    }

    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x, this->inputNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
    
    // 修正1：添加缺失的分号
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, sizeof(TYPE_Y));
    pipe.InitBuffer(sumBuf, sizeof(float));
    pipe.InitBuffer(workBuf, this->tileDataNum * sizeof(float));
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::CopyIn(uint32_t Offset)
{
    LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    uint32_t blockLen = sizeof(TYPE_X);
    uint32_t srcStride = (strides[axes[axesNum - 1]] - 1) * (uint32_t)sizeof(TYPE_X);
    DataCopyExtParams copyParams = {(uint16_t)processDataNum, blockLen, srcStride, 0, 0};
    DataCopyPadExtParams<TYPE_X> padParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm[Offset], copyParams, padParams);
    inQueueX.EnQue(xLocal);  
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::CopyOut(uint32_t Offset)
{
    LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
    DataCopyExtParams copyParams = {(uint16_t)1, sizeof(TYPE_Y), 0, 0, 0};
    DataCopyPad(yGm[Offset], yLocal, copyParams);
    outQueueY.FreeTensor(yLocal);
}

// template <typename TYPE_X, typename TYPE_Y>
// __aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::Compute()
// {
//     LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
//     LocalTensor<float> work = workBuf.Get<float>();
//     LocalTensor<float> xFloat = work;
    
//     // 修正2：AI Core中不能使用static_cast在浮点和整数之间转换
//     // 使用AscendC的Cast指令进行类型转换
//     if constexpr (std::is_same_v<TYPE_X, half>) {
//         // float16 -> float32 使用Cast指令
//         Cast(xFloat, xLocal, RoundMode::CAST_NONE, processDataNum);
//     }
//     else if constexpr (std::is_same_v<TYPE_X, float>) {
//         // 已经是float，直接复制
//         // 使用DataCopy或者直接从xLocal读取到xFloat
//         for (uint32_t i = 0; i < processDataNum; i++) {
//             // 避免static_cast，使用赋值操作
//             xFloat[i] = xLocal[i];
//         }
//     }
//     else {
//         // 其他类型，使用Cast转换到float
//         Cast(xFloat, xLocal, RoundMode::CAST_NONE, processDataNum);
//     }
    
//     // 修正3：ReduceLogSum不是内置函数，需要自己实现或使用ReduceSum + Ln
//     // 方案：使用ReduceSum累加，然后在外面做Ln
//     // 或者使用循环手动累加
    
//     // 使用AscendC的ReduceSum API（如果存在）或手动实现
//     // 这里使用简单的循环累加（因为tile大小可控）
//     float localSum = 0.0f;
//     for (uint32_t i = 0; i < processDataNum; i++) {
//         localSum += xFloat[i];
//     }
    
//     // 累加到全局sum
//     sum[0] += localSum;
    
//     inQueueX.FreeTensor(xLocal);
// }

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::Compute()
{
    LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> xFloat = work;
    
    // 类型转换：使用 Cast 指令
    if constexpr (std::is_same_v<TYPE_X, half>) {
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, processDataNum);
    }
    else if constexpr (std::is_same_v<TYPE_X, float>) {
        // float -> float，直接复制
        DataCopy(xFloat, xLocal, processDataNum);
    }
    else {
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, processDataNum);
    }
    
    // 使用 AscendC 的 ReduceSum 或 Add 进行累加
    // 方案1：使用 ReduceSum API（如果支持）
    // ReduceSum(sum, xFloat, work, processDataNum);
    
    // 方案2：使用 Add 指令循环累加
    // 先将第一个元素加到 sum
    if (processDataNum > 0) {
        // 使用 LocalTensor 的 GetValue 方法读取值
        float firstVal = xFloat.GetValue(0);
        float currentSum = sum.GetValue(0);
        sum.SetValue(0, currentSum + firstVal);
        
        // 剩余元素累加
        for (uint32_t i = 1; i < processDataNum; i++) {
            float val = xFloat.GetValue(i);
            currentSum = sum.GetValue(0);
            sum.SetValue(0, currentSum + val);
        }
    }
    
    inQueueX.FreeTensor(xLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::CalOffset(uint32_t i, uint32_t k, uint32_t j, uint32_t &Offset) 
{
    int32_t shapeIdx[MAX_DIM_NUM] = {0};
    Offset = 0;
    // 计算输出索引（非规约轴）
    uint32_t tmp = globalBufferIndex + k;
    for (int32_t l = shapeDimNum - 1; l >= 0; l--) {
        if (reduceMask[l]) {
            continue;
        }
        shapeIdx[l] = tmp % shapeNum[l];
        tmp /= shapeNum[l];
    }
    // 计算规约轴上的索引
    tmp = i * cycleDataNum + j;
    for (int32_t l = shapeDimNum - 1; l >= 0; l--) {
        if (reduceMask[l]) {
            shapeIdx[l] = tmp % shapeNum[l];
            tmp /= shapeNum[l];
        }
    }
    // 计算线性偏移
    for (uint32_t l = 0; l < shapeDimNum; l++) {
        Offset += shapeIdx[l] * strides[l];
    }
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSum<TYPE_X, TYPE_Y>::Process()
{
    sum = sumBuf.Get<float>();
    for (int k = 0; k < coreDataNum; k++) {
        // 初始化sum为0
        Duplicate(sum, 0.0f, 1);
        
        uint32_t CopyInOffset = 0;
        // 遍历规约轴上的分组
        for (uint32_t i = 0; i < cycleNum; i++) {
            // compute
            uint32_t loopCount = tailDataNum > 0 ? this->tileNum - 1 : this->tileNum;
            for (uint32_t j = 0; j < loopCount; j++) {
                uint32_t tileOffset = j * tileDataNum;
                CalOffset(i, k, tileOffset, CopyInOffset);
                processDataNum = tileDataNum;
                CopyIn(CopyInOffset);
                Compute();
            }
            if (tailDataNum) {
                uint32_t tileOffset = (tileNum - 1) * tileDataNum;
                processDataNum = tailDataNum;
                CalOffset(i, k, tileOffset, CopyInOffset);
                CopyIn(CopyInOffset);
                Compute();
            }
        }
        
        // 计算Ln(sum)
        LocalTensor<TYPE_Y> outputLocal = outQueueY.AllocTensor<TYPE_Y>();
        
        // 使用AscendC的Ln指令
        Ln(sum, sum, 1);
        
        if constexpr (std::is_same_v<TYPE_X, half>) {
            Cast(outputLocal, sum, RoundMode::CAST_ROUND, 1);
        } else {
            outputLocal[0] = sum[0];
        }
        outQueueY.EnQue(outputLocal);
        CopyOut(k);
    }
}

} // namespace MyReduceLogSum

#endif // REDUCE_LOG_SUM_H
