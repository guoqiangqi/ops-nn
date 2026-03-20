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
 * \file diag_custom.h
 * \brief
 */
#ifndef __DIAG_CUSTOM_H__
#define __DIAG_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "diag_custom_tiling_data.h"
#include "diag_custom_tiling_key.h"

namespace NsDiagCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class DiagCustom {
public:
    __aicore__ inline DiagCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, DiagCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t globalIdx, int32_t colIdx);
    __aicore__ inline void Compute(uint32_t localIdx, int32_t colIdx);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> rowBuf;

    GlobalTensor<float> xGm;
    GlobalTensor<float> yGm;

    uint32_t n;
    int32_t diagonal;
    uint32_t elementsPerCore;
    uint32_t tileRows;
    uint32_t innerLoops;
    uint32_t coreStart;
    uint32_t blockIdx;
};

__aicore__ inline void DiagCustom::Init(GM_ADDR x, GM_ADDR y, DiagCustomTilingData* tiling_data)
{
    // 从tiling数据获取参数
    n = tiling_data->n;
    diagonal = tiling_data->diagonal;
    elementsPerCore = tiling_data->elementsPerCore;
    tileRows = tiling_data->tileRows;
    innerLoops = tiling_data->innerLoops;

    // 获取核心ID并计算起始位置
    blockIdx = GetBlockIdx();
    coreStart = blockIdx * elementsPerCore;

    // 设置GlobalBuffer
    xGm.SetGlobalBuffer((__gm__ float*)x, n);
    yGm.SetGlobalBuffer((__gm__ float*)y, n * n);

    // 初始化队列
    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileRows * sizeof(float));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, n * sizeof(float));
    pipe.InitBuffer(rowBuf, n * sizeof(float));
}

__aicore__ inline void DiagCustom::Process()
{
    // 主循环：遍历每个tile
    for (uint32_t i = 0; i < innerLoops; i++) {
        // 计算当前tile的起始位置
        uint32_t tileStart = coreStart + i * tileRows;
        
        // 检查是否超出范围
        if (tileStart >= n) {
            break;
        }
        
        // 计算当前tile的实际行数
        uint32_t currentTileRows = tileRows;
        if (tileStart + currentTileRows > n) {
            currentTileRows = n - tileStart;
        }
        if (currentTileRows == 0) {
            break;
        }
        
        // 加载输入数据
        CopyIn(i);
        
        // 处理当前tile的每一行
        for (uint32_t j = 0; j < currentTileRows; j++) {
            uint32_t globalIdx = tileStart + j;
            if (globalIdx >= n) {
                break;
            }
            
            // 计算对角线位置
            int32_t colIdx = static_cast<int32_t>(globalIdx) + diagonal;
            
            // 检查列索引是否有效
            if (colIdx >= 0 && colIdx < static_cast<int32_t>(n)) {
                Compute(j, colIdx);
                CopyOut(globalIdx, colIdx);
            }
        }
    }
}

__aicore__ inline void DiagCustom::CopyIn(uint32_t loopIdx)
{
    uint32_t tileStart = coreStart + loopIdx * tileRows;
    
    // 检查是否超出范围
    if (tileStart >= n) {
        return;
    }
    
    // 计算实际要加载的元素数量
    uint32_t currentTileRows = tileRows;
    if (tileStart + currentTileRows > n) {
        currentTileRows = n - tileStart;
    }
    
    // 分配输入buffer
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    
    // 检查是否32字节对齐
    bool isAligned = (currentTileRows * sizeof(float)) % 32 == 0;
    
    if (isAligned) {
        // 32字节对齐，使用DataCopy
        DataCopy(xLocal, xGm[tileStart], currentTileRows);
    } else {
        // 非32字节对齐，使用DataCopyPad
        DataCopyPad(xLocal, xGm[tileStart], 
            DataCopyParams{1, static_cast<uint16_t>(currentTileRows * sizeof(float)), 0, 0},
            DataCopyPadParams{false, 0, 0, 0});
    }
    
    // 入队
    inQueueX.EnQue(xLocal);
}

__aicore__ inline void DiagCustom::Compute(uint32_t localIdx, int32_t colIdx)
{
    // 获取输入数据
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    LocalTensor<float> rowLocal = rowBuf.Get<float>();
    
    // 将整个行初始化为0
    Duplicate(rowLocal, 0.0f, n);
    
    // 获取输入值并设置到对角线位置
    float val = xLocal.GetValue(localIdx);
    rowLocal.SetValue(static_cast<uint32_t>(colIdx), val);
    
    // 释放输入buffer
    inQueueX.FreeTensor(xLocal);
}

__aicore__ inline void DiagCustom::CopyOut(uint32_t globalIdx, int32_t colIdx)
{
    // 计算输出行的偏移
    uint32_t rowOffset = globalIdx * n;

    // 获取计算结果
    LocalTensor<float> rowLocal = rowBuf.Get<float>();

    // 检查是否32字节对齐
    bool isAligned = (n * sizeof(float)) % 32 == 0;

    if (isAligned) {
        // 32字节对齐，使用DataCopy
        DataCopy(yGm[rowOffset], rowLocal, n);
    } else {
        // 非32字节对齐，使用DataCopyPad
        DataCopyPad(yGm[rowOffset], rowLocal,
            {1, static_cast<uint16_t>(n * sizeof(float)), 0, 0});
    }
}

// __aicore__ inline void DiagCustom<T>::CopyIn(/*参数列表*/)
// {
// }

// __aicore__ inline void DiagCustom<T>::CopyOut(/*参数列表*/)
// {
// }

// __aicore__ inline void DiagCustom<T>::Compute(/*参数列表*/)
// {
// }

// __aicore__ inline void DiagCustom<T>::Process()
// {
//     for (int32_t i = 0; i < /*循环次数*/; i++) {
//         CopyIn(/*参数列表*/);
//         Compute(/*参数列表*/);
//         CopyOut(/*参数列表*/);
//     }
// }

} // namespace NsDiagCustom
#endif // DIAG_CUSTOM_H