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
 * \file glu.cpp
 * \brief GLU算子Kernel实现（arch35）
 */
#include "glu.h"

namespace Glu {

// 初始化函数
template <typename T>
__aicore__ inline void KernelGlu<T>::Init(GM_ADDR x, GM_ADDR y, const GluTilingData& tilingData)
{
    this->tilingData = &tilingData;
    blockId = GetBlockID();
    blockDim = GetBlockDim();

    // 设置GM地址
    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    // 初始化UB缓冲区
    // 输入缓冲区（包含a和b两部分）
    uint32_t ubSize = tilingData.tileLength * 2 * sizeof(T);
    ubInputX = ubAllocator.AllocTensor<T>(ubSize);

    // 输出缓冲区
    ubOutput = ubAllocator.AllocTensor<T>(tilingData.tileLength * sizeof(T));

    // Sigmoid临时缓冲区
    sigmoidTempBuf = ubAllocator.AllocTensor<uint8_t>(tilingData.tileLength * sizeof(T) * 2);
}

// 数据搬入函数
template <typename T>
__aicore__ inline void KernelGlu<T>::CopyIn(uint32_t blockId, uint32_t tileLength)
{
    // 计算当前block的起始偏移
    uint32_t startIdx = blockId * tileLength;
    uint32_t endIdx = std::min(startIdx + tileLength, tilingData->totalLength);

    if (startIdx >= tilingData->totalLength) {
        return;  // 超出范围，不处理
    }

    uint32_t actualLength = endIdx - startIdx;

    // 计算GM地址偏移
    // 输入x需要包含a和b两部分，所以偏移是2倍
    uint64_t gmOffset = startIdx * 2 * sizeof(T);

    // 搬运数据：GM -> UB
    DataCopy(ubInputX, xGm[gmOffset], actualLength * 2);
}

// 计算函数：拆分 + Sigmoid + 乘法
template <typename T>
__aicore__ inline void KernelGlu<T>::Compute(uint32_t tileLength)
{
    // 计算当前block的起始偏移
    uint32_t startIdx = blockId * tileLength;
    uint32_t endIdx = std::min(startIdx + tileLength, tilingData->totalLength);

    if (startIdx >= tilingData->totalLength) {
        return;  // 超出范围，不处理
    }

    uint32_t actualLength = endIdx - startIdx;

    // 拆分输入：将ubInputX拆分为a和b两部分
    // a部分：前半部分
    ubInputA = ubInputX[0];
    // b部分：后半部分
    ubInputB = ubInputX[actualLength];

    // Sigmoid激活：sigmoid(b)
    ubSigmoidB = ubOutput;  // 复用输出缓冲区
    Sigmoid(ubSigmoidB, ubInputB, sigmoidTempBuf, actualLength);

    // 逐元素乘法：a * sigmoid(b)
    Mul(ubOutput, ubSigmoidB, ubInputA, actualLength);
}

// 数据搬出函数
template <typename T>
__aicore__ inline void KernelGlu<T>::CopyOut(uint32_t blockId, uint32_t tileLength)
{
    // 计算当前block的起始偏移
    uint32_t startIdx = blockId * tileLength;
    uint32_t endIdx = std::min(startIdx + tileLength, tilingData->totalLength);

    if (startIdx >= tilingData->totalLength) {
        return;  // 超出范围，不处理
    }

    uint32_t actualLength = endIdx - startIdx;

    // 计算GM地址偏移
    uint64_t gmOffset = startIdx * sizeof(T);

    // 搬运数据：UB -> GM
    DataCopy(yGm[gmOffset], ubOutput, actualLength);
}

// 主处理函数
template <typename T>
__aicore__ inline void KernelGlu<T>::Process()
{
    // 检查是否超出范围
    if (blockId >= blockDim) {
        return;
    }

    // 拷入数据
    CopyIn(blockId, tilingData->tileLength);

    // 计算数据
    Compute(tilingData->tileLength);

    // 拷出数据
    CopyOut(blockId, tilingData->tileLength);
}
}

} // namespace Glu
