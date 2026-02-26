/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors:
 * - Your Name <@yourname>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

 /*!
 * \file pixel_shuffle.h
 * \brief Pixel Shuffle 算子实现
 */

#ifndef __PIXEL_SHUFFLE_H__
#define __PIXEL_SHUFFLE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pixel_shuffle_tiling_data.h"
#include "pixel_shuffle_tiling_key.h"

enum class PixelShuffleTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_FLOAT16 = 1,
};

namespace NsPixelShuffle {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class PixelShuffle {
public:
    __aicore__ inline PixelShuffle() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                               const PixelShuffleTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    
    // 形状信息
    int64_t N_;
    int64_t C_in_;
    int64_t H_;
    int64_t W_;
    int64_t r_;
    int64_t C_out_;
    int64_t outH_;
    int64_t outW_;
    
    // 核心分配信息
    int64_t startIdx_;      // 当前核心处理的起始输出索引
    int64_t coreDataNum_;   // 当前核心处理的输出元素数
};

template <typename T>
__aicore__ inline void PixelShuffle<T>::Init(
    GM_ADDR x, GM_ADDR y, const PixelShuffleTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = AscendC::GetBlockIdx();
    uint32_t coreNum = AscendC::GetBlockNum();
    
    // 保存形状信息
    N_ = tilingData->N;
    C_in_ = tilingData->C_in;
    H_ = tilingData->H;
    W_ = tilingData->W;
    r_ = tilingData->r;
    C_out_ = C_in_ / (r_ * r_);
    outH_ = H_ * r_;
    outW_ = W_ * r_;
    
    // 总输出元素数
    int64_t totalOutputElements = N_ * C_out_ * outH_ * outW_;
    
    // 多核任务分配 - 按输出元素分配
    int64_t elementsPerCore = (totalOutputElements + coreNum - 1) / coreNum;
    startIdx_ = coreIdx * elementsPerCore;
    int64_t endIdx = startIdx_ + elementsPerCore;
    if (endIdx > totalOutputElements) {
        endIdx = totalOutputElements;
    }
    coreDataNum_ = endIdx - startIdx_;
    
    // 设置tile参数
    tileDataNum = tilingData->tileDataNum;
    if (tileDataNum == 0) {
        tileDataNum = 1024;  // 默认tile大小
    }
    
    // 计算tile数量
    tileNum = (coreDataNum_ + tileDataNum - 1) / tileDataNum;
    tailDataNum = coreDataNum_ % tileDataNum;
    if (tailDataNum == 0) {
        tailDataNum = tileDataNum;
    }
    
    // 初始化全局张量 - 每个核只处理自己的数据段
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);
    
    // 初始化管道缓冲区 - 按tile大小分配，不是整个张量
    uint32_t tileBufferSize = tileDataNum * sizeof(T);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBufferSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBufferSize);
}

template <typename T>
__aicore__ inline void PixelShuffle<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    
    // 当前tile要处理的输出元素数
    uint32_t tasksToProcess = (progress == static_cast<int32_t>(tileNum) - 1) ? 
                              tailDataNum : tileDataNum;
    processDataNum = tasksToProcess;
    
    // 当前tile的输出起始索引
    int64_t tileStartIdx = startIdx_ + progress * tileDataNum;
    
    // 对于每个输出元素，计算其对应的输入位置并加载
    for (uint32_t i = 0; i < tasksToProcess; ++i) {
        int64_t outputIdx = tileStartIdx + i;
        
        // 分解输出索引
        int64_t tmp = outputIdx;
        int64_t out_w = tmp % outW_; tmp /= outW_;
        int64_t out_h = tmp % outH_; tmp /= outH_;
        int64_t c_out = tmp % C_out_; tmp /= C_out_;
        int64_t n = tmp;
        
        // 计算输入位置
        int64_t h = out_h / r_;
        int64_t offset_h = out_h % r_;
        int64_t w = out_w / r_;
        int64_t offset_w = out_w % r_;
        int64_t offset = offset_h * r_ + offset_w;
        int64_t c_in = c_out * (r_ * r_) + offset;
        
        // 计算输入全局索引并加载
        int64_t in_global = (((n * C_in_ + c_in) * H_ + h) * W_ + w);
        xLocal.SetValue(i, inputGMX.GetValue(in_global));
    }
    
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void PixelShuffle<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    
    // 直接拷贝数据到输出缓冲区
    for (uint32_t i = 0; i < processDataNum; ++i) {
        yLocal.SetValue(i, xLocal.GetValue(i));
    }
    
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void PixelShuffle<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    
    // 当前tile的输出起始索引
    int64_t tileStartIdx = startIdx_ + progress * tileDataNum;
    
    // 写回全局内存
    for (uint32_t i = 0; i < processDataNum; ++i) {
        int64_t outputIdx = tileStartIdx + i;
        outputGMY.SetValue(outputIdx, yLocal.GetValue(i));
    }
    
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void PixelShuffle<T>::Process()
{
    for (int32_t i = 0; i < static_cast<int32_t>(tileNum); ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsPixelShuffle
#endif // __PIXEL_SHUFFLE_H__