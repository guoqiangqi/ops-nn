/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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

namespace NsSigmoidGrad {

using namespace AscendC;
using namespace optiling;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_NUM = 8;

template <typename T>
class SigmoidGrad
{
public:
    __aicore__ inline SigmoidGrad(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const optiling::SigmoidGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(const int32_t dataLength);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TQue<QuePosition::VECIN, 1> tempQueueFP32;  // 用于FP16/BF16转换的临时buffer

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = TILE_NUM;
    uint32_t tileLength_ = 0;
};

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                             const SigmoidGradTilingData* tilingData)
{
    int64_t totalLength = tilingData->get_elementNum();
    int32_t blockNum = AscendC::GetBlockNum();
    blockLength_ = totalLength / blockNum;
    
    // 确保tileLength至少为1，避免除零
    int64_t totalTiles = tileNum_ * BUFFER_NUM;
    if (totalTiles == 0) {
        totalTiles = 1;
    }
    tileLength_ = (blockLength_ + totalTiles - 1) / totalTiles;  // 向上取整
    if (tileLength_ == 0) {
        tileLength_ = 1;
    }

    int32_t blockIdx = AscendC::GetBlockIdx();
    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockLength_ * blockIdx, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * blockIdx, blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + blockLength_ * blockIdx, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, tileLength_ * sizeof(T));
    
    // 为FP16/BF16转FP32分配临时buffer（FP32占用空间是FP16/BF16的2倍）
    if constexpr (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
        pipe.InitBuffer(tempQueueFP32, 1, tileLength_ * sizeof(float) * 3);  // 需要3个FP32 buffer
    }
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * tileLength_], tileLength_);
    AscendC::DataCopy(yLocal, inputGMY[progress * tileLength_], tileLength_);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    AscendC::DataCopy(outputGMZ[progress * tileLength_], zLocal, tileLength_);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Compute(int32_t dataLength)
{
    AscendC::LocalTensor<T> gradOutput = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> output = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> gradInput = outputQueueZ.AllocTensor<T>();

    // Sigmoid gradient: grad_input = grad_output * output * (1 - output)
    // 其中:
    //   grad_output (x) 是损失对sigmoid输出的梯度
    //   output (y) 是sigmoid的前向输出
    //   grad_input (z) 是损失对sigmoid输入的梯度
    
    if constexpr (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
        // FP16/BF16 必须转 FP32 计算
        // 分配3个独立的 FP32 buffer
        AscendC::LocalTensor<float> tempBuffer = tempQueueFP32.AllocTensor<float>();
        AscendC::LocalTensor<float> gradOutputFP32 = tempBuffer;
        AscendC::LocalTensor<float> outputFP32(tempBuffer.GetPhyAddr() + tileLength_ * sizeof(float));
        AscendC::LocalTensor<float> resultFP32(tempBuffer.GetPhyAddr() + tileLength_ * sizeof(float) * 2);
        
        // 设置正确的shape
        gradOutputFP32.SetShape(dataLength);
        outputFP32.SetShape(dataLength);
        resultFP32.SetShape(dataLength);
        
        // 1. Cast FP16/BF16 -> FP32
        AscendC::Cast(gradOutputFP32, gradOutput, AscendC::RoundMode::CAST_NONE, dataLength);
        AscendC::Cast(outputFP32, output, AscendC::RoundMode::CAST_NONE, dataLength);
        
        // 2. 计算 (1 - output)，存储到 resultFP32
        AscendC::Duplicate(resultFP32, (float)1.0, dataLength);
        AscendC::Sub(resultFP32, resultFP32, outputFP32, dataLength);
        
        // 3. 计算 output * (1 - output)
        AscendC::Mul(resultFP32, outputFP32, resultFP32, dataLength);
        
        // 4. 计算 grad_output * output * (1 - output)
        AscendC::Mul(resultFP32, gradOutputFP32, resultFP32, dataLength);
        
        // 5. Cast FP32 -> FP16/BF16
        AscendC::Cast(gradInput, resultFP32, AscendC::RoundMode::CAST_RINT, dataLength);
        
        tempQueueFP32.FreeTensor(tempBuffer);
    } else {
        // FP32: 直接计算
        // 步骤1: 计算 (1 - output)，存储到 gradInput 中作为临时变量
        AscendC::Duplicate(gradInput, (T)1.0, dataLength);
        AscendC::Sub(gradInput, gradInput, output, dataLength);
        
        // 步骤2: 计算 output * (1 - output)，结果存储到 gradInput
        AscendC::Mul(gradInput, output, gradInput, dataLength);
        
        // 步骤3: 计算 grad_output * output * (1 - output)
        AscendC::Mul(gradInput, gradOutput, gradInput, dataLength);
    }

    outputQueueZ.EnQue<T>(gradInput);
    inputQueueX.FreeTensor(gradOutput);
    inputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void SigmoidGrad<T>::Process()
{
    int32_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
    
    for (int32_t i = 0; i < loopCount; i++) {
        // 计算当前tile的实际长度（处理尾部）
        int32_t currentTileLength = tileLength_;
        if (i == loopCount - 1) {
            // 最后一个tile可能不足tileLength_
            int32_t remaining = blockLength_ - i * tileLength_;
            if (remaining > 0 && remaining < tileLength_) {
                currentTileLength = remaining;
            }
        }
        
        CopyIn(i);
        Compute(currentTileLength);
        CopyOut(i);
    }
}

} // namespace NsSigmoidGrad
#endif // SIGMOID_GRAD_H
