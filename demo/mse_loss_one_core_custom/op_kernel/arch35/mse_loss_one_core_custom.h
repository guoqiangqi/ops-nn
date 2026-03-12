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
 * \file mse_loss_one_core_custom.h
 * \brief
 */
#ifndef __MSE_LOSS_ONE_CORE_CUSTOM_H__
#define __MSE_LOSS_ONE_CORE_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mse_loss_one_core_custom_tiling_data.h"
#include "mse_loss_one_core_custom_tiling_key.h"

namespace NsMseLossOneCoreCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t VL_FP32 = 256 / sizeof(float); // VEC_LEN = 64

template <typename T>
class MseLossOneCoreCustom {
public:
    __aicore__ inline MseLossOneCoreCustom(){};

    __aicore__ inline void Init(
        GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, const MseLossOneCoreCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t currentTileSize);
    __aicore__ inline void CopyOut();
    __aicore__ inline void Compute(uint32_t currentTileSize);

private:
    // Pipe和队列
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> sharedBuf;

    // GM Tensor
    GlobalTensor<T> inputGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> outputGm;

    // Tiling参数
    uint32_t totalElems;
    uint32_t tileSize;
    uint32_t numTiles;
    uint32_t tailSize;
    uint32_t vecLen;
    uint32_t reductionMode;


    // 累加和
    float sum;
};

template <typename T>
__aicore__ inline void MseLossOneCoreCustom<T>::Init(
    GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, const MseLossOneCoreCustomTilingData* tiling_data)
{
    // 获取tiling参数
    this->totalElems = tiling_data->totalElems;
    this->tileSize = tiling_data->tileSize;
    this->numTiles = tiling_data->numTiles;
    this->tailSize = tiling_data->tailSize;
    this->vecLen = tiling_data->vecLen;
    this->reductionMode = tiling_data->reductionMode;
    this->sum = 0.0f;

    // 设置GM Tensor (单核版本，从0开始)
    inputGm.SetGlobalBuffer((__gm__ T*)input_ptr, totalElems);
    targetGm.SetGlobalBuffer((__gm__ T*)target_ptr, totalElems);
    outputGm.SetGlobalBuffer((__gm__ T*)output_ptr, 1); // 输出是标量

    // 初始化pipe和buffer队列
    // 为input和target分别分配buffer
    pipe.InitBuffer(inQueueInput, BUFFER_NUM, tileSize * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tileSize * sizeof(T));
    pipe.InitBuffer(outQueue, BUFFER_NUM, sizeof(T)); // 输出只需要一个标量
    pipe.InitBuffer(sharedBuf, 1 * sizeof(T));
}

template <typename T>
__aicore__ inline void MseLossOneCoreCustom<T>::CopyIn(uint32_t tileIdx, uint32_t currentTileSize)
{
    uint32_t offset = tileIdx * tileSize;

    // 分配input和target的local tensor
    LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();

    // 检查数据是否32字节对齐
    // float32是4字节，32字节对齐意味着元素数量必须是8的倍数
    bool isAligned = (currentTileSize * sizeof(T)) % 32 == 0;

    if (isAligned) {
        // 32字节对齐，使用DataCopy
        DataCopy(inputLocal, inputGm[offset], currentTileSize);
        DataCopy(targetLocal, targetGm[offset], currentTileSize);
    } else {
        // 非32字节对齐，使用DataCopyPad
        DataCopyPad(
            inputLocal, inputGm[offset], DataCopyParams{1, static_cast<uint16_t>(currentTileSize * sizeof(T)), 0, 0},
            DataCopyPadParams{false, 0, 0, 0});
        DataCopyPad(
            targetLocal, targetGm[offset], DataCopyParams{1, static_cast<uint16_t>(currentTileSize * sizeof(T)), 0, 0},
            DataCopyPadParams{false, 0, 0, 0});
    }

    // 入队
    inQueueInput.EnQue(inputLocal);
    inQueueTarget.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossOneCoreCustom<T>::CopyOut()
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<T> sharedLocal = sharedBuf.Get<T>();
    float mseLoss = 0.0f;
    if (this->reductionMode == 0) { // mean
        mseLoss = sharedLocal.GetValue(0) / static_cast<float>(totalElems);
    } else if (this->reductionMode == 1) { // sum
        mseLoss = sharedLocal.GetValue(0);
    }

    // 将结果写入GM
    outputGm.SetValue(0, mseLoss);
}

template <typename T>
__aicore__ inline void MseLossOneCoreCustom<T>::Compute(uint32_t currentTileSize)
{
    // 获取输入数据
    LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
    LocalTensor<T> targetLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> sharedLocal = sharedBuf.Get<T>();

    // 使用VFCompute计算(input - target)^2并累加
    // vecLoops = currentTileSize / VL_FP32
    uint32_t vecLoops = currentTileSize / VL_FP32;

    __local_mem__ float* inputPtr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* targetPtr = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* sharedPtr = (__local_mem__ float*)sharedLocal.GetPhyAddr();
    
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> targetReg;
        MicroAPI::RegTensor<float> diffReg;
        MicroAPI::RegTensor<float> squaredReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg maskReg;

        uint32_t remaining = currentTileSize;
        MicroAPI::Duplicate(sumReg, static_cast<T>(0));
        for (uint16_t i = 0; i < vecLoops; i++) {
            maskReg = MicroAPI::UpdateMask<float>(remaining);

            // 加载input和target到寄存器
            MicroAPI::DataCopy(inputReg, inputPtr + i * VL_FP32);
            MicroAPI::DataCopy(targetReg, targetPtr + i * VL_FP32);

            // 计算diff = input - target
            MicroAPI::Sub(diffReg, inputReg, targetReg, maskReg);

            // 计算squared = diff * diff
            MicroAPI::Mul(squaredReg, diffReg, diffReg, maskReg);

            MicroAPI::Add(sumReg, sumReg, squaredReg, maskReg);

            // 累加squared到sum (需要在寄存器中累加，然后加到sum)
            // 由于MicroAPI不支持直接的reduce操作，我们使用标量累加
            // 先将结果存回UB，然后使用标量累加
        }
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::ReduceSum(sumReg, sumReg, maskAll);
        MicroAPI::DataCopy(diffReg, (__local_mem__ T*)sharedPtr);
        MicroAPI::Add(sumReg, sumReg, diffReg, maskAll);
        MicroAPI::DataCopy((__local_mem__ T*)sharedPtr, sumReg, maskAll);
    }

    // 释放输入buffer
    inQueueInput.FreeTensor(inputLocal);
    inQueueTarget.FreeTensor(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossOneCoreCustom<T>::Process()
{
    AscendC::LocalTensor<T> sharedLocal = sharedBuf.Get<T>();
    sharedLocal.SetValue(0, 0.0f);
    for (uint32_t i = 0; i < numTiles; i++) {
        uint32_t currentTileSize = (i == numTiles - 1) ? tailSize : tileSize;
        CopyIn(i, currentTileSize);
        Compute(currentTileSize);
    }
    CopyOut();
}

} // namespace NsMseLossOneCoreCustom
#endif // MSE_LOSS_ONE_CORE_CUSTOM_H