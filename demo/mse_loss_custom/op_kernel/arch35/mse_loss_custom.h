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
 * \file mse_loss_custom.h
 * \brief
 */
#ifndef __MSE_LOSS_CUSTOM_H__
#define __MSE_LOSS_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "mse_loss_custom_tiling_data.h"
#include "mse_loss_custom_tiling_key.h"

namespace NsMseLossCustom {

using namespace AscendC;

// 计算VL_FP32: 向量寄存器大小 / float类型大小 = 256 / 4 = 64
constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
class MseLossCustom {
public:
    __aicore__ inline MseLossCustom()
    {}

    __aicore__ inline void Init(
        GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, GM_ADDR workspace_ptr,
        const MseLossCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void Compute(uint32_t computeLen);
    __aicore__ inline void CopyIn2();
    __aicore__ inline void Compute2();
    __aicore__ inline void CopyOut2();
    __aicore__ inline void VFComputeMseLoss(
        const AscendC::LocalTensor<T>& inputLocal, const AscendC::LocalTensor<T>& targetLocal,
        const AscendC::LocalTensor<T>& diffLocal, uint32_t count);
    __aicore__ inline void VFComputeReduce(
        const AscendC::LocalTensor<T>& diffLocal, const AscendC::LocalTensor<T>& sharedLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceInQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceOutQueue;
    TBuf<QuePosition::VECCALC> diffBuf;
    TBuf<QuePosition::VECCALC> sharedBuf;

    GlobalTensor<T> inputGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> outputGm;
    GlobalTensor<T> workspaceGm;
    GlobalTensor<T> inputOriGm;

    uint32_t usedCoreNum;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElements;
    uint32_t reductionMode;
    uint32_t programId;
    float localSum;
};

template <typename T>
__aicore__ inline void MseLossCustom<T>::Init(
    GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, GM_ADDR workspace_ptr,
    const MseLossCustomTilingData* tiling_data)
{
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->elementsPerCore = tiling_data->elementsPerCore;
    this->tileSize = tiling_data->tileSize;
    this->innerLoops = tiling_data->innerLoops;
    this->tailSize = tiling_data->tailSize;
    this->totalElements = tiling_data->totalElements;
    this->reductionMode = tiling_data->reductionMode;
    this->localSum = 0.0f;
    this->programId = AscendC::GetBlockIdx();

    uint32_t start = elementsPerCore * AscendC::GetBlockIdx();

    inputGm.SetGlobalBuffer((__gm__ T*)input_ptr + start, elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ T*)target_ptr + start, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ T*)output_ptr, 1);
    workspaceGm.SetGlobalBuffer((__gm__ T*)workspace_ptr, this->usedCoreNum);
    inputOriGm.SetGlobalBuffer((__gm__ T*)input_ptr, this->usedCoreNum);

    pipe.InitBuffer(inQueueX, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(inQueueY, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(outQueue, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(workspaceInQueue, 1, this->usedCoreNum * sizeof(T)); // for loading workspace in core 0
    pipe.InitBuffer(workspaceOutQueue, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(diffBuf, this->tileSize * sizeof(T));
    pipe.InitBuffer(sharedBuf, this->tileSize * sizeof(T));
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::Process()
{
    this->localSum = 0.0f;
    AscendC::LocalTensor<T> sharedLocal = sharedBuf.Get<T>();
    sharedLocal.SetValue(0, 0.0f);
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i, this->tileSize);
        Compute(this->tileSize);
    }

    if (this->tailSize > 0) {
        CopyInTail(this->innerLoops * this->tileSize, this->tailSize);
        Compute(this->tailSize);
    }

    CopyOut();
    AscendC::SyncAll();
    if (this->programId == 0) {
        CopyIn2();
        Compute2();
        CopyOut2();
    }
    // Final reduction and output
    // if (this->reductionMode == 0) { // mean
    //     float totalSum = this->localSum / static_cast<float>(this->totalElements);
    //     outputGm.SetValue(0, totalSum);
    // } else if (this->reductionMode == 1) { // sum
    //     outputGm.SetValue(0, this->localSum);
    // }
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyIn(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<T> inputLocal = inQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueY.AllocTensor<T>();
    AscendC::DataCopy(inputLocal, inputGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(targetLocal, targetGm[idx * this->tileSize], copyLen);
    inQueueX.EnQue(inputLocal);
    inQueueY.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyInTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<T> inputLocal = inQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueY.AllocTensor<T>();
    AscendC::DataCopyPad(
        inputLocal, inputGm[offset], AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        targetLocal, targetGm[offset], AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    inQueueX.EnQue(inputLocal);
    inQueueY.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::Compute(uint32_t computeLen)
{
    AscendC::LocalTensor<T> inputLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueY.DeQue<T>();
    AscendC::LocalTensor<T> diffLocal = diffBuf.Get<T>();
    AscendC::LocalTensor<T> sharedLocal = sharedBuf.Get<T>();
    // AscendC::DataCopyPad(inputOriGm[this->programId], sharedLocal, copyParams);
    VFComputeMseLoss(inputLocal, targetLocal, diffLocal, computeLen);
    VFComputeReduce(diffLocal, sharedLocal, computeLen);
    inQueueX.FreeTensor(inputLocal);
    inQueueY.FreeTensor(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::VFComputeMseLoss(
    const AscendC::LocalTensor<T>& inputLocal, const AscendC::LocalTensor<T>& targetLocal,
    const AscendC::LocalTensor<T>& diffLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes =
        ops::CeilDiv(static_cast<uint32_t>(count * sizeof(T)), static_cast<uint32_t>(platform::GetVRegSize()));

    __local_mem__ T* src1 = (__local_mem__ T*)inputLocal.GetPhyAddr();
    __local_mem__ T* src2 = (__local_mem__ T*)targetLocal.GetPhyAddr();
    __local_mem__ T* dst = (__local_mem__ T*)diffLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> inputReg;
        AscendC::MicroAPI::RegTensor<T> targetReg;
        AscendC::MicroAPI::RegTensor<T> diffReg;
        AscendC::MicroAPI::RegTensor<T> sqReg;
        AscendC::MicroAPI::MaskReg pMask;

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<T>(count);
            AscendC::MicroAPI::DataCopy(inputReg, (__local_mem__ T*)src1 + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(targetReg, (__local_mem__ T*)src2 + i * VL_FP32);
            AscendC::MicroAPI::Sub<T>(diffReg, inputReg, targetReg, pMask);
            AscendC::MicroAPI::Mul<T>(sqReg, diffReg, diffReg, pMask);
            AscendC::MicroAPI::DataCopy((__local_mem__ T*)dst + i * VL_FP32, sqReg, pMask);
        }
    }
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::VFComputeReduce(
    const AscendC::LocalTensor<T>& diffLocal, const AscendC::LocalTensor<T>& sharedLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes =
        ops::CeilDiv(static_cast<uint32_t>(count * sizeof(T)), static_cast<uint32_t>(platform::GetVRegSize()));

    __local_mem__ T* src = (__local_mem__ T*)diffLocal.GetPhyAddr();
    __local_mem__ T* shared = (__local_mem__ T*)sharedLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> diffReg;
        AscendC::MicroAPI::RegTensor<T> sumReg;
        AscendC::MicroAPI::MaskReg pMask;

        // Initialize sum register to zero using Duplicate
        AscendC::MicroAPI::Duplicate(sumReg, static_cast<T>(0));

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<T>(count);
            AscendC::MicroAPI::DataCopy(diffReg, (__local_mem__ T*)src + i * VL_FP32);
            AscendC::MicroAPI::Add(sumReg, sumReg, diffReg, pMask);
        }

        // Horizontal reduction using ReduceSum
        AscendC::MicroAPI::MaskReg maskAll =
            AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::ReduceSum(sumReg, sumReg, maskAll);
        AscendC::MicroAPI::DataCopy(diffReg, (__local_mem__ T*)shared);
        AscendC::MicroAPI::Add(sumReg, sumReg, diffReg, maskAll);
        AscendC::MicroAPI::DataCopy((__local_mem__ T*)shared, sumReg, maskAll);
        // Accumulate the reduced sum to local sum
        // Store tempSumReg back to a temp buffer and read the first element
        // __local_mem__ T tempBuf[64]; // Temporary buffer for reduction result
        // AscendC::MicroAPI::DataCopy(tempBuf, tempSumReg, pMask);
        // this->localSum += tempBuf[0];
    }
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyIn2()
{
    AscendC::LocalTensor<float> workspaceLocal = workspaceInQueue.AllocTensor<float>();

    AscendC::DataCopy(workspaceLocal, workspaceGm[0], this->usedCoreNum);
    // AscendC::DataCopy(workspaceLocal, inputOriGm[0], this->usedCoreNum);
    workspaceInQueue.EnQue(workspaceLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::Compute2()
{
    AscendC::LocalTensor<float> workspaceLocal = workspaceInQueue.DeQue<float>();
    AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();

    // Reduce sum across all cores
    AscendC::ReduceSum(sharedLocal, workspaceLocal, sharedLocal, this->usedCoreNum);
    float sumSq = sharedLocal.GetValue(0);

    // Compute mean - remove static_cast as it's not allowed between float and uint
    float mse = sumSq;
    if (this->reductionMode == 0) {
        mse = sumSq / this->totalElements;
    }

    outputLocal.SetValue(0, mse);

    workspaceInQueue.FreeTensor(workspaceLocal);
    outQueue.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyOut2()
{
    AscendC::LocalTensor<T> outputLocal = outQueue.DeQue<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
    AscendC::DataCopyPad(outputGm[0], outputLocal, copyParams);

    outQueue.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyOut()
{
    PipeBarrier<PIPE_ALL>();
    AscendC::LocalTensor<T> sharedLocal = sharedBuf.Get<T>();
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
    AscendC::DataCopyPad(workspaceGm[this->programId], sharedLocal, copyParams);
    // MSE loss output is scalar, no copy out needed in each iteration
}

template <typename T>
__aicore__ inline void MseLossCustom<T>::CopyOutTail(uint32_t offset, uint32_t copyLen)
{
    // MSE loss output is scalar, no copy out needed
}

} // namespace NsMseLossCustom
#endif // __MSE_LOSS_CUSTOM_H__
