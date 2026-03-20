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
 * \file binary_cross_entropy_custom.h
 * \brief
 */
#ifndef __BINARY_CROSS_ENTROPY_CUSTOM_H__
#define __BINARY_CROSS_ENTROPY_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "binary_cross_entropy_custom_tiling_data.h"
#include "binary_cross_entropy_custom_tiling_key.h"

namespace NsBinaryCrossEntropyCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = 256 / sizeof(float);
constexpr uint32_t BUFFER_NUM = 2;
constexpr float EPSILON = 1e-7f;

class BinaryCrossEntropyCustom {
public:
    __aicore__ inline BinaryCrossEntropyCustom() {}

    __aicore__ inline void Init(
        GM_ADDR self_ptr, GM_ADDR target_ptr, GM_ADDR weight_ptr, GM_ADDR output_ptr, GM_ADDR workspace_ptr,
        const BinaryCrossEntropyCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void Compute(uint32_t computeLen);
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyIn2();
    __aicore__ inline void Compute2();
    __aicore__ inline void CopyOut2();
    __aicore__ inline void VFComputeBCE(
        const AscendC::LocalTensor<float>& selfLocal, const AscendC::LocalTensor<float>& targetLocal,
        const AscendC::LocalTensor<float>& weightLocal, const AscendC::LocalTensor<float>& lossLocal,
        uint32_t count, bool useWeight);
    __aicore__ inline void VFComputeReduce(
        const AscendC::LocalTensor<float>& lossLocal, const AscendC::LocalTensor<float>& sharedLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueWeight;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> workspaceInQueue;
    TBuf<QuePosition::VECCALC> lossBuf;
    TBuf<QuePosition::VECCALC> sharedBuf;
    TBuf<QuePosition::VECCALC> tempBuf;

    GlobalTensor<float> selfGm;
    GlobalTensor<float> targetGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<float> outputGm;
    GlobalTensor<float> workspaceGm;

    uint32_t usedCoreNum;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElements;
    uint32_t reductionMode;
    uint32_t hasWeight;
    uint32_t programId;
    float localSum;
};

__aicore__ inline void BinaryCrossEntropyCustom::Init(
    GM_ADDR self_ptr, GM_ADDR target_ptr, GM_ADDR weight_ptr, GM_ADDR output_ptr, GM_ADDR workspace_ptr,
    const BinaryCrossEntropyCustomTilingData* tiling_data)
{
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->elementsPerCore = tiling_data->elementsPerCore;
    this->tileSize = tiling_data->tileSize;
    this->innerLoops = tiling_data->innerLoops;
    this->tailSize = tiling_data->tailSize;
    this->totalElements = tiling_data->totalElements;
    this->reductionMode = tiling_data->reductionMode;
    this->hasWeight = tiling_data->hasWeight;
    this->localSum = 0.0f;
    this->programId = AscendC::GetBlockIdx();

    uint32_t start = elementsPerCore * AscendC::GetBlockIdx();

    selfGm.SetGlobalBuffer((__gm__ float*)self_ptr + start, elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ float*)target_ptr + start, elementsPerCore);
    if (hasWeight) {
        weightGm.SetGlobalBuffer((__gm__ float*)weight_ptr + start, elementsPerCore);
    }
    outputGm.SetGlobalBuffer((__gm__ float*)output_ptr, 1);
    workspaceGm.SetGlobalBuffer((__gm__ float*)workspace_ptr, this->usedCoreNum);

    pipe.InitBuffer(inQueueSelf, 1, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueTarget, 1, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueWeight, 1, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueue, 1, this->tileSize * sizeof(float));
    pipe.InitBuffer(workspaceInQueue, 1, this->usedCoreNum * sizeof(float));
    pipe.InitBuffer(lossBuf, this->tileSize * sizeof(float));
    pipe.InitBuffer(sharedBuf, this->tileSize * sizeof(float));
    pipe.InitBuffer(tempBuf, this->tileSize * sizeof(float));
}

__aicore__ inline void BinaryCrossEntropyCustom::Process()
{
    AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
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
}

__aicore__ inline void BinaryCrossEntropyCustom::CopyIn(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.AllocTensor<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    AscendC::DataCopy(selfLocal, selfGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(targetLocal, targetGm[idx * this->tileSize], copyLen);
    inQueueSelf.EnQue(selfLocal);
    inQueueTarget.EnQue(targetLocal);
    
    if (this->hasWeight) {
        AscendC::LocalTensor<float> weightLocal = inQueueWeight.AllocTensor<float>();
        AscendC::DataCopy(weightLocal, weightGm[idx * this->tileSize], copyLen);
        inQueueWeight.EnQue(weightLocal);
    }
}

__aicore__ inline void BinaryCrossEntropyCustom::CopyInTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.AllocTensor<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    AscendC::DataCopyPad(
        selfLocal, selfGm[offset], AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        targetLocal, targetGm[offset], AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    inQueueSelf.EnQue(selfLocal);
    inQueueTarget.EnQue(targetLocal);
    
    if (this->hasWeight) {
        AscendC::LocalTensor<float> weightLocal = inQueueWeight.AllocTensor<float>();
        AscendC::DataCopyPad(
            weightLocal, weightGm[offset], AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
            AscendC::DataCopyPadParams{false, 0, 0, 0});
        inQueueWeight.EnQue(weightLocal);
    }
}

__aicore__ inline void BinaryCrossEntropyCustom::Compute(uint32_t computeLen)
{
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.DeQue<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.DeQue<float>();
    AscendC::LocalTensor<float> lossLocal = lossBuf.Get<float>();
    AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    
    AscendC::LocalTensor<float> weightLocal;
    if (this->hasWeight) {
        weightLocal = inQueueWeight.DeQue<float>();
    }
    
    VFComputeBCE(selfLocal, targetLocal, weightLocal, lossLocal, computeLen, this->hasWeight);
    VFComputeReduce(lossLocal, sharedLocal, computeLen);
    
    inQueueSelf.FreeTensor(selfLocal);
    inQueueTarget.FreeTensor(targetLocal);
    if (this->hasWeight) {
        inQueueWeight.FreeTensor(weightLocal);
    }
}

__aicore__ inline void BinaryCrossEntropyCustom::VFComputeBCE(
    const AscendC::LocalTensor<float>& selfLocal, const AscendC::LocalTensor<float>& targetLocal,
    const AscendC::LocalTensor<float>& weightLocal, const AscendC::LocalTensor<float>& lossLocal,
    uint32_t count, bool useWeight)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes = (count + VL_FP32 - 1) / VL_FP32;

    __local_mem__ float* src1 = (__local_mem__ float*)selfLocal.GetPhyAddr();
    __local_mem__ float* src2 = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* dst = (__local_mem__ float*)lossLocal.GetPhyAddr();
    __local_mem__ float* weightSrc = useWeight ? (__local_mem__ float*)weightLocal.GetPhyAddr() : nullptr;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> selfReg;
        AscendC::MicroAPI::RegTensor<float> targetReg;
        AscendC::MicroAPI::RegTensor<float> oneReg;
        AscendC::MicroAPI::RegTensor<float> logSelfReg;
        AscendC::MicroAPI::RegTensor<float> logOneMinusSelfReg;
        AscendC::MicroAPI::RegTensor<float> lossReg;
        AscendC::MicroAPI::RegTensor<float> tempReg;
        AscendC::MicroAPI::RegTensor<float> weightReg;
        AscendC::MicroAPI::RegTensor<float> negOneReg;
        AscendC::MicroAPI::MaskReg pMask;

        // Duplicate 1.0 to oneReg and -1.0 to negOneReg
        AscendC::MicroAPI::Duplicate(oneReg, 1.0f);
        AscendC::MicroAPI::Duplicate(negOneReg, -1.0f);

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            
            // Load data from UB to registers
            AscendC::MicroAPI::DataCopy(selfReg, (__local_mem__ float*)src1 + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(targetReg, (__local_mem__ float*)src2 + i * VL_FP32);
            
            // Clamp self to [epsilon, 1-epsilon] to avoid log(0)
            // self_clamped = max(self, epsilon)
            AscendC::MicroAPI::Maxs(selfReg, selfReg, EPSILON, pMask);
            // self_clamped = min(self_clamped, 1 - epsilon)
            AscendC::MicroAPI::Mins(selfReg, selfReg, 1.0f - EPSILON, pMask);
            
            // Compute log(self)
            AscendC::MicroAPI::Ln(logSelfReg, selfReg, pMask);
            
            // Compute 1 - self
            AscendC::MicroAPI::Sub(tempReg, oneReg, selfReg, pMask);
            // Clamp 1 - self
            AscendC::MicroAPI::Maxs(tempReg, tempReg, EPSILON, pMask);
            AscendC::MicroAPI::Mins(tempReg, tempReg, 1.0f - EPSILON, pMask);
            
            // Compute log(1 - self)
            AscendC::MicroAPI::Ln(logOneMinusSelfReg, tempReg, pMask);
            
            // Compute target * log(self)
            AscendC::MicroAPI::Mul(logSelfReg, targetReg, logSelfReg, pMask);
            
            // Compute (1 - target) * log(1 - self)
            AscendC::MicroAPI::Sub(tempReg, oneReg, targetReg, pMask);
            AscendC::MicroAPI::Mul(logOneMinusSelfReg, tempReg, logOneMinusSelfReg, pMask);
            
            // Compute target*log(self) + (1-target)*log(1-self)
            AscendC::MicroAPI::Add(lossReg, logSelfReg, logOneMinusSelfReg, pMask);
            
            // Negate to get final loss: -[...]
            AscendC::MicroAPI::Mul(lossReg, lossReg, negOneReg, pMask);
            
            // Apply weight if provided
            if (useWeight) {
                AscendC::MicroAPI::DataCopy(weightReg, (__local_mem__ float*)weightSrc + i * VL_FP32);
                AscendC::MicroAPI::Mul(lossReg, lossReg, weightReg, pMask);
            }
            
            // Store result back to UB
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, lossReg, pMask);
        }
    }
}

__aicore__ inline void BinaryCrossEntropyCustom::VFComputeReduce(
    const AscendC::LocalTensor<float>& lossLocal, const AscendC::LocalTensor<float>& sharedLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes = (count + VL_FP32 - 1) / VL_FP32;

    __local_mem__ float* src = (__local_mem__ float*)lossLocal.GetPhyAddr();
    __local_mem__ float* shared = (__local_mem__ float*)sharedLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> lossReg;
        AscendC::MicroAPI::RegTensor<float> sumReg;
        AscendC::MicroAPI::MaskReg pMask;

        // Initialize sum register to zero using Duplicate
        AscendC::MicroAPI::Duplicate(sumReg, 0.0f);

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            AscendC::MicroAPI::DataCopy(lossReg, (__local_mem__ float*)src + i * VL_FP32);
            AscendC::MicroAPI::Add(sumReg, sumReg, lossReg, pMask);
        }

        // Horizontal reduction using ReduceSum
        AscendC::MicroAPI::MaskReg maskAll =
            AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::ReduceSum(sumReg, sumReg, maskAll);
        AscendC::MicroAPI::DataCopy(lossReg, (__local_mem__ float*)shared);
        AscendC::MicroAPI::Add(sumReg, sumReg, lossReg, maskAll);
        AscendC::MicroAPI::DataCopy((__local_mem__ float*)shared, sumReg, maskAll);
    }
}

__aicore__ inline void BinaryCrossEntropyCustom::CopyIn2()
{
    AscendC::LocalTensor<float> workspaceLocal = workspaceInQueue.AllocTensor<float>();
    AscendC::DataCopy(workspaceLocal, workspaceGm[0], this->usedCoreNum);
    workspaceInQueue.EnQue(workspaceLocal);
}

__aicore__ inline void BinaryCrossEntropyCustom::Compute2()
{
    AscendC::LocalTensor<float> workspaceLocal = workspaceInQueue.DeQue<float>();
    AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();

    // Reduce sum across all cores
    AscendC::ReduceSum(sharedLocal, workspaceLocal, sharedLocal, this->usedCoreNum);
    float sumLoss = sharedLocal.GetValue(0);

    // Apply reduction mode
    float bceLoss = sumLoss;
    if (this->reductionMode == 0) {
        bceLoss = sumLoss / this->totalElements;
    }

    outputLocal.SetValue(0, bceLoss);

    workspaceInQueue.FreeTensor(workspaceLocal);
    outQueue.EnQue(outputLocal);
}

__aicore__ inline void BinaryCrossEntropyCustom::CopyOut2()
{
    AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
    AscendC::DataCopyPad(outputGm[0], outputLocal, copyParams);

    outQueue.FreeTensor(outputLocal);
}

__aicore__ inline void BinaryCrossEntropyCustom::CopyOut()
{
    PipeBarrier<PIPE_ALL>();
    AscendC::LocalTensor<float> sharedLocal = sharedBuf.Get<float>();
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sizeof(float));
    AscendC::DataCopyPad(workspaceGm[this->programId], sharedLocal, copyParams);
}

} // namespace NsBinaryCrossEntropyCustom
#endif // __BINARY_CROSS_ENTROPY_CUSTOM_H__
