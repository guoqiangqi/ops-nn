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
 * \file binary_cross_entropy_backward_custom.h
 * \brief
 */
#ifndef __BINARY_CROSS_ENTROPY_BACKWARD_CUSTOM_H__
#define __BINARY_CROSS_ENTROPY_BACKWARD_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "binary_cross_entropy_backward_custom_tiling_data.h"
#include "binary_cross_entropy_backward_custom_tiling_key.h"

namespace NsBinaryCrossEntropyBackwardCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = 256 / sizeof(float);  // GetVRegSize() / sizeof(float) = 64
constexpr uint32_t BUFFER_NUM = 2;

class BinaryCrossEntropyBackwardCustom {
public:
    __aicore__ inline BinaryCrossEntropyBackwardCustom() {}

    __aicore__ inline void Init(
        GM_ADDR grad_output_ptr, GM_ADDR self_ptr, GM_ADDR target_ptr, GM_ADDR weight_ptr, GM_ADDR grad_input_ptr,
        GM_ADDR workspace_ptr, const BinaryCrossEntropyBackwardCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void Compute(uint32_t computeLen);
    __aicore__ inline void CopyOut(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void VFComputeBackward(
        const AscendC::LocalTensor<float>& gradOutputLocal, const AscendC::LocalTensor<float>& selfLocal,
        const AscendC::LocalTensor<float>& targetLocal, const AscendC::LocalTensor<float>& weightLocal,
        const AscendC::LocalTensor<float>& gradInputLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradOutput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueWeight;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGradInput;

    GlobalTensor<float> gradOutputGm;
    GlobalTensor<float> selfGm;
    GlobalTensor<float> targetGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<float> gradInputGm;

    uint32_t usedCoreNum;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElements;
    uint32_t vecLen;
    uint32_t reductionMode;
    uint32_t hasWeight;
    uint32_t programId;
};

__aicore__ inline void BinaryCrossEntropyBackwardCustom::Init(
    GM_ADDR grad_output_ptr, GM_ADDR self_ptr, GM_ADDR target_ptr, GM_ADDR weight_ptr, GM_ADDR grad_input_ptr,
    GM_ADDR workspace_ptr, const BinaryCrossEntropyBackwardCustomTilingData* tiling_data)
{
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->elementsPerCore = tiling_data->elementsPerCore;
    this->tileSize = tiling_data->tileSize;
    this->innerLoops = tiling_data->innerLoops;
    this->tailSize = tiling_data->tailSize;
    this->totalElements = tiling_data->totalElements;
    this->vecLen = tiling_data->vecLen;
    this->reductionMode = tiling_data->reductionMode;
    this->hasWeight = tiling_data->hasWeight;
    this->programId = AscendC::GetBlockIdx();

    uint32_t start = elementsPerCore * AscendC::GetBlockIdx();

    gradOutputGm.SetGlobalBuffer((__gm__ float*)grad_output_ptr + start, elementsPerCore);
    selfGm.SetGlobalBuffer((__gm__ float*)self_ptr + start, elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ float*)target_ptr + start, elementsPerCore);
    if (hasWeight > 0) {
        weightGm.SetGlobalBuffer((__gm__ float*)weight_ptr + start, elementsPerCore);
    }
    gradInputGm.SetGlobalBuffer((__gm__ float*)grad_input_ptr + start, elementsPerCore);

    pipe.InitBuffer(inQueueGradOutput, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueSelf, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueWeight, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueueGradInput, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i, this->tileSize);
        Compute(this->tileSize);
        CopyOut(i, this->tileSize);
    }

    if (this->tailSize > 0) {
        CopyInTail(this->innerLoops * this->tileSize, this->tailSize);
        Compute(this->tailSize);
        CopyOutTail(this->innerLoops * this->tileSize, this->tailSize);
    }
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::CopyIn(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<float> gradOutputLocal = inQueueGradOutput.AllocTensor<float>();
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.AllocTensor<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    
    AscendC::DataCopy(gradOutputLocal, gradOutputGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(selfLocal, selfGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(targetLocal, targetGm[idx * this->tileSize], copyLen);
    
    inQueueGradOutput.EnQue(gradOutputLocal);
    inQueueSelf.EnQue(selfLocal);
    inQueueTarget.EnQue(targetLocal);
    
    if (this->hasWeight > 0) {
        AscendC::LocalTensor<float> weightLocal = inQueueWeight.AllocTensor<float>();
        AscendC::DataCopy(weightLocal, weightGm[idx * this->tileSize], copyLen);
        inQueueWeight.EnQue(weightLocal);
    }
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::CopyInTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<float> gradOutputLocal = inQueueGradOutput.AllocTensor<float>();
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.AllocTensor<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
    
    AscendC::DataCopyPad(
        gradOutputLocal, gradOutputGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        selfLocal, selfGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        targetLocal, targetGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    
    inQueueGradOutput.EnQue(gradOutputLocal);
    inQueueSelf.EnQue(selfLocal);
    inQueueTarget.EnQue(targetLocal);
    
    if (this->hasWeight > 0) {
        AscendC::LocalTensor<float> weightLocal = inQueueWeight.AllocTensor<float>();
        AscendC::DataCopyPad(
            weightLocal, weightGm[offset], 
            AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
            AscendC::DataCopyPadParams{false, 0, 0, 0});
        inQueueWeight.EnQue(weightLocal);
    }
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::Compute(uint32_t computeLen)
{
    AscendC::LocalTensor<float> gradOutputLocal = inQueueGradOutput.DeQue<float>();
    AscendC::LocalTensor<float> selfLocal = inQueueSelf.DeQue<float>();
    AscendC::LocalTensor<float> targetLocal = inQueueTarget.DeQue<float>();
    AscendC::LocalTensor<float> gradInputLocal = outQueueGradInput.AllocTensor<float>();
    
    AscendC::LocalTensor<float> weightLocal;
    if (this->hasWeight > 0) {
        weightLocal = inQueueWeight.DeQue<float>();
    }
    
    VFComputeBackward(gradOutputLocal, selfLocal, targetLocal, weightLocal, gradInputLocal, computeLen);
    
    inQueueGradOutput.FreeTensor(gradOutputLocal);
    inQueueSelf.FreeTensor(selfLocal);
    inQueueTarget.FreeTensor(targetLocal);
    if (this->hasWeight > 0) {
        inQueueWeight.FreeTensor(weightLocal);
    }
    
    outQueueGradInput.EnQue(gradInputLocal);
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::CopyOut(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<float> gradInputLocal = outQueueGradInput.DeQue<float>();
    AscendC::DataCopy(gradInputGm[idx * this->tileSize], gradInputLocal, copyLen);
    outQueueGradInput.FreeTensor(gradInputLocal);
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::CopyOutTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<float> gradInputLocal = outQueueGradInput.DeQue<float>();
    AscendC::DataCopyPad(
        gradInputGm[offset], gradInputLocal, 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0});
    outQueueGradInput.FreeTensor(gradInputLocal);
}

__aicore__ inline void BinaryCrossEntropyBackwardCustom::VFComputeBackward(
    const AscendC::LocalTensor<float>& gradOutputLocal, const AscendC::LocalTensor<float>& selfLocal,
    const AscendC::LocalTensor<float>& targetLocal, const AscendC::LocalTensor<float>& weightLocal,
    const AscendC::LocalTensor<float>& gradInputLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes = (count + VL_FP32 - 1) / VL_FP32;
    float eps = 1e-8f;
    float totalElemsFloat = static_cast<float>(this->totalElements);

    __local_mem__ float* gradOutputPtr = (__local_mem__ float*)gradOutputLocal.GetPhyAddr();
    __local_mem__ float* selfPtr = (__local_mem__ float*)selfLocal.GetPhyAddr();
    __local_mem__ float* targetPtr = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* gradInputPtr = (__local_mem__ float*)gradInputLocal.GetPhyAddr();
    __local_mem__ float* weightPtr = nullptr;
    if (this->hasWeight > 0) {
        weightPtr = (__local_mem__ float*)weightLocal.GetPhyAddr();
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> selfReg;
        AscendC::MicroAPI::RegTensor<float> targetReg;
        AscendC::MicroAPI::RegTensor<float> gradOutputReg;
        AscendC::MicroAPI::RegTensor<float> oneReg;
        AscendC::MicroAPI::RegTensor<float> epsReg;
        AscendC::MicroAPI::RegTensor<float> selfClampedReg;
        AscendC::MicroAPI::RegTensor<float> oneMinusSelfReg;
        AscendC::MicroAPI::RegTensor<float> denominatorReg;
        AscendC::MicroAPI::RegTensor<float> numeratorReg;
        AscendC::MicroAPI::RegTensor<float> gradReg;
        AscendC::MicroAPI::RegTensor<float> weightReg;
        AscendC::MicroAPI::MaskReg pMask;

        // Initialize constants
        AscendC::MicroAPI::Duplicate(oneReg, 1.0f);
        AscendC::MicroAPI::Duplicate(epsReg, eps);

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            
            // Load data to registers
            AscendC::MicroAPI::DataCopy(selfReg, (__local_mem__ float*)selfPtr + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(targetReg, (__local_mem__ float*)targetPtr + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(gradOutputReg, (__local_mem__ float*)gradOutputPtr + i * VL_FP32);

            // Clamp self to avoid division by zero: self_clamped = clamp(self, eps, 1-eps)
            // First clamp lower bound: max(self, eps)
            AscendC::MicroAPI::Max<float>(selfClampedReg, selfReg, epsReg, pMask);
            // Then clamp upper bound: min(self_clamped, 1-eps)
            AscendC::MicroAPI::Sub<float>(oneMinusSelfReg, oneReg, epsReg, pMask);
            AscendC::MicroAPI::Min<float>(selfClampedReg, selfClampedReg, oneMinusSelfReg, pMask);

            // Compute gradient: (self - target) / (self * (1 - self))
            // numerator = self - target
            AscendC::MicroAPI::Sub<float>(numeratorReg, selfClampedReg, targetReg, pMask);
            // one_minus_self = 1 - self
            AscendC::MicroAPI::Sub<float>(oneMinusSelfReg, oneReg, selfClampedReg, pMask);
            // denominator = self * (1 - self)
            AscendC::MicroAPI::Mul<float>(denominatorReg, selfClampedReg, oneMinusSelfReg, pMask);
            // grad = numerator / denominator
            AscendC::MicroAPI::Div<float>(gradReg, numeratorReg, denominatorReg, pMask);

            // Apply weight if provided
            if (this->hasWeight > 0) {
                AscendC::MicroAPI::DataCopy(weightReg, (__local_mem__ float*)weightPtr + i * VL_FP32);
                AscendC::MicroAPI::Mul<float>(gradReg, gradReg, weightReg, pMask);
            }

            // Apply grad_output (chain rule)
            AscendC::MicroAPI::Mul<float>(gradReg, gradReg, gradOutputReg, pMask);

            // Apply reduction: divide by total_elems if reduction='mean'
            if (this->reductionMode == 0) {  // mean
                AscendC::MicroAPI::RegTensor<float> totalElemsReg;
                AscendC::MicroAPI::Duplicate(totalElemsReg, totalElemsFloat);
                AscendC::MicroAPI::Div<float>(gradReg, gradReg, totalElemsReg, pMask);
            }

            // Store result back to UB
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)gradInputPtr + i * VL_FP32, gradReg, pMask);
        }
    }
}

} // namespace NsBinaryCrossEntropyBackwardCustom
#endif // __BINARY_CROSS_ENTROPY_BACKWARD_CUSTOM_H__