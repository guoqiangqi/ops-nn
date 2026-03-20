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
 * \file mse_loss_backward_custom.h
 * \brief
 */
#ifndef __MSE_LOSS_BACKWARD_CUSTOM_H__
#define __MSE_LOSS_BACKWARD_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "mse_loss_backward_custom_tiling_data.h"
#include "mse_loss_backward_custom_tiling_key.h"

namespace NsMseLossBackwardCustom {

using namespace AscendC;

constexpr uint32_t VREG_SIZE = 256;
constexpr uint32_t VL_FP32 = VREG_SIZE / sizeof(float);
constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
class MseLossBackwardCustom {
public:
    __aicore__ inline MseLossBackwardCustom() {}

    __aicore__ inline void Init(
        GM_ADDR grad_output_ptr, GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR grad_input_ptr,
        const MseLossBackwardCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void Compute(uint32_t computeLen);
    __aicore__ inline void CopyOut(uint32_t idx, uint32_t copyLen);
    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t copyLen);
    __aicore__ inline void VFComputeGrad(
        const AscendC::LocalTensor<T>& gradOutputLocal, const AscendC::LocalTensor<T>& inputLocal,
        const AscendC::LocalTensor<T>& targetLocal, const AscendC::LocalTensor<T>& gradInputLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradOutput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGradInput;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> gradInputGm;

    uint32_t usedCoreNum;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElements;
    uint32_t reductionMode;
    float scalarFactor;
    uint32_t programId;
};

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::Init(
    GM_ADDR grad_output_ptr, GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR grad_input_ptr,
    const MseLossBackwardCustomTilingData* tiling_data)
{
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->elementsPerCore = tiling_data->elementsPerCore;
    this->tileSize = tiling_data->tileSize;
    this->innerLoops = tiling_data->innerLoops;
    this->tailSize = tiling_data->tailSize;
    this->totalElements = tiling_data->totalElements;
    this->reductionMode = tiling_data->reductionMode;
    this->scalarFactor = tiling_data->scalarFactor;
    this->programId = AscendC::GetBlockIdx();

    uint32_t start = elementsPerCore * AscendC::GetBlockIdx();

    gradOutputGm.SetGlobalBuffer((__gm__ T*)grad_output_ptr + start, elementsPerCore);
    inputGm.SetGlobalBuffer((__gm__ T*)input_ptr + start, elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ T*)target_ptr + start, elementsPerCore);
    gradInputGm.SetGlobalBuffer((__gm__ T*)grad_input_ptr + start, elementsPerCore);

    pipe.InitBuffer(inQueueGradOutput, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(inQueueInput, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(inQueueTarget, 1, this->tileSize * sizeof(T));
    pipe.InitBuffer(outQueueGradInput, 1, this->tileSize * sizeof(T));
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::Process()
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

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::CopyIn(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<T> gradOutputLocal = inQueueGradOutput.AllocTensor<T>();
    AscendC::LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();

    AscendC::DataCopy(gradOutputLocal, gradOutputGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(inputLocal, inputGm[idx * this->tileSize], copyLen);
    AscendC::DataCopy(targetLocal, targetGm[idx * this->tileSize], copyLen);

    inQueueGradOutput.EnQue(gradOutputLocal);
    inQueueInput.EnQue(inputLocal);
    inQueueTarget.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::CopyInTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<T> gradOutputLocal = inQueueGradOutput.AllocTensor<T>();
    AscendC::LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();

    AscendC::DataCopyPad(
        gradOutputLocal, gradOutputGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        inputLocal, inputGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});
    AscendC::DataCopyPad(
        targetLocal, targetGm[offset], 
        AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(T)), 0, 0},
        AscendC::DataCopyPadParams{false, 0, 0, 0});

    inQueueGradOutput.EnQue(gradOutputLocal);
    inQueueInput.EnQue(inputLocal);
    inQueueTarget.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::Compute(uint32_t computeLen)
{
    AscendC::LocalTensor<T> gradOutputLocal = inQueueGradOutput.DeQue<T>();
    AscendC::LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
    AscendC::LocalTensor<T> targetLocal = inQueueTarget.DeQue<T>();
    AscendC::LocalTensor<T> gradInputLocal = outQueueGradInput.AllocTensor<T>();

    VFComputeGrad(gradOutputLocal, inputLocal, targetLocal, gradInputLocal, computeLen);

    inQueueGradOutput.FreeTensor(gradOutputLocal);
    inQueueInput.FreeTensor(inputLocal);
    inQueueTarget.FreeTensor(targetLocal);
    outQueueGradInput.EnQue(gradInputLocal);
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::VFComputeGrad(
    const AscendC::LocalTensor<T>& gradOutputLocal, const AscendC::LocalTensor<T>& inputLocal,
    const AscendC::LocalTensor<T>& targetLocal, const AscendC::LocalTensor<T>& gradInputLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes = (count + VL_FP32 - 1) / VL_FP32;

    __local_mem__ T* gradOutPtr = (__local_mem__ T*)gradOutputLocal.GetPhyAddr();
    __local_mem__ T* inputPtr = (__local_mem__ T*)inputLocal.GetPhyAddr();
    __local_mem__ T* targetPtr = (__local_mem__ T*)targetLocal.GetPhyAddr();
    __local_mem__ T* gradInPtr = (__local_mem__ T*)gradInputLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> gradOutReg;
        AscendC::MicroAPI::RegTensor<T> inputReg;
        AscendC::MicroAPI::RegTensor<T> targetReg;
        AscendC::MicroAPI::RegTensor<T> diffReg;
        AscendC::MicroAPI::RegTensor<T> resultReg;
        AscendC::MicroAPI::RegTensor<T> scalarReg;
        AscendC::MicroAPI::MaskReg pMask;

        // Duplicate scalarFactor to scalarReg for vector-scalar multiplication
        AscendC::MicroAPI::Duplicate(scalarReg, this->scalarFactor);

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<T>(count);
            AscendC::MicroAPI::DataCopy(gradOutReg, (__local_mem__ T*)gradOutPtr + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(inputReg, (__local_mem__ T*)inputPtr + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(targetReg, (__local_mem__ T*)targetPtr + i * VL_FP32);
            
            // diff = input - target
            AscendC::MicroAPI::Sub<T>(diffReg, inputReg, targetReg, pMask);
            // result = grad_out * diff
            AscendC::MicroAPI::Mul<T>(resultReg, gradOutReg, diffReg, pMask);
            // result = result * scalarFactor (using vector-vector Mul)
            AscendC::MicroAPI::Mul<T>(resultReg, resultReg, scalarReg, pMask);
            
            AscendC::MicroAPI::DataCopy((__local_mem__ T*)gradInPtr + i * VL_FP32, resultReg, pMask);
        }
    }
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::CopyOut(uint32_t idx, uint32_t copyLen)
{
    AscendC::LocalTensor<T> gradInputLocal = outQueueGradInput.DeQue<T>();
    AscendC::DataCopy(gradInputGm[idx * this->tileSize], gradInputLocal, copyLen);
    outQueueGradInput.FreeTensor(gradInputLocal);
}

template <typename T>
__aicore__ inline void MseLossBackwardCustom<T>::CopyOutTail(uint32_t offset, uint32_t copyLen)
{
    AscendC::LocalTensor<T> gradInputLocal = outQueueGradInput.DeQue<T>();
    // Use DataCopyExtParams for DataCopyPad with GlobalTensor as destination
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(copyLen * sizeof(T));
    AscendC::DataCopyPad(gradInputGm[offset], gradInputLocal, copyParams);
    outQueueGradInput.FreeTensor(gradInputLocal);
}

} // namespace NsMseLossBackwardCustom
#endif // __MSE_LOSS_BACKWARD_CUSTOM_H__