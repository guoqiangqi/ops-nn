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
 * \file kl_div_custom.h
 * \brief
 */
#ifndef __KL_DIV_CUSTOM_H__
#define __KL_DIV_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "../inc/platform.h"
#include "kl_div_custom_tiling_data.h"
#include "kl_div_custom_tiling_key.h"

namespace NsKlDivCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

template <typename T>
class KlDivCustom {
public:
    __aicore__ inline KlDivCustom() {}

    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, KlDivCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t currentTileSize);
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t currentTileSize);
    __aicore__ inline void Compute(uint32_t currentTileSize);
    __aicore__ inline void ComputeTail(uint32_t currentTileSize);
    __aicore__ inline void CopyOut(uint32_t tileIdx, uint32_t currentTileSize);
    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t currentTileSize);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> logTargetBuf;
    TBuf<QuePosition::VECCALC> diffBuf;

    GlobalTensor<T> inputGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> outputGm;

    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t vecLen;
    uint32_t blockIdx;
};

template <typename T>
__aicore__ inline void KlDivCustom<T>::Init(GM_ADDR input_ptr, GM_ADDR target_ptr, GM_ADDR output_ptr, KlDivCustomTilingData* tiling_data)
{
    this->elementsPerCore = tiling_data->elementsPerCore;
    this->tileSize = tiling_data->tileSize;
    this->innerLoops = tiling_data->innerLoops;
    this->tailSize = tiling_data->tailSize;
    this->vecLen = tiling_data->vecLen;
    this->blockIdx = GetBlockIdx();

    uint32_t coreStart = this->blockIdx * this->elementsPerCore;

    inputGm.SetGlobalBuffer((__gm__ T*)input_ptr + coreStart, this->elementsPerCore);
    targetGm.SetGlobalBuffer((__gm__ T*)target_ptr + coreStart, this->elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ T*)output_ptr + coreStart, this->elementsPerCore);

    pipe.InitBuffer(inQueueInput, BUFFER_NUM, this->tileSize * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->tileSize * sizeof(T));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(T));
    pipe.InitBuffer(logTargetBuf, this->tileSize * sizeof(T));
    pipe.InitBuffer(diffBuf, this->tileSize * sizeof(T));
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::Process()
{
    // Process full tiles
    for (uint32_t i = 0; i < innerLoops; i++) {
        CopyIn(i, tileSize);
        Compute(tileSize);
        CopyOut(i, tileSize);
    }

    // Process tail if exists
    if (tailSize > 0) {
        uint32_t tailOffset = innerLoops * tileSize;
        CopyInTail(tailOffset, tailSize);
        ComputeTail(tailSize);
        CopyOutTail(tailOffset, tailSize);
    }
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::CopyIn(uint32_t tileIdx, uint32_t currentTileSize)
{
    uint32_t offset = tileIdx * tileSize;

    LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();

    DataCopy(inputLocal, inputGm[offset], currentTileSize);
    DataCopy(targetLocal, targetGm[offset], currentTileSize);

    inQueueInput.EnQue(inputLocal);
    inQueueTarget.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::CopyInTail(uint32_t offset, uint32_t currentTileSize)
{
    LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();

    // Use DataCopyPad for non-aligned data transfer
    DataCopyPad(inputLocal, inputGm[offset], {1, static_cast<uint16_t>(currentTileSize * sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(targetLocal, targetGm[offset], {1, static_cast<uint16_t>(currentTileSize * sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});

    inQueueInput.EnQue(inputLocal);
    inQueueTarget.EnQue(targetLocal);
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::Compute(uint32_t currentTileSize)
{
    LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
    LocalTensor<T> targetLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> outputLocal = outQueue.AllocTensor<T>();
    LocalTensor<T> logTargetLocal = logTargetBuf.Get<T>();
    LocalTensor<T> diffLocal = diffBuf.Get<T>();

    uint32_t vecLoops = currentTileSize / VL_FP32;

    __local_mem__ float* inputPtr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* targetPtr = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* logTargetPtr = (__local_mem__ float*)logTargetLocal.GetPhyAddr();
    __local_mem__ float* diffPtr = (__local_mem__ float*)diffLocal.GetPhyAddr();
    __local_mem__ float* outputPtr = (__local_mem__ float*)outputLocal.GetPhyAddr();

    // Phase 1: Compute log(target) - input
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> targetReg;
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> logTargetReg;
        MicroAPI::RegTensor<float> diffReg;
        MicroAPI::MaskReg maskReg;

        uint32_t remaining = currentTileSize;
        for (uint16_t i = 0; i < vecLoops; i++) {
            maskReg = MicroAPI::UpdateMask<float>(remaining);

            MicroAPI::DataCopy(targetReg, targetPtr + i * VL_FP32);
            MicroAPI::DataCopy(inputReg, inputPtr + i * VL_FP32);
            MicroAPI::Ln(logTargetReg, targetReg, maskReg);
            MicroAPI::Sub(diffReg, logTargetReg, inputReg, maskReg);
            MicroAPI::DataCopy(diffPtr + i * VL_FP32, diffReg, maskReg);
        }
    }

    // Phase 2: Compute target * diff
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> targetReg;
        MicroAPI::RegTensor<float> diffReg;
        MicroAPI::RegTensor<float> outputReg;
        MicroAPI::MaskReg maskReg;

        uint32_t remaining = currentTileSize;
        for (uint16_t i = 0; i < vecLoops; i++) {
            maskReg = MicroAPI::UpdateMask<float>(remaining);

            MicroAPI::DataCopy(targetReg, targetPtr + i * VL_FP32);
            MicroAPI::DataCopy(diffReg, diffPtr + i * VL_FP32);
            MicroAPI::Mul(outputReg, targetReg, diffReg, maskReg);
            MicroAPI::DataCopy(outputPtr + i * VL_FP32, outputReg, maskReg);
        }
    }

    inQueueInput.FreeTensor(inputLocal);
    inQueueTarget.FreeTensor(targetLocal);
    outQueue.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::ComputeTail(uint32_t currentTileSize)
{
    LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
    LocalTensor<T> targetLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> outputLocal = outQueue.AllocTensor<T>();
    LocalTensor<T> logTargetLocal = logTargetBuf.Get<T>();
    LocalTensor<T> diffLocal = diffBuf.Get<T>();

    uint32_t vecLoops = (currentTileSize + VL_FP32 - 1) / VL_FP32;

    __local_mem__ float* inputPtr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* targetPtr = (__local_mem__ float*)targetLocal.GetPhyAddr();
    __local_mem__ float* logTargetPtr = (__local_mem__ float*)logTargetLocal.GetPhyAddr();
    __local_mem__ float* diffPtr = (__local_mem__ float*)diffLocal.GetPhyAddr();
    __local_mem__ float* outputPtr = (__local_mem__ float*)outputLocal.GetPhyAddr();

    // Phase 1: Compute log(target) - input
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> targetReg;
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> logTargetReg;
        MicroAPI::RegTensor<float> diffReg;
        MicroAPI::MaskReg maskReg;

        uint32_t remaining = currentTileSize;
        for (uint16_t i = 0; i < vecLoops; i++) {
            maskReg = MicroAPI::UpdateMask<float>(remaining);

            MicroAPI::DataCopy(targetReg, targetPtr + i * VL_FP32);
            MicroAPI::DataCopy(inputReg, inputPtr + i * VL_FP32);
            MicroAPI::Ln(logTargetReg, targetReg, maskReg);
            MicroAPI::Sub(diffReg, logTargetReg, inputReg, maskReg);
            MicroAPI::DataCopy(diffPtr + i * VL_FP32, diffReg, maskReg);
        }
    }

    // Phase 2: Compute target * diff
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> targetReg;
        MicroAPI::RegTensor<float> diffReg;
        MicroAPI::RegTensor<float> outputReg;
        MicroAPI::MaskReg maskReg;

        uint32_t remaining = currentTileSize;
        for (uint16_t i = 0; i < vecLoops; i++) {
            maskReg = MicroAPI::UpdateMask<float>(remaining);

            MicroAPI::DataCopy(targetReg, targetPtr + i * VL_FP32);
            MicroAPI::DataCopy(diffReg, diffPtr + i * VL_FP32);
            MicroAPI::Mul(outputReg, targetReg, diffReg, maskReg);
            MicroAPI::DataCopy(outputPtr + i * VL_FP32, outputReg, maskReg);
        }
    }

    inQueueInput.FreeTensor(inputLocal);
    inQueueTarget.FreeTensor(targetLocal);
    outQueue.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::CopyOut(uint32_t tileIdx, uint32_t currentTileSize)
{
    uint32_t offset = tileIdx * tileSize;

    LocalTensor<T> outputLocal = outQueue.DeQue<T>();

    DataCopy(outputGm[offset], outputLocal, currentTileSize);

    outQueue.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void KlDivCustom<T>::CopyOutTail(uint32_t offset, uint32_t currentTileSize)
{
    LocalTensor<T> outputLocal = outQueue.DeQue<T>();

    // Use DataCopyPad for non-aligned data transfer
    DataCopyPad(outputGm[offset], outputLocal, {1, static_cast<uint16_t>(currentTileSize * sizeof(T)), 0, 0, 0});

    outQueue.FreeTensor(outputLocal);
}

} // namespace NsKlDivCustom
#endif // __KL_DIV_CUSTOM_H__