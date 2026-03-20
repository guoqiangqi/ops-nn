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
 * \file embedding_sparse_backward_custom.h
 * \brief
 */
#ifndef __EMBEDDING_SPARSE_BACKWARD_CUSTOM_H__
#define __EMBEDDING_SPARSE_BACKWARD_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "embedding_sparse_backward_custom_tiling_data.h"
#include "embedding_sparse_backward_custom_tiling_key.h"

namespace NsEmbeddingSparseBackwardCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = 256 / sizeof(float);
constexpr uint32_t BUFFER_NUM = 2;

class EmbeddingSparseBackwardCustom {
public:
    __aicore__ inline EmbeddingSparseBackwardCustom() {}

    __aicore__ inline void Init(
        GM_ADDR grad_output_ptr, GM_ADDR indices_ptr, GM_ADDR grad_weight_ptr,
        const EmbeddingSparseBackwardCustomTilingData* tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInIndices(uint32_t idx);
    __aicore__ inline void CopyInGradRow(uint32_t idx);
    __aicore__ inline void ComputeAccumulate(uint32_t idx);
    __aicore__ inline void CopyOutGradWeight(uint32_t idx);
    __aicore__ inline void VFComputeAccumulate(
        const AscendC::LocalTensor<float>& gradRowLocal, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIndices;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradRow;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGradRow;
    TBuf<QuePosition::VECCALC> gradRowBuf;

    GlobalTensor<float> gradOutputGm;
    GlobalTensor<int64_t> indicesGm;
    GlobalTensor<float> gradWeightGm;

    uint32_t numWeights;
    int32_t paddingIdx;
    uint32_t scaleGradByFreq;
    uint32_t indicesPerCore;
    uint32_t embeddingDim;
    uint32_t vecLen;
    uint32_t usedCoreNum;
    uint32_t totalIndices;
    uint32_t programId;
    uint32_t coreStart;
};

__aicore__ inline void EmbeddingSparseBackwardCustom::Init(
    GM_ADDR grad_output_ptr, GM_ADDR indices_ptr, GM_ADDR grad_weight_ptr,
    const EmbeddingSparseBackwardCustomTilingData* tiling_data)
{
    this->numWeights = tiling_data->numWeights;
    this->paddingIdx = tiling_data->paddingIdx;
    this->scaleGradByFreq = tiling_data->scaleGradByFreq;
    this->indicesPerCore = tiling_data->indicesPerCore;
    this->embeddingDim = tiling_data->embeddingDim;
    this->vecLen = tiling_data->vecLen;
    this->usedCoreNum = tiling_data->usedCoreNum;
    this->totalIndices = tiling_data->totalIndices;
    this->programId = AscendC::GetBlockIdx();

    // Calculate start position for this core
    this->coreStart = this->programId * this->indicesPerCore;

    // Set global buffer
    gradOutputGm.SetGlobalBuffer((__gm__ float*)grad_output_ptr, this->totalIndices * this->embeddingDim);
    indicesGm.SetGlobalBuffer((__gm__ int64_t*)indices_ptr, this->totalIndices);
    gradWeightGm.SetGlobalBuffer((__gm__ float*)grad_weight_ptr, this->numWeights * this->embeddingDim);

    // Initialize pipe buffers
    pipe.InitBuffer(inQueueIndices, 1, this->indicesPerCore * sizeof(int64_t));
    pipe.InitBuffer(inQueueGradRow, 1, this->embeddingDim * sizeof(float));
    pipe.InitBuffer(outQueueGradRow, 1, this->embeddingDim * sizeof(float));
    pipe.InitBuffer(gradRowBuf, this->embeddingDim * sizeof(float));
}

__aicore__ inline void EmbeddingSparseBackwardCustom::Process()
{
    // Process each index assigned to this core
    for (uint32_t i = 0; i < this->indicesPerCore; ++i) {
        // Load index for current position
        CopyInIndices(i);
        
        // Load gradient row
        CopyInGradRow(i);
        
        // Compute accumulation (add grad to grad_weight)
        ComputeAccumulate(i);
        
        // Store result back to grad_weight
        CopyOutGradWeight(i);
    }
    
    // Global synchronization
    AscendC::SyncAll();
}

__aicore__ inline void EmbeddingSparseBackwardCustom::CopyInIndices(uint32_t idx)
{
    AscendC::LocalTensor<int64_t> indicesLocal = inQueueIndices.AllocTensor<int64_t>();
    uint32_t globalIdx = this->coreStart + idx;
    
    // Copy single index from GM to UB
    AscendC::DataCopy(indicesLocal, indicesGm[globalIdx], 1);
    inQueueIndices.EnQue(indicesLocal);
}

__aicore__ inline void EmbeddingSparseBackwardCustom::CopyInGradRow(uint32_t idx)
{
    AscendC::LocalTensor<float> gradRowLocal = inQueueGradRow.AllocTensor<float>();
    uint32_t globalIdx = this->coreStart + idx;
    uint32_t rowOffset = globalIdx * this->embeddingDim;
    
    // Check if embeddingDim is 32-byte aligned (8 elements for float32)
    if (this->embeddingDim % 8 == 0) {
        // Aligned case: use DataCopy
        AscendC::DataCopy(gradRowLocal, gradOutputGm[rowOffset], this->embeddingDim);
    } else {
        // Non-aligned case: use DataCopyPad
        AscendC::DataCopyPad(
            gradRowLocal, gradOutputGm[rowOffset],
            AscendC::DataCopyParams{1, static_cast<uint16_t>(this->embeddingDim * sizeof(float)), 0, 0},
            AscendC::DataCopyPadParams{false, 0, 0, 0});
    }
    inQueueGradRow.EnQue(gradRowLocal);
}

__aicore__ inline void EmbeddingSparseBackwardCustom::ComputeAccumulate(uint32_t idx)
{
    AscendC::LocalTensor<int64_t> indicesLocal = inQueueIndices.DeQue<int64_t>();
    AscendC::LocalTensor<float> gradRowLocal = inQueueGradRow.DeQue<float>();
    
    // Get the target index
    int64_t targetIdx = indicesLocal.GetValue(0);
    
    // Check for padding_idx
    if (this->paddingIdx >= 0 && targetIdx == this->paddingIdx) {
        inQueueIndices.FreeTensor(indicesLocal);
        inQueueGradRow.FreeTensor(gradRowLocal);
        return;
    }
    
    // Calculate target position in grad_weight
    uint32_t targetOffset = static_cast<uint32_t>(targetIdx) * this->embeddingDim;
    
    // Load current grad_weight value
    AscendC::LocalTensor<float> currentGradWeight = gradRowBuf.Get<float>();
    
    // Check if embeddingDim is 32-byte aligned
    if (this->embeddingDim % 8 == 0) {
        // Aligned case
        AscendC::DataCopy(currentGradWeight, gradWeightGm[targetOffset], this->embeddingDim);
    } else {
        // Non-aligned case: use DataCopyPad
        AscendC::DataCopyPad(
            currentGradWeight, gradWeightGm[targetOffset],
            AscendC::DataCopyParams{1, static_cast<uint16_t>(this->embeddingDim * sizeof(float)), 0, 0},
            AscendC::DataCopyPadParams{false, 0, 0, 0});
    }
    
    // Perform vector accumulation
    VFComputeAccumulate(gradRowLocal, this->embeddingDim);
    
    // Store result to output queue
    outQueueGradRow.EnQue(gradRowLocal);
    
    inQueueIndices.FreeTensor(indicesLocal);
    inQueueGradRow.FreeTensor(gradRowLocal);
}

__aicore__ inline void EmbeddingSparseBackwardCustom::CopyOutGradWeight(uint32_t idx)
{
    AscendC::LocalTensor<float> gradRowLocal = outQueueGradRow.DeQue<float>();
    
    // Get the target index from indices GM (need to reload or store it)
    // For simplicity, we recalculate the offset
    uint32_t globalIdx = this->coreStart + idx;
    int64_t targetIdx = indicesGm.GetValue(globalIdx);
    
    // Check for padding_idx
    if (this->paddingIdx >= 0 && targetIdx == this->paddingIdx) {
        outQueueGradRow.FreeTensor(gradRowLocal);
        return;
    }
    
    uint32_t targetOffset = static_cast<uint32_t>(targetIdx) * this->embeddingDim;
    
    // Store accumulated result back to grad_weight
    // Check if embeddingDim is 32-byte aligned
    if (this->embeddingDim % 8 == 0) {
        // Aligned case
        AscendC::DataCopy(gradWeightGm[targetOffset], gradRowLocal, this->embeddingDim);
    } else {
        // Non-aligned case: use DataCopyPad
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(this->embeddingDim * sizeof(float));
        AscendC::DataCopyPad(gradWeightGm[targetOffset], gradRowLocal, copyParams);
    }
    
    outQueueGradRow.FreeTensor(gradRowLocal);
}

__aicore__ inline void EmbeddingSparseBackwardCustom::VFComputeAccumulate(
    const AscendC::LocalTensor<float>& gradRowLocal, uint32_t count)
{
    if (count <= 0) {
        return;
    }

    uint16_t loopTimes = (count + VL_FP32 - 1) / VL_FP32;
    uint32_t remaining = count;

    __local_mem__ float* gradRow = (__local_mem__ float*)gradRowLocal.GetPhyAddr();
    __local_mem__ float* currentWeight = (__local_mem__ float*)gradRowBuf.Get<float>().GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> gradReg;
        AscendC::MicroAPI::RegTensor<float> weightReg;
        AscendC::MicroAPI::RegTensor<float> resultReg;
        AscendC::MicroAPI::MaskReg pMask;

        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            
            // Load grad and current weight
            AscendC::MicroAPI::DataCopy(gradReg, (__local_mem__ float*)gradRow + i * VL_FP32);
            AscendC::MicroAPI::DataCopy(weightReg, (__local_mem__ float*)currentWeight + i * VL_FP32);
            
            // Add: result = grad + weight
            AscendC::MicroAPI::Add<float>(resultReg, gradReg, weightReg, pMask);
            
            // Store result back to gradRow buffer (which will be written to grad_weight)
            AscendC::MicroAPI::DataCopy((__local_mem__ float*)gradRow + i * VL_FP32, resultReg, pMask);
        }
    }
}

} // namespace NsEmbeddingSparseBackwardCustom
#endif // __EMBEDDING_SPARSE_BACKWARD_CUSTOM_H__
