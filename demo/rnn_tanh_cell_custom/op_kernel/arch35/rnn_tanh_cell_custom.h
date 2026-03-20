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
 * \file rnn_tanh_cell_custom.h
 * \brief
 */
#ifndef __RNN_TANH_CELL_CUSTOM_H__
#define __RNN_TANH_CELL_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "rnn_tanh_cell_custom_tiling_data.h"
#include "rnn_tanh_cell_custom_tiling_key.h"

namespace NsRnnTanhCellCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class RnnTanhCellCustom {
public:
    __aicore__ inline RnnTanhCellCustom(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR hx, GM_ADDR hy, RnnTanhCellCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);

private:
    // Global Memory Tensors
    GlobalTensor<float> inputGm;
    GlobalTensor<float> hxGm;
    GlobalTensor<float> hyGm;
    
    // TQue for data transfer
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueH;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    
    // Tiling parameters
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t coreStart;
};

__aicore__ inline void RnnTanhCellCustom::Init(GM_ADDR input, GM_ADDR hx, GM_ADDR hy, RnnTanhCellCustomTilingData* tilingData)
{
    // Get tiling parameters
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;
    
    // Calculate core start position
    uint32_t coreIdx = GetBlockIdx();
    this->coreStart = coreIdx * this->elementsPerCore;
    
    // Set Global Buffer for all tensors
    inputGm.SetGlobalBuffer((__gm__ float*)input + this->coreStart, this->elementsPerCore);
    hxGm.SetGlobalBuffer((__gm__ float*)hx + this->coreStart, this->elementsPerCore);
    hyGm.SetGlobalBuffer((__gm__ float*)hy + this->coreStart, this->elementsPerCore);
    
    // Initialize input queues (VECIN for copyin)
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(inQueueH, BUFFER_NUM, this->tileSize * sizeof(float));
    
    // Initialize output queue (VECOUT for copyout)
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void RnnTanhCellCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

__aicore__ inline void RnnTanhCellCustom::CopyIn(uint32_t loopIdx)
{
    uint32_t offset = loopIdx * this->tileSize;
    
    // Allocate tensors from input queues
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    LocalTensor<float> hLocal = inQueueH.AllocTensor<float>();
    
    // Copy data from GM to UB using DataCopyPad for safety
    DataCopyPad(xLocal, inputGm[offset], {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(hLocal, hxGm[offset], {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0}, {false, 0, 0, 0});
    
    // Enqueue to compute stage
    inQueueX.EnQue(xLocal);
    inQueueH.EnQue(hLocal);
}

__aicore__ inline void RnnTanhCellCustom::Compute(uint32_t loopIdx)
{
    // Dequeue input tensors
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    LocalTensor<float> hLocal = inQueueH.DeQue<float>();
    
    // Allocate output tensor
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
    
    // Vector length for MicroAPI (256 bytes / 4 bytes per float = 64)
    static constexpr uint32_t VL_FP32 = 64;
    uint16_t vecLoops = static_cast<uint16_t>(this->tileSize / VL_FP32);
    
    __local_mem__ float* xPtr = (__local_mem__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* hPtr = (__local_mem__ float*)hLocal.GetPhyAddr();
    __local_mem__ float* outPtr = (__local_mem__ float*)outLocal.GetPhyAddr();
    
    __VEC_SCOPE__ {
        // Vector registers for computation
        MicroAPI::RegTensor<float> vregX;
        MicroAPI::RegTensor<float> vregH;
        MicroAPI::RegTensor<float> vregSum;
        MicroAPI::RegTensor<float> vregOut;
        MicroAPI::RegTensor<float> vregExpPos;
        MicroAPI::RegTensor<float> vregExpNeg;
        MicroAPI::RegTensor<float> vregNeg;
        MicroAPI::RegTensor<float> vregNumerator;
        MicroAPI::RegTensor<float> vregDenominator;
        
        MicroAPI::MaskReg pMask;
        uint32_t sreg = this->tileSize;
        
        for (uint16_t j = 0; j < vecLoops; j++) {
            pMask = MicroAPI::UpdateMask<float>(sreg);
            uint32_t base = j * VL_FP32;
            
            // Load data to registers
            MicroAPI::DataCopy(vregX, xPtr + base);
            MicroAPI::DataCopy(vregH, hPtr + base);
            
            // sum = input + hx
            MicroAPI::Add<float, MicroAPI::MaskMergeMode::ZEROING>(vregSum, vregX, vregH, pMask);
            
            // tanh(sum) = (exp(sum) - exp(-sum)) / (exp(sum) + exp(-sum))
            // exp(sum)
            MicroAPI::Exp<float, MicroAPI::MaskMergeMode::ZEROING>(vregExpPos, vregSum, pMask);
            
            // exp(-sum)
            MicroAPI::Neg<float, MicroAPI::MaskMergeMode::ZEROING>(vregNeg, vregSum, pMask);
            MicroAPI::Exp<float, MicroAPI::MaskMergeMode::ZEROING>(vregExpNeg, vregNeg, pMask);
            
            // numerator = exp(sum) - exp(-sum)
            MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(vregNumerator, vregExpPos, vregExpNeg, pMask);
            
            // denominator = exp(sum) + exp(-sum)
            MicroAPI::Add<float, MicroAPI::MaskMergeMode::ZEROING>(vregDenominator, vregExpPos, vregExpNeg, pMask);
            
            // out = numerator / denominator
            MicroAPI::Div<float, MicroAPI::MaskMergeMode::ZEROING>(vregOut, vregNumerator, vregDenominator, pMask);
            
            // Store result to output UB
            MicroAPI::DataCopy(outPtr + base, vregOut, pMask);
        }
    }
    
    // Enqueue output and free input tensors
    outQueue.EnQue(outLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueH.FreeTensor(hLocal);
}

__aicore__ inline void RnnTanhCellCustom::CopyOut(uint32_t loopIdx)
{
    uint32_t offset = loopIdx * this->tileSize;
    
    // Dequeue output tensor
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    
    // Copy data from UB to GM using DataCopyPad for safety
    DataCopyPad(hyGm[offset], outLocal, {1, static_cast<uint16_t>(this->tileSize * sizeof(float)), 0, 0, 0});
    
    // Free output tensor
    outQueue.FreeTensor(outLocal);
}

} // namespace NsRnnTanhCellCustom
#endif // __RNN_TANH_CELL_CUSTOM_H__
