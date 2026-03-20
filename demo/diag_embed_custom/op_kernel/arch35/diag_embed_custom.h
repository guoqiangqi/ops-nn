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
 * \file diag_embed_custom.h
 * \brief diag_embed_custom kernel implementation
 */
#ifndef __DIAG_EMBED_CUSTOM_H__
#define __DIAG_EMBED_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "diag_embed_custom_tiling_data.h"
#include "diag_embed_custom_tiling_key.h"

namespace NsDiagEmbedCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class DiagEmbedCustom {
private:
    // Pipe and queue declarations
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TBuf<QuePosition::VECCALC> zeroBuf;
    
    // GM Tensor declarations
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    
    // Tiling parameters
    uint32_t n;              // Input vector length
    int32_t offset;          // Diagonal offset
    uint32_t outputSize;     // Output matrix size
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;

public:
    __aicore__ inline DiagEmbedCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, DiagEmbedCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);
    __aicore__ inline void ZeroOutput();
};

__aicore__ inline void DiagEmbedCustom::Init(GM_ADDR x, GM_ADDR y, DiagEmbedCustomTilingData* tilingData)
{
    this->n = tilingData->n;
    this->offset = tilingData->offset;
    this->outputSize = tilingData->outputSize;
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;

    // Input: 1D vector
    inputGm.SetGlobalBuffer((__gm__ float*)x, n);
    
    // Output: 2D matrix (flattened)
    outputGm.SetGlobalBuffer((__gm__ float*)y, outputSize * outputSize);

    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(zeroBuf, 256 * sizeof(float));  // Buffer for zeroing
}

__aicore__ inline void DiagEmbedCustom::ZeroOutput()
{
    // Zero out the entire output matrix using DataCopy
    // Divide the work among all cores
    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalCores = GetBlockNum();
    uint32_t totalElems = outputSize * outputSize;
    uint32_t elemsPerCore = (totalElems + totalCores - 1) / totalCores;
    uint32_t startIdx = blockIdx * elemsPerCore;
    uint32_t endIdx = (startIdx + elemsPerCore < totalElems) ? (startIdx + elemsPerCore) : totalElems;
    
    // Get zero buffer
    LocalTensor<float> zeroLocal = zeroBuf.Get<float>();
    
    // Initialize zero buffer
    for (uint32_t i = 0; i < 256; ++i) {
        zeroLocal.SetValue(i, 0.0f);
    }
    
    // Copy zeros to output in chunks
    uint32_t remaining = endIdx - startIdx;
    uint32_t chunkSize = 256;
    
    while (remaining > 0) {
        uint32_t copySize = (remaining < chunkSize) ? remaining : chunkSize;
        DataCopy(outputGm[startIdx], zeroLocal, copySize);
        startIdx += copySize;
        remaining -= copySize;
    }
}

__aicore__ inline void DiagEmbedCustom::CopyIn(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * this->elementsPerCore;
    uint32_t tileStart = loopIdx * this->tileSize;
    uint32_t globalIdx = coreStart + tileStart;
    uint32_t count = (globalIdx + this->tileSize <= this->n) ? this->tileSize : (this->n - globalIdx);
    
    if (count > 0 && globalIdx < this->n) {
        DataCopy(xLocal, inputGm[globalIdx], count);
    }
    inQueue.EnQue(xLocal);
}

__aicore__ inline void DiagEmbedCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueue.DeQue<float>();
    uint32_t blockIdx = GetBlockIdx();
    
    // Each core processes elementsPerCore elements
    uint32_t coreStart = blockIdx * this->elementsPerCore;
    uint32_t tileStart = loopIdx * this->tileSize;
    uint32_t globalIdx = coreStart + tileStart;
    
    // Process each element in the tile
    uint32_t count = (globalIdx + this->tileSize <= this->n) ? this->tileSize : (this->n - globalIdx);
    
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t vecIdx = globalIdx + i;
        if (vecIdx >= this->n) break;
        
        float value = xLocal.GetValue(i);
        
        // Calculate output position based on offset
        uint32_t row, col;
        if (this->offset >= 0) {
            // Upper diagonal: element i goes to [i, i + offset]
            row = vecIdx;
            col = vecIdx + this->offset;
        } else {
            // Lower diagonal: element i goes to [i - offset, i]
            row = vecIdx - this->offset;
            col = vecIdx;
        }
        
        // Write to output at (row, col) position
        uint32_t outIdx = row * this->outputSize + col;
        outputGm.SetValue(outIdx, value);
    }
    
    inQueue.FreeTensor(xLocal);
}

__aicore__ inline void DiagEmbedCustom::Process()
{
    // First, zero out the output matrix (all cores participate)
    ZeroOutput();
    
    // Sync all cores to ensure zeroing is complete
    SyncAll();
    
    // Process diagonal elements
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
    }
}

} // namespace NsDiagEmbedCustom

#endif // __DIAG_EMBED_CUSTOM_H__
