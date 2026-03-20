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
 * \file diagonal_copy_custom.h
 * \brief
 */
#ifndef __DIAGONAL_COPY_CUSTOM_H__
#define __DIAGONAL_COPY_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "diagonal_copy_custom_tiling_data.h"
#include "diagonal_copy_custom_tiling_key.h"

namespace NsDiagonalCopyCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class DiagonalCopyCustom {
public:
    __aicore__ inline DiagonalCopyCustom(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, DiagonalCopyCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t elemStart, int64_t actualElems);
    __aicore__ inline void CopyOut(int64_t elemStart, int64_t actualElems);
    __aicore__ inline void Compute(int64_t elemStart, int64_t actualElems);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<float> xGm;
    GlobalTensor<float> yGm;
    DiagonalCopyCustomTilingData* tiling;
    int64_t tileLength;
};

__aicore__ inline void DiagonalCopyCustom::Init(GM_ADDR x, GM_ADDR y, DiagonalCopyCustomTilingData* tilingData)
{
    tiling = tilingData;
    tileLength = tiling->tileLength;
    
    // Get block index
    uint32_t blockIdx = GetBlockIdx();
    
    // Calculate start and end elements for this core
    int64_t elemsPerCore = (tiling->outputSize + tiling->nCores - 1) / tiling->nCores;
    int64_t elemStart = blockIdx * elemsPerCore;
    int64_t elemEnd = elemStart + elemsPerCore;
    if (elemEnd > tiling->outputSize) {
        elemEnd = tiling->outputSize;
    }
    int64_t actualElems = elemEnd - elemStart;
    
    // Set global buffer
    xGm.SetGlobalBuffer((__gm__ float*)x);
    yGm.SetGlobalBuffer((__gm__ float*)y);
    
    // Initialize buffers - tileLength in bytes for float32
    uint32_t bufSize = static_cast<uint32_t>(tileLength * sizeof(float));
    pipe.InitBuffer(inQueue, BUFFER_NUM, bufSize);
    pipe.InitBuffer(outQueue, BUFFER_NUM, bufSize);
}

__aicore__ inline void DiagonalCopyCustom::CopyIn(int64_t elemStart, int64_t actualElems)
{
    LocalTensor<float> inLocal = inQueue.AllocTensor<float>();
    uint32_t copyLen = static_cast<uint32_t>(actualElems);
    uint32_t copyBytes = copyLen * sizeof(float);
    
    // Check if data is 32-byte aligned
    if (copyBytes % 32 == 0) {
        AscendC::DataCopy(inLocal, xGm[elemStart], copyLen);
    } else {
        // Use DataCopyPad for non-aligned data
        AscendC::DataCopyPad(inLocal, xGm[elemStart], 
            {1, static_cast<uint16_t>(copyBytes), 0, 0, 0}, 
            {false, 0, 0, 0});
    }
    inQueue.EnQue(inLocal);
}

__aicore__ inline int64_t ComputeInputIndex(int64_t outputIdx, int64_t diagLen, int64_t offset, 
                                                   int64_t dim1, int64_t dim2, int64_t shape0, 
                                                   int64_t shape1, int64_t shape2)
{
    // For 3D input [shape0, shape1, shape2]
    // Get the remaining dimension (not dim1 or dim2)
    int64_t remainDim = 3 - dim1 - dim2;  // Works for 3D: 0+1+2=3
    int64_t remainSize = (remainDim == 0) ? shape0 : ((remainDim == 1) ? shape1 : shape2);
    
    // Get dimensions for diagonal
    int64_t dim1Size = (dim1 == 0) ? shape0 : ((dim1 == 1) ? shape1 : shape2);
    int64_t dim2Size = (dim2 == 0) ? shape0 : ((dim2 == 1) ? shape1 : shape2);
    
    // Calculate indices in output
    int64_t remainIdx = outputIdx / diagLen;  // Index along remaining dimension
    int64_t diagIdx = outputIdx % diagLen;    // Index along diagonal
    
    // Calculate indices in input for diagonal dimensions
    int64_t dim1Idx, dim2Idx;
    if (offset >= 0) {
        dim1Idx = diagIdx;
        dim2Idx = diagIdx + offset;
    } else {
        dim1Idx = diagIdx - offset;
        dim2Idx = diagIdx;
    }
    
    // Build input index based on which dimension is which
    int64_t indices[3];
    indices[remainDim] = remainIdx;
    indices[dim1] = dim1Idx;
    indices[dim2] = dim2Idx;
    
    // Compute linear index: indices[0] * shape1 * shape2 + indices[1] * shape2 + indices[2]
    int64_t inputIdx = indices[0] * shape1 * shape2 + indices[1] * shape2 + indices[2];
    return inputIdx;
}

__aicore__ inline void DiagonalCopyCustom::Compute(int64_t elemStart, int64_t actualElems)
{
    LocalTensor<float> inLocal = inQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
    
    // Get tiling parameters
    int64_t offset = tiling->offset;
    int64_t dim1 = tiling->dim1;
    int64_t dim2 = tiling->dim2;
    int64_t shape0 = tiling->inputShape0;
    int64_t shape1 = tiling->inputShape1;
    int64_t shape2 = tiling->inputShape2;
    
    // Calculate diagonal length
    int64_t dim1Size = (dim1 == 0) ? shape0 : ((dim1 == 1) ? shape1 : shape2);
    int64_t dim2Size = (dim2 == 0) ? shape0 : ((dim2 == 1) ? shape1 : shape2);
    int64_t diagLen;
    if (offset >= 0) {
        diagLen = (dim1Size < dim2Size - offset) ? dim1Size : (dim2Size - offset);
    } else {
        diagLen = (dim1Size + offset < dim2Size) ? (dim1Size + offset) : dim2Size;
    }
    
    // Copy elements one by one (simplified approach)
    for (int64_t i = 0; i < actualElems; i++) {
        int64_t outputIdx = elemStart + i;
        int64_t inputIdx = ComputeInputIndex(outputIdx, diagLen, offset, dim1, dim2, shape0, shape1, shape2);
        
        // Copy single element
        outLocal.SetValue(i, xGm.GetValue(inputIdx));
    }
    
    inQueue.FreeTensor(inLocal);
    outQueue.EnQue(outLocal);
}

__aicore__ inline void DiagonalCopyCustom::CopyOut(int64_t elemStart, int64_t actualElems)
{
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    uint32_t copyLen = static_cast<uint32_t>(actualElems);
    uint32_t copyBytes = copyLen * sizeof(float);
    
    // Check if data is 32-byte aligned
    if (copyBytes % 32 == 0) {
        AscendC::DataCopy(yGm[elemStart], outLocal, copyLen);
    } else {
        // Use DataCopyPad for non-aligned data
        // For output (UB to GM), we don't need padParams
        AscendC::DataCopyPad(yGm[elemStart], outLocal, 
            {1, static_cast<uint16_t>(copyBytes), 0, 0, 0});
    }
    outQueue.FreeTensor(outLocal);
}

__aicore__ inline void DiagonalCopyCustom::Process()
{
    uint32_t blockIdx = GetBlockIdx();
    
    // Calculate range for this core
    int64_t elemsPerCore = (tiling->outputSize + tiling->nCores - 1) / tiling->nCores;
    int64_t elemStart = blockIdx * elemsPerCore;
    int64_t elemEnd = elemStart + elemsPerCore;
    if (elemEnd > tiling->outputSize) {
        elemEnd = tiling->outputSize;
    }
    int64_t totalElems = elemEnd - elemStart;
    
    // Process data in tiles
    int64_t remaining = totalElems;
    int64_t currentStart = elemStart;
    
    while (remaining > 0) {
        int64_t actualElems = (remaining < tileLength) ? remaining : tileLength;
        
        CopyIn(currentStart, actualElems);
        Compute(currentStart, actualElems);
        CopyOut(currentStart, actualElems);
        
        remaining -= actualElems;
        currentStart += actualElems;
    }
}

} // namespace NsDiagonalCopyCustom
#endif // DIAGONAL_COPY_CUSTOM_H