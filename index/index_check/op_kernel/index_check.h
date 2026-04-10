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
 * \file index_check.h
 * \brief AscendC IndexCheck kernel
 */

#ifndef ASCENDC_INDEX_CHECK_H_
#define ASCENDC_INDEX_CHECK_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace IndexCheck {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t BLOCK_SIZE = 32;

template <typename IndexT>
class KernelIndexCheck {
public:
    __aicore__ inline KernelIndexCheck() {}
    
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, 
                                 const optiling::IndexCheckTilingData& tilingData)
    {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = tilingData.get_core_num();
        int64_t baseElements = tilingData.get_elements_per_core();
        int64_t remainder = tilingData.get_former_core_num(); // Number of former cores with extra element
        
        // Determine element range for this core using "front-heavy" distribution
        if (coreIdx < remainder) {
            // Former cores: handle baseElements + 1 elements
            this->coreLength = baseElements + 1;
            this->coreOffset = coreIdx * (baseElements + 1);
        } else {
            // Tail cores: handle baseElements elements
            this->coreLength = baseElements;
            this->coreOffset = remainder * (baseElements + 1) + (coreIdx - remainder) * baseElements;
        }
        
        this->indicesListPtr = indices;
        this->tensorsNum = tilingData.get_tensors_num();
        this->inputDimNum = tilingData.get_input_dim_num();
        
        // Read dimension bounds from tiling data
        for (int64_t i = 0; i < this->inputDimNum; i++) {
            this->dimBounds[i] = tilingData.get_dim_bounds(i);
        }
        
        pipe.InitBuffer(indicesQueue, BUFFER_NUM, BLOCK_SIZE * sizeof(IndexT));
    }
    
    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }
        
        // Process each tensor
        for (int64_t t = 0; t < this->tensorsNum; t++) {
            ProcessTensor(t);
        }
    }

private:
    __aicore__ inline __gm__ IndexT* GetTensorAddr(GM_ADDR indexListPtr, const int64_t tensorIdx)
    {
        // Get tensor address from aclTensorList
        __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indexListPtr);
        uint64_t tensorPtrOffset = *dataAddr;
        __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
        return reinterpret_cast<__gm__ IndexT*>(*(tensorPtr + tensorIdx));
    }
    
    __aicore__ inline void ProcessTensor(int64_t tensorIdx)
    {
        // Get tensor address
        __gm__ IndexT* tensorAddr = GetTensorAddr(this->indicesListPtr, tensorIdx);
        
        // Get dimension info for this tensor
        // Each tensor corresponds to a dimension sequentially
        int64_t dimIdx = tensorIdx;
        int64_t dimSize = this->dimBounds[dimIdx];
        
        // Set global buffer for this tensor
        indicesGm.SetGlobalBuffer(tensorAddr + this->coreOffset, this->coreLength);
        
        // Process this tensor in tiles
        int64_t tileNum = (this->coreLength + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int64_t tailTileLength = this->coreLength - (tileNum - 1) * BLOCK_SIZE;
        
        for (int64_t i = 0; i < tileNum - 1; ++i) {
            CopyIn(i, BLOCK_SIZE);
            Check(i, BLOCK_SIZE, dimSize);
        }
        if (tileNum > 0) {
            CopyIn(tileNum - 1, tailTileLength);
            Check(tileNum - 1, tailTileLength, dimSize);
        }
    }
    
    __aicore__ inline void CopyIn(int64_t progress, int64_t curTileLength)
    {
        LocalTensor<IndexT> indicesLocal = indicesQueue.AllocTensor<IndexT>();
        DataCopy(indicesLocal, indicesGm[progress * BLOCK_SIZE], curTileLength);
        indicesQueue.EnQue(indicesLocal);
    }
    
    __aicore__ inline void Check(int64_t progress, int64_t curTileLength, int64_t dimSize)
    {
        LocalTensor<IndexT> indicesLocal = indicesQueue.DeQue<IndexT>();
        
        // TODO: Implement index check logic
        // 
        // Index-to-dimension mapping:
        // - Each tensor in aclTensorList corresponds to one dimension
        // - Tensors are ordered from front to back sequentially
        // - tensorIdx == dimIdx
        // 
        // Steps:
        // 1. Read index values from indicesLocal
        // 2. Check if each index is within valid bounds [0, dimSize)
        // 3. Report error if out of bounds
        //
        // Example:
        // for (int64_t i = 0; i < curTileLength; i++) {
        //     IndexT index = indicesLocal.GetValue(i);
        //     if (index < 0 || index >= dimSize) {
        //         // Report error
        //         AscendC::Print("Index out of bounds: index=%d, dim_size=%d\n", index, dimSize);
        //     }
        // }
        
        indicesQueue.FreeTensor(indicesLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> indicesQueue;
    GlobalTensor<IndexT> indicesGm;
    
    GM_ADDR indicesListPtr;
    int64_t coreLength;
    int64_t coreOffset;
    int64_t tensorsNum;
    int64_t inputDimNum;
    int64_t dimBounds[8];
};

} // namespace IndexCheck

#endif // ASCENDC_INDEX_CHECK_H_
