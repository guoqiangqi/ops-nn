/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file exec_transpose_and_scatter_elements.h
 * \brief 调用transpose操作与scatter操作，实现低内存的scatter_elements
 */

#ifndef EXECUTE_TRANSPOSE_AND_SCATTER_H
#define EXECUTE_TRANSPOSE_AND_SCATTER_H
#include <type_traits>
#include "scatter_elements.h"
#include "transpose_tile_forward.h"
#include "transpose_tile_backward.h"


namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint32_t ALL_UB_SIZE = 16384 * 3 * 4; // 192 kb

template <typename T, typename U, const uint32_t MODE, const bool IsScalar>
class ExecTransposeAndScatterElements {
public:
    __aicore__ inline ExecTransposeAndScatterElements() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR updates,
                                const ScatterElementsV2TilingData* tilingData, TPipe* tPipe, GM_ADDR workspace) {
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        this->updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
        this->indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(indices));
        this->workspace = workspace;
        this->x = x;
        this->indices = indices;
        this->updates = updates;

        this->batchSize = tilingData->batchSize;
        this->xDim0 = tilingData->xDim0;
        this->xDim1 = tilingData->xDim1;
        this->indicesDim0 = tilingData->indicesDim0;
        this->indicesDim1 = tilingData->indicesDim1;
        this->updatesDim0 = tilingData->updatesDim0;
        this->updatesDim1 = tilingData->updatesDim1;
        this->coreNums = tilingData->coreNums;
        this->dim = tilingData->realDim;
        
        TPipe* pipe = tPipe;
        TBuf<TPosition::VECCALC> allUbBuf;
        pipe->InitBuffer(allUbBuf, ALL_UB_SIZE);
        this->allUbLocal = allUbBuf.Get<uint8_t>();
    }
    
    __aicore__ inline void Process() {
        if (this->dim == 1) {
            
        } else {
            this->ProcessLastDim();
        }
    }

    __aicore__ inline void ProcessLastDim() {
        ScatterElements<T, U, MODE, IsScalar> scatterElements;
        scatterElements.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
        scatterElements.SetXInfo(this->xDim0, this->xDim1);
        scatterElements.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
        scatterElements.SetUpdatesInfo(this->updatesDim0, this->updatesDim1);
        scatterElements.SetCoreNums(this->coreNums);
        scatterElements.Process();
    }

private:
    GM_ADDR workspace;
    GlobalTensor<T> xGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<U> indicesGm;

    GM_ADDR x;
    GM_ADDR indices;
    GM_ADDR updates;

    uint32_t batchSize;
    uint64_t xDim0 = 0; // x.shape[0]
    uint64_t xDim1 = 0; // x.shape[1]
    uint64_t indicesDim0 = 0; // indices.shape[0]
    uint64_t indicesDim1 = 0; // indices.shape[1]
    uint64_t updatesDim0 = 0; // updates.shape[0]
    uint64_t updatesDim1 = 0; // updates.shape[1]
    uint32_t coreNums;
    uint32_t dim; // 1: 中间轴scatter 2: 最后轴scatter
    LocalTensor<uint8_t> allUbLocal;
};
}
#endif