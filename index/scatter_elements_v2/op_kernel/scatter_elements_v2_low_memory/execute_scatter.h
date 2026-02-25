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
 * \file execute_scatter.h
 * \brief 调用transpose操作与scatter操作，实现低内存scatter_elements_v2算子。
 */

#ifndef EXECUTE_SCATTER_H
#define EXECUTE_SCATTER_H
#include "scatter_elements_v2_mte_base.h"
#include "scatter_elements_v2_transpose.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint32_t ALL_UB_SIZE = 16384 * 3 * 4; // 192 kb

template <typename T, typename U>
class ExecuteScatter {
public:
    __aicore__ inline ExecuteScatter() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR updates,
                                const ScatterElementsV2TilingData* tilingData, TPipe* tPipe, GM_ADDR workspace) {
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        this->updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
        this->indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(indices));
        this->workspaceGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace));
        
        this->batchSize = tilingData->batchSize;
        this->rows = tilingData->rows;
        this->cols = tilingData->cols;
        this->modeFlag = tilingData->modeFlag;
        this->coreNums = tilingData->coreNums;
        this->dim = tilingData->dim;
        this->updatesIsScalar = tilingData->updatesIsScalar;
        
        TPipe* pipe = tPipe;
        TBuf<TPosition::VECCALC> allUbBuf;
        pipe->InitBuffer(allUbBuf, ALL_UB_SIZE);
        this->allUbLocal = allUbBuf.Get<uint8_t>();
    }
    
    __aicore__ inline void Process() {
        if (this->dim == 1) {
            ProcessMiddleDim();
        } else {
            ProcessLastDim();
        }
    }

    __aicore__ inline void ProcessMiddleDim() {
        
    }

    

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<U> indicesGm;
    GlobalTensor<uint8_t> workspaceGm;
    uint32_t batchSize;
    uint32_t rows;
    uint32_t cols;
    uint32_t modeFlag; // 0: scatter, 1: scatter_add
    uint32_t coreNums;
    uint32_t dim; // 1: 中间轴scatter 2: 最后轴scatter
    uint32_t updatesIsScalar;// 0: 非scalar 1: scalar
    LocalTensor<uint8_t> allUbLocal;
};
}
#endif