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
            this->ProcessMiddleDim();
        } else {
            this->ProcessLastDim();
        }
    }

    __aicore__ inline void ProcessMiddleDim() {
        if (this->batchSize == 1) {
            this->ProcessMiddleDimBatchSizeOne();
        } else {

        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeOne() {
        // 二维场景，先分块，再转置，再scatter，再转置回来
        auto targetParts = this->indicesDim1 / this->coreNums;
        targetParts = targetParts > 0 ? targetParts : 1;
        targetParts = targetParts > 20 ? 20 : targetParts; // 限制使用5%额外内存
        auto partSize = this->indicesDim1 / targetParts; // 每个part的大小
        auto extraSize = this->indicesDim1 % targetParts; // 额外的大小
        
        using Q = typename std::conditional<
            (MODE == 1),
            typename std::conditional<
                std::is_same<T, int32_t>::value,
                int32_t,
                float
            >::type,
            T
        >::type;
        using V = typename std::conditional<
                  std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                  half,
                  T
                  >::type;
        using W = typename std::conditional<
                  std::is_same<Q, int8_t>::value || std::is_same<Q, uint8_t>::value || std::is_same<Q, bool>::value,
                  half,
                  Q
                  >::type;

        ScatterElementsV2NS::TransposeTileForward<T, V, Q> transposeVarTileForward;
        ScatterElementsV2NS::TransposeTileForward<T, V, Q> transposeUpdatesTileForward;
        ScatterElementsV2NS::TransposeTileForward<U, int32_t, int32_t> transposeIndicesTileForward;
        ScatterElementsV2NS::TransposeTileBackward<Q, W, T> transposeDataTileBackward;
        ScatterElementsV2NS::ScatterElements<Q, int32_t, MODE, IsScalar> scatterElements;

        for (uint32_t i = 0; i <= targetParts; i++) {
            if (i == targetParts && extraSize == 0) {
                break;
            }
            auto tileSize = (i == targetParts) ? extraSize : partSize;
            GlobalTensor<Q> xDstGm;
            GlobalTensor<int32_t> indicesDstGm;
            GlobalTensor<Q> updatesDstGm;
            xDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace));
            indicesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + partSize * this->xDim0 * sizeof(Q)));
            updatesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace + partSize * this->xDim0 * sizeof(Q) +
                                                                     partSize * this->indicesDim0 * sizeof(int32_t)));
            uint32_t coreId = 0;
            // 转置var
            transposeVarTileForward.SetCoreId(&coreId);
            transposeVarTileForward.Init(this->xGm, xDstGm, this->allUbLocal);
            transposeVarTileForward.SetShape(this->xDim0, this->xDim1, i * partSize, tileSize);
            transposeVarTileForward.SetCoreNums(this->coreNums);
            transposeVarTileForward.Process();
            // 转置indices
            transposeIndicesTileForward.SetCoreId(&coreId);
            transposeIndicesTileForward.Init(this->indicesGm, indicesDstGm, this->allUbLocal);
            transposeIndicesTileForward.SetShape(this->indicesDim0, this->indicesDim1, i * partSize, tileSize);
            transposeIndicesTileForward.SetCoreNums(this->coreNums);
            transposeIndicesTileForward.Process();

            // 转置updates
            if constexpr (!IsScalar) {
                transposeUpdatesTileForward.SetCoreId(&coreId);
                transposeUpdatesTileForward.Init(this->updatesGm, updatesDstGm, this->allUbLocal);
                transposeUpdatesTileForward.SetShape(this->updatesDim0, this->updatesDim1, i * partSize, tileSize);
                transposeUpdatesTileForward.SetCoreNums(this->coreNums);
                transposeUpdatesTileForward.Process();
            } else {
                
            }
            SyncAll();
            
            // 执行scatter
            scatterElements.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
            scatterElements.SetXInfo(tileSize, this->xDim0);
            scatterElements.SetIndicesInfo(tileSize, this->indicesDim0);
            scatterElements.SetUpdatesInfo(tileSize, this->updatesDim0);
            scatterElements.SetCoreNums(this->coreNums);
            scatterElements.Process();
            SyncAll();
            
            // 转置回来
            coreId = 0;
            transposeDataTileBackward.SetCoreId(&coreId);
            transposeDataTileBackward.Init(xDstGm, this->xGm, this->allUbLocal);
            transposeDataTileBackward.SetShape(tileSize, this->xDim0, i * partSize, this->xDim1);
            transposeDataTileBackward.SetCoreNums(this->coreNums);
            transposeDataTileBackward.Process();
            SyncAll();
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