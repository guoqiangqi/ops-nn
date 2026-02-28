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
#include <type_traits>
#include "scatter_elements_v2_mte_base.h"
#include "scatter_elements_v2_transpose.h"
#include "transpose_tile_forward.h"
#include "transpose_tile_backward.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint32_t ALL_UB_SIZE = 16384 * 3 * 4; // 192 kb

template <typename T, typename U>
class ExecuteScatter {
public:
    __aicore__ inline ExecuteScatter() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR updates,
                                const ScatterElementsDebugTilingData* tilingData, TPipe* tPipe, GM_ADDR workspace) {
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        this->updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
        this->indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(indices));
        this->workspace = workspace;

        this->batchSize = tilingData->batchSize;
        this->xDim0 = tilingData->xDim0;
        this->xDim1 = tilingData->xDim1;
        this->indicesDim0 = tilingData->indicesDim0;
        this->indicesDim1 = tilingData->indicesDim1;
        this->updatesDim0 = tilingData->updatesDim0;
        this->updatesDim1 = tilingData->updatesDim1;
        this->mode = tilingData->mode;
        this->coreNums = tilingData->coreNums;
        this->dim = tilingData->realDim;
        this->updatesIsScalar = tilingData->updatesIsScalar;
        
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
            // this->ProcessMiddleDimBatchSizeN();
        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeOne() {
        // 二维场景，先分块，再转置，再scatter，再转置回来
        auto targetParts = this->indicesDim1 / this->coreNums; // 一份coreNum，可切成多少份
        targetParts = targetParts > 0 ? targetParts : 1;
        targetParts = targetParts > 5 ? 5 : targetParts;
        auto partSize = this->indicesDim1 / targetParts; // 每个part的大小
        auto extraSize = this->indicesDim1 % targetParts; // 额外的大小
        
        using Q = typename std::conditional<
            std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
            half,
            float
        >::type;
        ScatterElementsV2NS::TransposeTileForward<T, Q> transposeVarTileForward; // 用于转置var到workspace
        ScatterElementsV2NS::TransposeTileForward<T, Q> transposeUpdatesTileForward; // 用于转置updates到workspace
        ScatterElementsV2NS::TransposeTileForward<U, int32_t> transposeIndicesTileForward; // 用于转置indices
        ScatterElementsV2NS::TransposeTileBackward<Q, T> transposeDataTileBackward; // 用于将var从workspace转置回来
        ScatterElementsV2NS::ScatterElementsMteBase<Q, int32_t> scatterElementsMteBase; // 用于scatter

        uint32_t coreId = 0;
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
            // 先转置var
            transposeVarTileForward.SetCoreId(coreId);
            transposeVarTileForward.Init(this->xGm, xDstGm, this->allUbLocal);
            transposeVarTileForward.SetShape(this->xDim0, this->xDim1, i * partSize, tileSize);
            transposeVarTileForward.SetCoreNums(this->coreNums);
            transposeVarTileForward.Process();
            // 再转置indices
            transposeIndicesTileForward.SetCoreId(coreId);
            transposeIndicesTileForward.Init(this->indicesGm, indicesDstGm, this->allUbLocal);
            transposeIndicesTileForward.SetShape(this->indicesDim0, this->indicesDim1, i * partSize, tileSize);
            transposeIndicesTileForward.SetCoreNums(this->coreNums);
            transposeIndicesTileForward.Process();
            // 最后转置updates
            transposeUpdatesTileForward.SetCoreId(coreId);
            transposeUpdatesTileForward.Init(this->updatesGm, updatesDstGm, this->allUbLocal);
            transposeUpdatesTileForward.SetShape(this->updatesDim0, this->updatesDim1, i * partSize, tileSize);
            transposeUpdatesTileForward.SetCoreNums(this->coreNums);
            transposeUpdatesTileForward.Process();
            SyncAll(); // todo: tiling里需要做相应的设置
            // 最后scatter
            scatterElementsMteBase.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
            scatterElementsMteBase.SetXInfo(tileSize, this->xDim0);
            scatterElementsMteBase.SetIndicesInfo(tileSize, this->indicesDim0);
            scatterElementsMteBase.SetUpdatesInfo(tileSize, this->updatesDim0);
            scatterElementsMteBase.SetCoreNums(this->coreNums);
            scatterElementsMteBase.Process();
            SyncAll();
            // 最后转置回来
            coreId = 0;
            transposeDataTileBackward.SetCoreId(coreId);
            transposeDataTileBackward.Init(xDstGm, this->xGm, this->allUbLocal);
            transposeDataTileBackward.SetShape(tileSize, this->xDim0, i * partSize, this->xDim1);
            transposeDataTileBackward.SetCoreNums(this->coreNums);
            transposeDataTileBackward.Process();
        }

    }

    __aicore__ inline void ProcessLastDim() {
        // batchSize = 1
        // ScatterElementsMteBase<T, U> scatterElementsMteBase;
        // scatterElementsMteBase.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
        // scatterElementsMteBase.SetXInfo(this->xDim0, this->xDim1);
        // scatterElementsMteBase.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
        // scatterElementsMteBase.SetUpdatesInfo(this->updatesDim0, this->updatesDim1);
        // scatterElementsMteBase.SetCoreNums(this->coreNums);
        // scatterElementsMteBase.Process();
    }

private:
    GM_ADDR workspace;
    GlobalTensor<T> xGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<U> indicesGm;
    uint32_t batchSize;
    uint64_t xDim0 = 0; // x.shape[0]
    uint64_t xDim1 = 0; // x.shape[1]
    uint64_t indicesDim0 = 0; // indices.shape[0]
    uint64_t indicesDim1 = 0; // indices.shape[1]
    uint64_t updatesDim0 = 0; // updates.shape[0]
    uint64_t updatesDim1 = 0; // updates.shape[1]
    uint32_t mode; // 0: scatter, 1: scatter_add
    uint32_t coreNums;
    uint32_t dim; // 1: 中间轴scatter 2: 最后轴scatter
    uint32_t updatesIsScalar;// 0: 非scalar 1: scalar
    LocalTensor<uint8_t> allUbLocal;
};
}
#endif