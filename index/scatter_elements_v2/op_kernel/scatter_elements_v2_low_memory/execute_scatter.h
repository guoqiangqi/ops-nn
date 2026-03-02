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
#include "scatter_elements_two_dims.h"
#include "transpose_tile_forward.h"
#include "transpose_tile_backward.h"
#include "transpose_batch_forward.h"
#include "transpose_batch_backward.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint32_t ALL_UB_SIZE = 16384 * 3 * 4; // 192 kb

// 宏函数：执行转置操作
#define EXECUTE_TRANSPOSE_OPERATION(obj, srcGm, dstGm, dim0, dim1, start, size) \
    do { \
        obj.SetCoreId(coreId); \
        obj.Init(srcGm, dstGm, this->allUbLocal); \
        obj.SetShape(dim0, dim1, start, size); \
        obj.SetCoreNums(this->coreNums); \
        obj.Process(); \
    } while(0)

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
            this->ProcessMiddleDimBatchSizeN();
        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeN() {
        // 三维场景
        if (this->batchSize > 5) {
            // batchSize分成5份，每份内的batch作为1块
            uint32_t targetParts = 5;
            uint32_t partSize = this->batchSize / targetParts;
            uint32_t extraBatch = this->batchSize % targetParts;
            for (uint32_t i = 0; i <= targetParts; i++) {
                if (i == targetParts && extraBatch == 0) {
                    break;
                }
                uint32_t tileBatchSize = (i == targetParts ? extraBatch : partSize);
                uint32_t tileStart = i * partSize;

                uint32_t coreId = 0;
                using Q = typename std::conditional<
                    std::is_same<T, int32_t>::value,
                    int32_t,
                    typename std::conditional<
                        std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                        half,
                        float
                    >::type
                >::type;
                GlobalTensor<Q> xDstGm;
                GlobalTensor<int32_t> indicesDstGm;
                GlobalTensor<Q> updatesDstGm;
                xDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace));
                indicesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + partSize * this->xDim1 * this->xDim0 * sizeof(Q)));
                updatesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace + partSize * (this->xDim1 * this->xDim0 * sizeof(Q) +
                                                                     this->indicesDim1 * this->indicesDim0 * sizeof(int32_t))));
                GlobalTensor<T> xSrcGm;
                GlobalTensor<U> indicesSrcGm;
                GlobalTensor<T> updatesSrcGm;
                xSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->x) + tileStart * this->xDim1 * this->xDim0);
                indicesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(this->indices) + tileStart * this->indicesDim1 * this->indicesDim0);
                updatesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->updates) + tileStart * this->updatesDim1 * this->updatesDim0);

                ScatterElementsV2NS::TransposeBatchForward<T, Q> transposeVarBatchForward; // 用于转置var到workspace
                ScatterElementsV2NS::TransposeBatchForward<T, Q> transposeUpdatesBatchForward; // 用于转置updates到workspace
                ScatterElementsV2NS::TransposeBatchForward<U, int32_t> transposeIndicesBatchForward; // 用于转置indices
                ScatterElementsV2NS::TransposeBatchBackward<Q, T> transposeDataBatchBackward; // 用于将var从workspace转置回来
                ScatterElementsV2NS::ScatterElementsTwoDims<Q, int32_t> scatterElementsTwoDims;

                transposeVarBatchForward.Init(xSrcGm, xDstGm, this->allUbLocal);
                transposeVarBatchForward.SetCoreId(&coreId);
                transposeVarBatchForward.SetShape(tileBatchSize, this->xDim0, this->xDim1);
                transposeVarBatchForward.SetCoreNums(this->coreNums);
                transposeVarBatchForward.Process();

                transposeUpdatesBatchForward.Init(updatesSrcGm, updatesDstGm, this->allUbLocal);
                transposeUpdatesBatchForward.SetCoreId(&coreId);
                transposeUpdatesBatchForward.SetShape(tileBatchSize, this->updatesDim0, this->updatesDim1);
                transposeUpdatesBatchForward.SetCoreNums(this->coreNums);
                transposeUpdatesBatchForward.Process();
                
                transposeIndicesBatchForward.Init(indicesSrcGm, indicesDstGm, this->allUbLocal);
                transposeIndicesBatchForward.SetCoreId(&coreId);
                transposeIndicesBatchForward.SetShape(tileBatchSize, this->indicesDim0, this->indicesDim1);
                transposeIndicesBatchForward.SetCoreNums(this->coreNums);
                transposeIndicesBatchForward.Process();

                SyncAll();
                scatterElementsTwoDims.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
                scatterElementsTwoDims.SetMode(this->mode);
                scatterElementsTwoDims.SetUpdatesIsScalar(this->updatesIsScalar);
                scatterElementsTwoDims.SetXInfo(this->xDim1 * tileBatchSize, this->xDim0);
                scatterElementsTwoDims.SetIndicesInfo(this->indicesDim1 * tileBatchSize, this->indicesDim0);
                scatterElementsTwoDims.SetUpdatesInfo(this->updatesDim1 * tileBatchSize, this->updatesDim0);
                scatterElementsTwoDims.SetCoreNums(this->coreNums);
                scatterElementsTwoDims.Process();

                SyncAll();
                coreId = 0;
                transposeDataBatchBackward.Init(xDstGm, xSrcGm, this->allUbLocal);
                transposeDataBatchBackward.SetCoreId(&coreId);
                transposeDataBatchBackward.SetShape(tileBatchSize, this->xDim1, this->xDim0);
                transposeDataBatchBackward.SetCoreNums(this->coreNums);
                transposeDataBatchBackward.Process();
                SyncAll();
            }

        } else {
            // 单个batch就是1块
            for (uint32_t i = 0; i < this->batchSize; i++) {
                uint32_t coreId = 0;
                using Q = typename std::conditional<
                    std::is_same<T, int32_t>::value,
                    int32_t,
                    typename std::conditional<
                        std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                        half,
                        float
                    >::type
                >::type;
                GlobalTensor<Q> xDstGm;
                GlobalTensor<int32_t> indicesDstGm;
                GlobalTensor<Q> updatesDstGm;
                xDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace));
                indicesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + this->xDim1 * this->xDim0 * sizeof(Q)));
                updatesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ Q*>(this->workspace + this->xDim1 * this->xDim0 * sizeof(Q) +
                                                                     this->indicesDim1 * this->indicesDim0 * sizeof(int32_t)));
                GlobalTensor<T> xSrcGm;
                GlobalTensor<U> indicesSrcGm;
                GlobalTensor<T> updatesSrcGm;
                xSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->x) + i * this->xDim1 * this->xDim0);
                indicesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(this->indices) + i * this->indicesDim1 * this->indicesDim0);
                updatesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->updates) + i * this->updatesDim1 * this->updatesDim0);

                ScatterElementsV2NS::TransposeBatchForward<T, Q> transposeVarBatchForward; // 用于转置var到workspace
                ScatterElementsV2NS::TransposeBatchForward<T, Q> transposeUpdatesBatchForward; // 用于转置updates到workspace
                ScatterElementsV2NS::TransposeBatchForward<U, int32_t> transposeIndicesBatchForward; // 用于转置indices
                ScatterElementsV2NS::TransposeBatchBackward<Q, T> transposeDataBatchBackward; // 用于将var从workspace转置回来
                ScatterElementsV2NS::ScatterElementsTwoDims<Q, int32_t> scatterElementsTwoDims;

                transposeVarBatchForward.Init(xSrcGm, xDstGm, this->allUbLocal);
                transposeVarBatchForward.SetCoreId(&coreId);
                transposeVarBatchForward.SetShape(1, this->xDim0, this->xDim1);
                transposeVarBatchForward.SetCoreNums(this->coreNums);
                transposeVarBatchForward.Process();

                transposeUpdatesBatchForward.Init(updatesSrcGm, updatesDstGm, this->allUbLocal);
                transposeUpdatesBatchForward.SetCoreId(&coreId);
                transposeUpdatesBatchForward.SetShape(1, this->updatesDim0, this->updatesDim1);
                transposeUpdatesBatchForward.SetCoreNums(this->coreNums);
                transposeUpdatesBatchForward.Process();
                
                transposeIndicesBatchForward.Init(indicesSrcGm, indicesDstGm, this->allUbLocal);
                transposeIndicesBatchForward.SetCoreId(&coreId);
                transposeIndicesBatchForward.SetShape(1, this->indicesDim0, this->indicesDim1);
                transposeIndicesBatchForward.SetCoreNums(this->coreNums);
                transposeIndicesBatchForward.Process();

                SyncAll();
                scatterElementsTwoDims.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
                scatterElementsTwoDims.SetMode(this->mode);
                scatterElementsTwoDims.SetUpdatesIsScalar(this->updatesIsScalar);
                scatterElementsTwoDims.SetXInfo(this->xDim1, this->xDim0);
                scatterElementsTwoDims.SetIndicesInfo(this->indicesDim1, this->indicesDim0);
                scatterElementsTwoDims.SetUpdatesInfo(this->updatesDim1, this->updatesDim0);
                scatterElementsTwoDims.SetCoreNums(this->coreNums);
                scatterElementsTwoDims.Process();

                SyncAll();
                coreId = 0;
                transposeDataBatchBackward.Init(xDstGm, xSrcGm, this->allUbLocal);
                transposeDataBatchBackward.SetCoreId(&coreId);
                transposeDataBatchBackward.SetShape(1, this->xDim1, this->xDim0);
                transposeDataBatchBackward.SetCoreNums(this->coreNums);
                transposeDataBatchBackward.Process();
                SyncAll();
            }
        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeOne() {
        // 二维场景，先分块，再转置，再scatter，再转置回来
        auto targetParts = this->indicesDim1 / this->coreNums; // 一份coreNum，可切成多少份
        targetParts = targetParts > 0 ? targetParts : 1;
        targetParts = targetParts > 5 ? 5 : targetParts;
        auto partSize = this->indicesDim1 / targetParts; // 每个part的大小，todo: 分核之后不一定是16
        auto extraSize = this->indicesDim1 % targetParts; // 额外的大小

        // 内存降低不多，但可以使mtebase并行度更高
        partSize = 16 * this->coreNums;
        targetParts = this->indicesDim1 / partSize;
        extraSize = this->indicesDim1 % partSize;
        
        using Q = typename std::conditional<
            std::is_same<T, int32_t>::value,
            int32_t,
            typename std::conditional<
                std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                half,
                float
            >::type
        >::type;
        ScatterElementsV2NS::TransposeTileForward<T, Q> transposeVarTileForward; // 用于转置var到workspace
        ScatterElementsV2NS::TransposeTileForward<T, Q> transposeUpdatesTileForward; // 用于转置updates到workspace
        ScatterElementsV2NS::TransposeTileForward<U, int32_t> transposeIndicesTileForward; // 用于转置indices
        ScatterElementsV2NS::TransposeTileBackward<Q, T> transposeDataTileBackward; // 用于将var从workspace转置回来
        ScatterElementsV2NS::ScatterElementsTwoDims<Q, int32_t> scatterElementsTwoDims;

        uint32_t coreId = 0; // todo: 改成指针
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
            EXECUTE_TRANSPOSE_OPERATION(transposeVarTileForward, this->xGm, xDstGm, this->xDim0, this->xDim1, i * partSize, tileSize);
            
            // 再转置indices
            EXECUTE_TRANSPOSE_OPERATION(transposeIndicesTileForward, this->indicesGm, indicesDstGm, this->indicesDim0, this->indicesDim1, i * partSize, tileSize);
            
            // 最后转置updates
            EXECUTE_TRANSPOSE_OPERATION(transposeUpdatesTileForward, this->updatesGm, updatesDstGm, this->updatesDim0, this->updatesDim1, i * partSize, tileSize);
            
            SyncAll(); // todo: tiling里需要做相应的设置
            
            // 最后scatter
            scatterElementsTwoDims.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
            scatterElementsTwoDims.SetMode(this->mode);
            scatterElementsTwoDims.SetUpdatesIsScalar(this->updatesIsScalar);
            scatterElementsTwoDims.SetXInfo(tileSize, this->xDim0);
            scatterElementsTwoDims.SetIndicesInfo(tileSize, this->indicesDim0);
            scatterElementsTwoDims.SetUpdatesInfo(tileSize, this->updatesDim0);
            scatterElementsTwoDims.SetCoreNums(this->coreNums);
            scatterElementsTwoDims.Process();
            SyncAll();
            
            // 最后转置回来
            coreId = 0;
            EXECUTE_TRANSPOSE_OPERATION(transposeDataTileBackward, xDstGm, this->xGm, tileSize, this->xDim0, i * partSize, this->xDim1);
            SyncAll();
        }

    }

    __aicore__ inline void ProcessLastDim() {
        if constexpr (std::is_same<T, bool>::value || std::is_same<T, float>::value || std::is_same<T, int32_t>::value) {
            ScatterElementsTwoDims<T, U> scatterElementsTwoDims;
            scatterElementsTwoDims.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
            scatterElementsTwoDims.SetMode(this->mode);
            scatterElementsTwoDims.SetUpdatesIsScalar(this->updatesIsScalar);
            scatterElementsTwoDims.SetXInfo(this->xDim0, this->xDim1);
            scatterElementsTwoDims.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
            scatterElementsTwoDims.SetUpdatesInfo(this->updatesDim0, this->updatesDim1);
            scatterElementsTwoDims.SetCoreNums(this->coreNums);
            scatterElementsTwoDims.Process();
        }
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
    uint32_t mode; // 0: scatter, 1: scatter_add
    uint32_t coreNums;
    uint32_t dim; // 1: 中间轴scatter 2: 最后轴scatter
    uint32_t updatesIsScalar;// 0: 非scalar 1: scalar
    LocalTensor<uint8_t> allUbLocal;
};
}
#endif