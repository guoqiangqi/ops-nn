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
#include "transpose_batch_backward.h"
#include "transpose_batch_forward.h"
#include "init_gather_offset.h"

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
            // 调试代码
            // using V = typename std::conditional<
            //         std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
            //         half,
            //         T
            //         >::type;
            // ScatterElementsV2NS::TransposeTileForward<T, V, T> transposeVarTileForward;
            // if (this->xDim0 <= 128) {
            //     this->InitGatherIndices<V>(this->xDim0, 0);
            // }
            // uint32_t coreId = 0;
            // transposeVarTileForward.SetCoreId(&coreId);
            // transposeVarTileForward.Init(this->xGm, this->updatesGm, this->allUbLocal);
            // transposeVarTileForward.SetShape(this->xDim0, this->xDim1, 0, this->xDim1);
            // transposeVarTileForward.SetCoreNums(this->coreNums);
            // transposeVarTileForward.SetGatherIndicesId(0);
            // transposeVarTileForward.Process();

            // if (GetBlockIdx() == 0) {
            //     auto srcLocal = this->allUbLocal.template ReinterpretCast<float>(); // 32(10), 32(10)
            //     auto dstLocal = this->allUbLocal[32 * 32 * 4].template ReinterpretCast<float>();
            //     CreateVecIndex(srcLocal, (float)0, 32 * 32);
            //     PIPE_V_S();
            //     for (uint32_t i = 0; i < 32 ; i++) {
            //         for (uint32_t j = 0; j < 32; j++) {
            //             PRINTF("%f ", srcLocal.GetValue(i * 32 + j));
            //         }
            //         PRINTF("\n");
            //     }
            //     PRINTF("==================================================\n");
            //     DataCopyParams copyParams{
            //         1,
            //         static_cast<uint16_t>(10 * 32 * 4 / 32),
            //         (32 - 10) * 32 * 4 / 32,
            //         0
            //     };
            //     DataCopy(dstLocal, srcLocal, copyParams);
            //     PIPE_V_S();
            //     for (uint32_t i = 0; i < 32 ; i++) {
            //         for (uint32_t j = 0; j < 32; j++) {
            //             PRINTF("%f ", dstLocal.GetValue(i * 32 + j));
            //         }
            //         PRINTF("\n");
            //     }
            //     PRINTF("==================================================\n");
            // }


        } else {
            this->ProcessMiddleDimBatchSizeMore();
            // 调试代码
            // using V = typename std::conditional<
            //       std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
            //       half,
            //       T
            //       >::type;
            // uint32_t coreId = 0;
            // AscendC::PRINTF("batchSize: %u, xDim0: %u, xDim1: %u\n", this->batchSize, this->xDim0, this->xDim1);
            
            // ScatterElementsV2NS::TransposeBatchForward<T, V, T> transposeVarBatchForward;
            // transposeVarBatchForward.Init(this->xGm, this->updatesGm, this->allUbLocal);
            // transposeVarBatchForward.SetCoreId(&coreId);
            // transposeVarBatchForward.SetShape(this->batchSize, this->xDim0, this->xDim1);
            // transposeVarBatchForward.SetCoreNums(this->coreNums);
            // transposeVarBatchForward.Process();
            // SyncAll();
            // ScatterElementsV2NS::TransposeBatchBackward<T, V, T> transposeDataBatchBackward;
            // transposeDataBatchBackward.Init(this->updatesGm, this->xGm, this->allUbLocal);
            // transposeDataBatchBackward.SetCoreId(&coreId);
            // transposeDataBatchBackward.SetShape(this->batchSize, this->xDim1, this->xDim0);
            // transposeDataBatchBackward.SetCoreNums(this->coreNums);
            // transposeDataBatchBackward.Process();
        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeMore() {
        int32_t targetParts = this->batchSize;
        uint32_t partSize = this->batchSize / targetParts;
        uint32_t extraBatch = this->batchSize % targetParts;

        using V = typename std::conditional<
                  std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                  half,
                  T
                  >::type;
        GlobalTensor<T> xDstGm;
        GlobalTensor<int32_t> indicesDstGm;
        GlobalTensor<T> updatesDstGm;
        xDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->workspace));
        indicesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + partSize * this->xDim1 * this->xDim0 * sizeof(T)));
        updatesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->workspace + partSize * (this->xDim1 * this->xDim0 * sizeof(T) +
                                                                this->indicesDim1 * this->indicesDim0 * sizeof(int32_t))));

        ScatterElementsV2NS::TransposeBatchForward<T, V, T> transposeVarBatchForward;
        ScatterElementsV2NS::TransposeBatchForward<T, V, T> transposeUpdatesBatchForward;
        ScatterElementsV2NS::TransposeBatchForward<U, int32_t, int32_t> transposeIndicesBatchForward;
        ScatterElementsV2NS::TransposeBatchBackward<T, V, T> transposeDataBatchBackward;
        ScatterElementsV2NS::ScatterElements<T, int32_t, MODE, IsScalar> scatterElements;

        GlobalTensor<T> xSrcGm;
        GlobalTensor<U> indicesSrcGm;
        GlobalTensor<T> updatesSrcGm;
        
        for (uint32_t i = 0; i <= targetParts; i++) {
            if (i == targetParts && extraBatch == 0) {
                break;
            }
            uint32_t tileBatchSize = (i == targetParts ? extraBatch : partSize);
            uint32_t tileStart = i * partSize;

            uint32_t coreId = 0;
            xSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->x) + tileStart * this->xDim1 * this->xDim0);
            indicesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(this->indices) + tileStart * this->indicesDim1 * this->indicesDim0);
            updatesSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->updates) + tileStart * this->updatesDim1 * this->updatesDim0);
            
            transposeVarBatchForward.Init(xSrcGm, xDstGm, this->allUbLocal);
            transposeVarBatchForward.SetCoreId(&coreId);
            transposeVarBatchForward.SetShape(tileBatchSize, this->xDim0, this->xDim1);
            transposeVarBatchForward.SetCoreNums(this->coreNums);
            transposeVarBatchForward.Process();
            
            if constexpr (!IsScalar) {
                transposeUpdatesBatchForward.Init(updatesSrcGm, updatesDstGm, this->allUbLocal);
                transposeUpdatesBatchForward.SetCoreId(&coreId);
                transposeUpdatesBatchForward.SetShape(tileBatchSize, this->updatesDim0, this->updatesDim1);
                transposeUpdatesBatchForward.SetCoreNums(this->coreNums);
                transposeUpdatesBatchForward.Process();
            } else {
                updatesDstGm = this->updatesGm;
            }
            transposeIndicesBatchForward.Init(indicesSrcGm, indicesDstGm, this->allUbLocal);
            transposeIndicesBatchForward.SetCoreId(&coreId);
            transposeIndicesBatchForward.SetShape(tileBatchSize, this->indicesDim0, this->indicesDim1);
            transposeIndicesBatchForward.SetCoreNums(this->coreNums);
            transposeIndicesBatchForward.Process();
            SyncAll();
            scatterElements.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
            scatterElements.SetXInfo(this->xDim1, this->xDim0);
            scatterElements.SetIndicesInfo(this->indicesDim1, this->indicesDim0);
            scatterElements.SetUpdatesInfo(this->updatesDim1, this->updatesDim0);
            scatterElements.SetCoreNums(this->coreNums);
            scatterElements.Process();
            SyncAll();
            coreId = 0;
            transposeDataBatchBackward.Init(xDstGm, xSrcGm, this->allUbLocal);
            transposeDataBatchBackward.SetCoreId(&coreId);
            transposeDataBatchBackward.SetShape(tileBatchSize, this->xDim1, this->xDim0);
            transposeDataBatchBackward.SetCoreNums(this->coreNums);
            transposeDataBatchBackward.Process();
            SyncAll();
        }
    }

    __aicore__ inline void ProcessMiddleDimBatchSizeOne() {
        // 二维场景，先分块，再转置，再scatter，再转置回来
        auto targetParts = this->indicesDim1 / this->coreNums;
        targetParts = targetParts > 0 ? targetParts : 1;
        targetParts = targetParts > 5 ? 5 : targetParts; // 限制使用20%额外内存，特别多的时候再放开。
        auto partSize = this->indicesDim1 / targetParts; // 每个part的大小
        auto extraSize = this->indicesDim1 % targetParts; // 额外的大小

        using V = typename std::conditional<
                  std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value || std::is_same<T, bool>::value,
                  half,
                  T
                  >::type;
        ScatterElementsV2NS::TransposeTileForward<T, V, T> transposeVarTileForward;
        ScatterElementsV2NS::TransposeTileForward<T, V, T> transposeUpdatesTileForward;
        ScatterElementsV2NS::TransposeTileForward<U, int32_t, int32_t> transposeIndicesTileForward;
        ScatterElementsV2NS::TransposeTileBackward<T, V, T> transposeDataTileBackward;
        ScatterElementsV2NS::ScatterElements<T, int32_t, MODE, IsScalar> scatterElements;

        // if (this->xDim0 <= 128) {
        //     PRINTF("xDim0 <= 128 \n");
        //     InitGatherOffset<V> initGatherOffset;
        //     uint32_t weight = this->xDim0;
        //     uint32_t weightAlign = (weight + 31) / 32 * 32;
        //     GlobalTensor<int32_t> offsetGmTensor;
        //     uint32_t offsetGmStart = 0;
        //     offsetGmStart += partSize * this->xDim0 * sizeof(T);
        //     offsetGmStart += partSize * this->indicesDim0 * sizeof(int32_t);
        //     if constexpr (!IsScalar) {
        //         offsetGmStart += partSize * this->updatesDim0 * sizeof(T);
        //     }
        //     offsetGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + offsetGmStart));
        //     initGatherOffset.Init(offsetGmTensor, this->allUbLocal, weight, weightAlign);
        //     initGatherOffset.SetCoreNums(this->coreNums);
        //     initGatherOffset.ProcessUnPad();
        // }
        // if (this->indicesDim0 <= 128) {
        //     PRINTF("indicesDim0 <= 128 \n");
        //     InitGatherOffset<int32_t> initGatherOffset;
        //     uint32_t weight = this->indicesDim0;
        //     uint32_t weightAlign = (weight + 31) / 32 * 32;
        //     GlobalTensor<int32_t> offsetGmTensor;
        //     uint32_t offsetGmStart = 0;
        //     offsetGmStart += partSize * this->xDim0 * sizeof(T);
        //     offsetGmStart += partSize * this->indicesDim0 * sizeof(int32_t);
        //     if constexpr (!IsScalar) {
        //         offsetGmStart += partSize * this->updatesDim0 * sizeof(T);
        //     }
        //     offsetGmStart += 32 * 128 * sizeof(uint32_t);
        //     offsetGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + offsetGmStart));
        //     initGatherOffset.Init(offsetGmTensor, this->allUbLocal, weight, weightAlign);
        //     initGatherOffset.SetCoreNums(this->coreNums);
        //     initGatherOffset.ProcessUnPad();
        // }
        if constexpr (!IsScalar) {
            if (this->updatesDim0 <= 128) {
                PRINTF("updatesDim0 <= 128 \n");
                InitGatherOffset<V> initGatherOffset;
                uint32_t weight = this->updatesDim0;
                uint32_t weightAlign = (weight + 31) / 32 * 32;
                GlobalTensor<int32_t> offsetGmTensor;
                uint32_t offsetGmStart = 0;
                offsetGmStart += partSize * this->xDim0 * sizeof(T);
                offsetGmStart += partSize * this->indicesDim0 * sizeof(int32_t);
                if constexpr (!IsScalar) {
                    offsetGmStart += partSize * this->updatesDim0 * sizeof(T);
                }
                offsetGmStart += 32 * 128 * sizeof(uint32_t) * 2;
                offsetGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + offsetGmStart));
                initGatherOffset.Init(offsetGmTensor, this->allUbLocal, weight, weightAlign);
                initGatherOffset.SetCoreNums(this->coreNums);
                initGatherOffset.ProcessUnPad();
            }
        }
        SyncAll();
        if (GetBlockIdx() == 0) {
            PRINTF("================================================================================ \n");
            GlobalTensor<int32_t> offsetGmTensor;
            uint32_t offsetGmStart = 0;
            offsetGmStart += partSize * this->xDim0 * sizeof(T);
            offsetGmStart += partSize * this->indicesDim0 * sizeof(int32_t);
            if constexpr (!IsScalar) {
                offsetGmStart += partSize * this->updatesDim0 * sizeof(T);
            }
            for (uint32_t i = 0; i < 3; i++) {
                offsetGmStart += 32 * 128 * sizeof(uint32_t) * i;
                PRINTF("i: %u \n", i);
                offsetGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + offsetGmStart));
                for (uint32_t j = 0; j < 32; j++) {
                    for (uint32_t k = 0; k < 10; k++) {
                        PRINTF("%u ", offsetGmTensor.GetValue(j * 10 + k));
                    }
                    PRINTF("\n");
                }
            }
            
            PRINTF("================================================================================ \n");
        }


        // for (uint32_t i = 0; i <= targetParts; i++) {
        //     if (i == targetParts && extraSize == 0) {
        //         break;
        //     }
        //     auto tileSize = (i == targetParts) ? extraSize : partSize;
        //     GlobalTensor<T> xDstGm;
        //     GlobalTensor<int32_t> indicesDstGm;
        //     GlobalTensor<T> updatesDstGm;
        //     xDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->workspace));
        //     indicesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace + partSize * this->xDim0 * sizeof(T)));
        //     updatesDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(this->workspace + partSize * this->xDim0 * sizeof(T) +
        //                                                              partSize * this->indicesDim0 * sizeof(int32_t)));
        //     uint32_t coreId = 0;
        //     // 转置var
        //     transposeVarTileForward.SetCoreId(&coreId);
        //     transposeVarTileForward.Init(this->xGm, xDstGm, this->allUbLocal);
        //     transposeVarTileForward.SetShape(this->xDim0, this->xDim1, i * partSize, tileSize);
        //     transposeVarTileForward.SetCoreNums(this->coreNums);
        //     if (this->xDim0 <= 128) {
        //         transposeVarTileForward.SetGatherIndicesId(0);
        //     }
        //     transposeVarTileForward.Process();
        //     // 转置indices
        //     transposeIndicesTileForward.SetCoreId(&coreId);
        //     transposeIndicesTileForward.Init(this->indicesGm, indicesDstGm, this->allUbLocal);
        //     transposeIndicesTileForward.SetShape(this->indicesDim0, this->indicesDim1, i * partSize, tileSize);
        //     transposeIndicesTileForward.SetCoreNums(this->coreNums);
        //     if (this->indicesDim0 <= 128) {
        //         transposeIndicesTileForward.SetGatherIndicesId(1);
        //     }
        //     transposeIndicesTileForward.Process();

        //     // 转置updates
        //     if constexpr (!IsScalar) {
        //         transposeUpdatesTileForward.SetCoreId(&coreId);
        //         transposeUpdatesTileForward.Init(this->updatesGm, updatesDstGm, this->allUbLocal);
        //         transposeUpdatesTileForward.SetShape(this->updatesDim0, this->updatesDim1, i * partSize, tileSize); // 按索引
        //         transposeUpdatesTileForward.SetCoreNums(this->coreNums);
        //         if (this->updatesDim0 <= 128) {
        //             transposeUpdatesTileForward.SetGatherIndicesId(2);
        //         }
        //         transposeUpdatesTileForward.Process();
        //     } else {
        //         updatesDstGm = this->updatesGm;
        //     }
        //     SyncAll();
            
        //     // 执行scatter
        //     scatterElements.Init(xDstGm, indicesDstGm, updatesDstGm, this->allUbLocal);
        //     scatterElements.SetXInfo(tileSize, this->xDim0);
        //     scatterElements.SetIndicesInfo(tileSize, this->indicesDim0);
        //     scatterElements.SetUpdatesInfo(tileSize, this->updatesDim0);
        //     scatterElements.SetCoreNums(this->coreNums);
        //     scatterElements.Process();
        //     SyncAll();
            
        //     // 转置回来
        //     coreId = 0;
        //     transposeDataTileBackward.SetCoreId(&coreId);
        //     transposeDataTileBackward.Init(xDstGm, this->xGm, this->allUbLocal);
        //     transposeDataTileBackward.SetShape(tileSize, this->xDim0, i * partSize, this->xDim1);
        //     transposeDataTileBackward.SetCoreNums(this->coreNums);
        //     transposeDataTileBackward.SetGatherIndicesId(-1);
        //     transposeDataTileBackward.Process();
        //     SyncAll();
        // }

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

    template <typename M>
    __aicore__ inline void InitGatherIndices(uint32_t rows, uint32_t ID) {
        // gather 32 * tileSize
        uint32_t tileSize = (rows + 32 - 1) / 32 * 32;
        int32_t blockNums = 32;
        auto  gatherLocalStart = CACHE_CAPACITY * sizeof(int32_t) * 2 + blockNums * BASE_TILE_SIZE * ID * sizeof(uint32_t);
        auto gatherIndicesNums = tileSize * blockNums;
        auto baseInitStart = (blockNums - 1) * tileSize;

        LocalTensor<uint32_t> gatherIndicesLocal = this->allUbLocal[gatherLocalStart].template ReinterpretCast<uint32_t>();
        auto gatherIndices = gatherIndicesLocal.template ReinterpretCast<int32_t>();
        CreateVecIndex(gatherIndices, 0, gatherIndicesNums);
        PipeBarrier<PIPE_V>();
        Muls(gatherIndices, gatherIndices, (int32_t)(sizeof(M)), gatherIndicesNums);

        auto dataLocal = this->allUbLocal.template ReinterpretCast<float>();
        Duplicate(dataLocal, (float)0, blockNums * tileSize);
        PIPE_V_S();
        CreateVecIndex(dataLocal[baseInitStart], (float)(-127), rows);
        PipeBarrier<PIPE_V>();
        Muls(dataLocal[baseInitStart], dataLocal[baseInitStart], (float)(-1), rows);
        PipeBarrier<PIPE_V>();
        for (int32_t i = 0; i < (blockNums - 1); i++) {
            Adds(dataLocal[i * tileSize], dataLocal[baseInitStart], static_cast<float>(((blockNums - 1) - i) * 128), rows);
            PipeBarrier<PIPE_V>();
        }
        PIPE_V_S();
        auto sortDstLocal = this->allUbLocal[gatherIndicesNums * sizeof(float)].template ReinterpretCast<float>();
        auto sortTempLocal = this->allUbLocal[gatherIndicesNums * sizeof(float) * 3].template ReinterpretCast<float>();
        uint32_t repeatTimes = gatherIndicesNums / 32;
        Sort<float, true>(sortDstLocal, dataLocal, gatherIndicesLocal, sortTempLocal, static_cast<int32_t>(repeatTimes));
        PIPE_V_S();
        Extract(dataLocal, gatherIndicesLocal, sortDstLocal, static_cast<int32_t>(repeatTimes));
        PIPE_V_S();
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