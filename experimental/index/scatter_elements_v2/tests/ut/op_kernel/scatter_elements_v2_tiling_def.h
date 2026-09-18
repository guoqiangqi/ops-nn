/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ELEMENTS_V2_TILING_DEF_H
#define SCATTER_ELEMENTS_V2_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

struct ScatterElementsV2TilingData {
    uint64_t usedCoreNum;
    uint64_t eachNum;
    uint64_t extraTaskCore;
    uint64_t eachPiece;
    uint64_t inputOnePiece;
    uint64_t inputCount;
    uint64_t indicesCount;
    uint64_t updatesCount;
    uint64_t inputOneTime;
    uint64_t indicesOneTime;
    uint64_t updatesOneTime;
    uint64_t inputEach;
    uint64_t indicesEach;
    uint64_t inputLast;
    uint64_t indicesLast;
    uint64_t inputLoop;
    uint64_t indicesLoop;
    uint64_t inputAlign;
    uint64_t indicesAlign;
    uint64_t updatesAlign;
    uint64_t lastIndicesLoop;
    uint64_t lastIndicesEach;
    uint64_t lastIndicesLast;
    uint64_t oneTime;
    uint64_t lastOneTime;
    uint64_t modeFlag;
    uint64_t includeSelf;
    uint64_t mode;
    uint64_t M;
    uint64_t varN;
    uint64_t indicesN;
    uint64_t updatesN;
    uint64_t frontCoreNum;
    uint64_t tailCoreNum;
    uint64_t frontCoreData;
    uint64_t tailCoreData;
    uint64_t computeMode;
    uint64_t MLeft;
    int32_t coreNums;
    uint8_t xDim0PH[4];
    uint64_t xDim0;
    uint64_t xDim1;
    uint64_t indicesDim0;
    uint64_t indicesDim1;
    uint64_t updatesDim0;
    uint64_t updatesDim1;
    uint64_t batchSize;
    uint64_t realDim;
    uint64_t bktMode;
    uint64_t bktRows;
    uint64_t bktVarN;
    uint64_t bktIndicesN;
    uint64_t bktTileLen;
    uint64_t bktNumTiles;
    uint64_t bktShift;
    uint64_t bktFifoDepth;
    uint64_t bktStride;
    uint64_t bktRowsPerCore;
    uint64_t bktFrontCore;
};

#define GET_TILING_DATA(tilingData, tilingPointer)                                                                     \
    ScatterElementsV2TilingData tilingData;                                                                            \
    __ubuf__ ScatterElementsV2TilingData* tilingDataPointer = reinterpret_cast<__ubuf__ ScatterElementsV2TilingData*>( \
        (__ubuf__ uint8_t*)(tilingPointer));                                                                           \
    (tilingData).usedCoreNum = tilingDataPointer->usedCoreNum;                                                         \
    (tilingData).eachNum = tilingDataPointer->eachNum;                                                                 \
    (tilingData).extraTaskCore = tilingDataPointer->extraTaskCore;                                                     \
    (tilingData).eachPiece = tilingDataPointer->eachPiece;                                                             \
    (tilingData).inputOnePiece = tilingDataPointer->inputOnePiece;                                                     \
    (tilingData).inputCount = tilingDataPointer->inputCount;                                                           \
    (tilingData).indicesCount = tilingDataPointer->indicesCount;                                                       \
    (tilingData).updatesCount = tilingDataPointer->updatesCount;                                                       \
    (tilingData).inputOneTime = tilingDataPointer->inputOneTime;                                                       \
    (tilingData).indicesOneTime = tilingDataPointer->indicesOneTime;                                                   \
    (tilingData).updatesOneTime = tilingDataPointer->updatesOneTime;                                                   \
    (tilingData).inputEach = tilingDataPointer->inputEach;                                                             \
    (tilingData).indicesEach = tilingDataPointer->indicesEach;                                                         \
    (tilingData).inputLast = tilingDataPointer->inputLast;                                                             \
    (tilingData).indicesLast = tilingDataPointer->indicesLast;                                                         \
    (tilingData).inputLoop = tilingDataPointer->inputLoop;                                                             \
    (tilingData).indicesLoop = tilingDataPointer->indicesLoop;                                                         \
    (tilingData).inputAlign = tilingDataPointer->inputAlign;                                                           \
    (tilingData).indicesAlign = tilingDataPointer->indicesAlign;                                                       \
    (tilingData).updatesAlign = tilingDataPointer->updatesAlign;                                                       \
    (tilingData).lastIndicesLoop = tilingDataPointer->lastIndicesLoop;                                                 \
    (tilingData).lastIndicesEach = tilingDataPointer->lastIndicesEach;                                                 \
    (tilingData).lastIndicesLast = tilingDataPointer->lastIndicesLast;                                                 \
    (tilingData).oneTime = tilingDataPointer->oneTime;                                                                 \
    (tilingData).lastOneTime = tilingDataPointer->lastOneTime;                                                         \
    (tilingData).modeFlag = tilingDataPointer->modeFlag;                                                               \
    (tilingData).includeSelf = tilingDataPointer->includeSelf;                                                         \
    (tilingData).mode = tilingDataPointer->mode;                                                                       \
    (tilingData).M = tilingDataPointer->M;                                                                             \
    (tilingData).varN = tilingDataPointer->varN;                                                                       \
    (tilingData).indicesN = tilingDataPointer->indicesN;                                                               \
    (tilingData).updatesN = tilingDataPointer->updatesN;                                                               \
    (tilingData).frontCoreNum = tilingDataPointer->frontCoreNum;                                                       \
    (tilingData).tailCoreNum = tilingDataPointer->tailCoreNum;                                                         \
    (tilingData).frontCoreData = tilingDataPointer->frontCoreData;                                                     \
    (tilingData).tailCoreData = tilingDataPointer->tailCoreData;                                                       \
    (tilingData).computeMode = tilingDataPointer->computeMode;                                                         \
    (tilingData).MLeft = tilingDataPointer->MLeft;                                                                     \
    (tilingData).coreNums = tilingDataPointer->coreNums;                                                               \
    (tilingData).xDim0 = tilingDataPointer->xDim0;                                                                     \
    (tilingData).xDim1 = tilingDataPointer->xDim1;                                                                     \
    (tilingData).indicesDim0 = tilingDataPointer->indicesDim0;                                                         \
    (tilingData).indicesDim1 = tilingDataPointer->indicesDim1;                                                         \
    (tilingData).updatesDim0 = tilingDataPointer->updatesDim0;                                                         \
    (tilingData).updatesDim1 = tilingDataPointer->updatesDim1;                                                         \
    (tilingData).batchSize = tilingDataPointer->batchSize;                                                             \
    (tilingData).realDim = tilingDataPointer->realDim;                                                                 \
    (tilingData).bktMode = tilingDataPointer->bktMode;                                                                 \
    (tilingData).bktRows = tilingDataPointer->bktRows;                                                                 \
    (tilingData).bktVarN = tilingDataPointer->bktVarN;                                                                 \
    (tilingData).bktIndicesN = tilingDataPointer->bktIndicesN;                                                         \
    (tilingData).bktTileLen = tilingDataPointer->bktTileLen;                                                           \
    (tilingData).bktNumTiles = tilingDataPointer->bktNumTiles;                                                         \
    (tilingData).bktShift = tilingDataPointer->bktShift;                                                               \
    (tilingData).bktFifoDepth = tilingDataPointer->bktFifoDepth;                                                       \
    (tilingData).bktStride = tilingDataPointer->bktStride;                                                             \
    (tilingData).bktRowsPerCore = tilingDataPointer->bktRowsPerCore;                                                   \
    (tilingData).bktFrontCore = tilingDataPointer->bktFrontCore;

#endif // SCATTER_ELEMENTS_V2_TILING_DEF_H
