/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gather_v2_tiling_def.h
 * \brief
 */
#ifndef GATHER_V2_TILING_DEF_H
#define GATHER_V2_TILING_DEF_H

#include <cstdint>

struct GatherV2TilingData {
    int64_t needCoreNum;
    int64_t threadNum;
    int64_t batchSize;
    int64_t outerSize;
    int64_t gatherDimSize;
    int64_t gatherSize;
    int64_t innerSize;
    int64_t xSize;
    int64_t indicesSize;
    int64_t ySize;
    int64_t perCoreElements;
    int64_t lastCoreElements;
    int64_t negativeIndexSupport;
    int64_t supportOutOfBoundIndex;
    int64_t maxElement;
    int64_t indiceUbSize;
    int64_t dtypeSize;
};

struct GatherV2LastTilingData {
    int16_t needCoreNum;
    int16_t indicesNum;
    int16_t splitIndices;
    int16_t inputNum;
    int16_t splitMode;
    int16_t coreInCols;
    int32_t inputUbSize;
    int32_t outUbSize;
    int32_t indiceUbSize;
    int32_t indiceCastUbSize;
    int32_t ubCols;
    int32_t ubRows;
    int32_t gatherDimSize;
    int64_t gatherSize;
    int64_t blockFactor;
    int64_t tailBlockFactor;
    int64_t gFactor;
};

struct GatherV2GaAllLoadTilingData {
    int64_t gSize;
    int64_t aSize;
    int64_t aSizeAligned;
    int64_t indicesSize;
    int64_t usedCoreNum;
    int64_t indicesOuter;
    int64_t normalCoreIndicesNum;
    int64_t tailCoreIndicesNum;
    int64_t pOuter;
    int64_t normalCoreGaNum;
    int64_t tailCoreGaNum;
    int64_t xBufferSize;
    int64_t indicesBufferSize;
    int64_t yBufferSize;
};

struct GatherV2TilingDataSimdTwoDim {
    int16_t needCoreNum;
    int16_t negativeIndexSupport;
    int32_t indiceFactor;
    int32_t dtypeSize;
    int64_t gatherDimSize;
    int64_t gatherSize;
    int64_t innerSize;
    int64_t blockFactor;
    int64_t tailBlockFactor;
    int64_t maxElement;
};

struct GatherV2TilingDataSimtTwoDim {
    int16_t needCoreNum;
    int16_t negativeIndexSupport;
    int32_t threadNum;
    int64_t gatherDimSize;
    int64_t innerSize;
    int64_t perCoreElements;
    int64_t lastCoreElements;
};

struct GatherV2TilingDataEmptyInput {
    int64_t needCoreNum;
    int64_t perCoreElements;
    int64_t lastCoreElements;
};

#endif  // GATHER_V2_TILING_DEF_H