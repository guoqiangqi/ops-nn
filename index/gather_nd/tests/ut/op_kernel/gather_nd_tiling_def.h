/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef GATHER_ND_TILING_DEF_H
#define GATHER_ND_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

struct GatherNdTilingData {
    uint64_t xShape[8];
    uint64_t strideShape[8];
    uint64_t indicesShape[2];
    uint64_t xUbSize;
    uint64_t indicesUbSize;
    uint64_t gatherSize;
    uint64_t indicesNum;
    uint64_t outputSize;
    uint64_t blockFactor;
    uint64_t tailBlockFactor;
    uint64_t ubFactor;
    uint64_t rank;
    uint64_t blockNum;
    uint64_t normalCoreIndicesNum;
    uint64_t tailCoreIndicesNum;
    uint64_t singleUbProNum;
    uint64_t negativeIndexSupport;
    uint64_t supportOutOfBoundIndex;
    int64_t maxElement;
    int64_t dtypeSize;
    int64_t needCoreNum;
};

struct GatherNdGaAllLoadTilingData {
    uint64_t xShape[8];
    int64_t rank;
    int64_t gSize;
    int64_t aSize;
    int64_t aSizeAligned;
    int64_t indicesSize;
    int64_t usedCoreNum;
    int64_t indicesOuter;
    int64_t normalCoreIndicesNum;
    int64_t tailCoreIndicesNum;
    int64_t xBufferSize;
    int64_t indicesBufferSize;
    int64_t yBufferSize;
};

#endif // GATHER_ND_TILING_DEF_H