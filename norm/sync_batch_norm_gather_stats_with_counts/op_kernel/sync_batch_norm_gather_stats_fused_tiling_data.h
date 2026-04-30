/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_DATA_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_DATA_H

struct SyncBatchNormGatherStatsFusedTilingData {
    int64_t nLength;
    int64_t cLength;
    int64_t tileC;
    int64_t cTiles;
    int64_t cTail;
    int64_t cPerCore;
    int64_t cTilesPerCore;
    int64_t cTailCoreTiles;
    int64_t usedCoreNum;
    int64_t basicBlockLoop;
    int64_t mainFoldCount;
    int64_t cacheBufferCount;
    int64_t resultCacheID;
    float momentum;
    float eps;
    int64_t isFP16;
    int64_t isBF16;
    int64_t hasRunningMean;
    int64_t tmpBufSize;
};

#endif