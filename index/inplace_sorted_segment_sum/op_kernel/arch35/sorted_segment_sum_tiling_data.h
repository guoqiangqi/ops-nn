/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_TILING_DATA_H
#define SORTED_SEGMENT_SUM_TILING_DATA_H

#include <cstdint>

inline constexpr int32_t SORTED_FP32_MAX_GROUPS_PER_TILE = 4;
inline constexpr int32_t SORTED_SEGMENT_SUM_THREADS = 256;
inline constexpr int32_t SORTED_SEGMENT_SUM_TILE_COLUMNS = 256;
inline constexpr int32_t SORTED_SEGMENT_SUM_MIN_SIMD_WIDTH = 16;
inline constexpr int32_t SORTED_SEGMENT_SUM_LOW_PRECISION_DMA_COLUMNS = 32 / 2;
inline constexpr int32_t SORTED_SEGMENT_SUM_DMA_COLUMNS = 32 / sizeof(float);
inline constexpr int32_t SORTED_SEGMENT_SUM_REGISTER_COLUMNS = 256 / sizeof(float);

struct SortedSegmentSumTilingData {
    int64_t indicesCount;
    int64_t varDimNum;
    int64_t innerSize;
    int64_t outputElements;
    int64_t outputRows;
    int64_t outerCount;
    int64_t taskCount;
    int64_t columnTiles;
    int32_t usedCoreNum;
    int32_t groupsPerTile;
    int32_t uniformGroupRows;
    int32_t rowsPerTask;
    int32_t lowPrecisionTile;
};

#endif
