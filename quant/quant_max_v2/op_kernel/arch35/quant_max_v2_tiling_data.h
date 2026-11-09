/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file quant_max_v2_tiling_data.h
 * @brief QuantMaxV2 TilingData structure definition
 */

#ifndef _QUANT_MAX_V2_TILING_DATA_H_
#define _QUANT_MAX_V2_TILING_DATA_H_
#include <cstdint>

template <uint64_t QuantMode, uint64_t HasGroup>
struct QuantMaxV2TilingData;

template <>
struct QuantMaxV2TilingData<0, 0> {
    int64_t totalCoreNum;
    int64_t actualCoreNum;
    int64_t blockTailCoreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
};

template <>
struct QuantMaxV2TilingData<0, 1> {
    int64_t totalCoreNum;
    int64_t actualCoreNum;
    int64_t blockTailCoreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
    int64_t dim1;
    int64_t numGroups;
};

template <>
struct QuantMaxV2TilingData<1, 0> {
    int64_t totalCoreNum;
    int64_t actualCoreNum;
    int64_t blockTailCoreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
    int64_t dim1;
    int64_t numGroups;
    int64_t hasGroupList;
    float dstTypeMax;
    // Shape-only dynamic per-tensor schedule. Group paths do not consume these.
    int64_t tensorBlockLoopNum;
    int64_t tensorBlockLoopTail;
    int64_t tensorBlockTileCount;
    int64_t tensorTailLoopNum;
    int64_t tensorTailLoopTail;
    int64_t tensorTailTileCount;
    int64_t tensorTailCoreStart;
    int64_t tensorBf16TileMaxBufferSize;
};

template <>
struct QuantMaxV2TilingData<1, 1> {
    int64_t totalCoreNum;
    int64_t actualCoreNum;
    int64_t blockTailCoreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
    int64_t dim1;
    int64_t numGroups;
    float dstTypeMax;
};

using QuantMaxV2StaticTensorTilingData = QuantMaxV2TilingData<0, 0>;
static_assert(sizeof(QuantMaxV2StaticTensorTilingData) == 48, "Unexpected tiling layout");
using QuantMaxV2StaticGroupTilingData = QuantMaxV2TilingData<0, 1>;
static_assert(sizeof(QuantMaxV2StaticGroupTilingData) == 64, "Unexpected tiling layout");
using QuantMaxV2DynamicTensorTilingData = QuantMaxV2TilingData<1, 0>;
static_assert(sizeof(QuantMaxV2DynamicTensorTilingData) == 144, "Unexpected tiling layout");
using QuantMaxV2DynamicGroupTilingData = QuantMaxV2TilingData<1, 1>;
static_assert(sizeof(QuantMaxV2DynamicGroupTilingData) == 72, "Unexpected tiling layout");

#endif // _QUANT_MAX_V2_TILING_DATA_H_
