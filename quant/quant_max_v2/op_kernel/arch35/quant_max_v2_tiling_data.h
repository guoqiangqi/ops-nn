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

class QuantMaxV2TilingData {
public:
    int64_t totalCoreNum;
    int64_t actualCoreNum;
    int64_t blockTailCoreNum;
    int64_t blockFactor;
    int64_t blockTailFactor;
    int64_t ubFactor;
    int64_t dim1;
    int64_t numGroups;
    // Group presence is a template argument. Reuse its former eight bytes
    // for exact integer division reciprocals without increasing tiling size.
    uint32_t coreDivReciprocal;
    uint32_t tileDivReciprocal;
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

static_assert(sizeof(QuantMaxV2TilingData) == 144, "Keep the original tiling transfer size");

#endif // _QUANT_MAX_V2_TILING_DATA_H_
