/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef GATHER_ELEMENTS_TILING_DEF_H
#define GATHER_ELEMENTS_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

struct GatherElementsTilingData {
    int64_t axis;
    int64_t usedCore;
    int64_t perCoreNum;
    int64_t tailCoreNum;
    int64_t xLoadInUbNum;
    int64_t indexLoadInUbNum;
    int64_t xUbFactor;
    int64_t indexUbFactor;
    int64_t xAfterAxis;
    int64_t idxAfterAxis;
    int64_t xStrideArr[8];
    int64_t indexStrideArr[8];
    uint64_t magic[7];
    uint64_t shift[7];
    int64_t indexShape[8];
    int64_t xShape[8];
};

struct GatherElementsNoContiguousTilingData {
    int64_t axis;
    int64_t usedCore;
    int64_t perCoreNum;
    int64_t tailCoreNum;
    int64_t indexShape[8];
    int64_t xShape[8];
    int64_t xStride[8];
    int64_t indexStride[8];
    int64_t yStride[8];
};

inline void InitGatherElementsTilingData(uint8_t* tiling, GatherElementsTilingData* data)
{
    memcpy(data, tiling, sizeof(GatherElementsTilingData));
}

inline void InitGatherElementsNoContiguousTilingData(uint8_t* tiling, GatherElementsNoContiguousTilingData* data)
{
    memcpy(data, tiling, sizeof(GatherElementsNoContiguousTilingData));
}

#define GET_GATHER_TILING_DATA(tiling_data, tiling_arg) \
    GatherElementsTilingData tiling_data; \
    InitGatherElementsTilingData(tiling_arg, &tiling_data)

#define GET_GATHER_NC_TILING_DATA(tiling_data, tiling_arg) \
    GatherElementsNoContiguousTilingData tiling_data; \
    InitGatherElementsNoContiguousTilingData(tiling_arg, &tiling_data)

#endif // GATHER_ELEMENTS_TILING_DEF_H