/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_SCATTER_ND_TILING_DEF_H_
#define _TEST_SCATTER_ND_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

static constexpr uint16_t MAX_SHAPE_RANK = 8;
static constexpr uint16_t MAX_RANK_COUNT = 7;

#pragma pack(1)
struct ScatterNdTilingData {
    uint64_t clrBlockNum;
    uint64_t clrBlockTilingSize;
    uint64_t clrTailBlockTilingSize;
    uint64_t blockNum;
    uint32_t rankSize;
    uint64_t blockTilingSize;
    uint64_t tailBlockTilingSize;
    uint32_t ubTilingSize;
    uint64_t sliceSize;
    uint64_t outPutShape[MAX_SHAPE_RANK];
    uint64_t strideList[MAX_RANK_COUNT];
    uint64_t ubSize;
    uint64_t rowsInUb;
    uint64_t perCoreHandleCol;
    uint64_t perCoreHandleIndices;
    uint64_t perCoreHandleOutputRows;
    uint64_t tailCoreHandleOutputRows;
    uint64_t logicCoreNum;
    uint64_t deQuantizeCoreNum;
    uint64_t indicesUbFactor;
    uint64_t indicesLoopSize;
    uint64_t indicesTailUbFactor;
    uint64_t updatesUbFactor;
    uint64_t updatesLoopSize;
    uint64_t updatesTailUbFactor;
    uint64_t tailCoreHandleCol;
    uint64_t tailCoreColsLoopSize;
    uint64_t tailCoreColsTailUbFactor;
    uint64_t tailCoreIndicesLoopSize;
    uint64_t tailCoreIndicesTailUbFactor;
    uint64_t preAxis;
    uint64_t afterAxis;
    uint64_t outputSize;
    uint64_t rankFusedAxis;
    uint64_t rankStrideFusedAxis;
    uint64_t isIdxSplit;
    uint64_t dequantLoopSize;
    uint64_t dequantTailUbFactor;
    uint64_t tailCoreDequantLoopSize;
    uint64_t tailCoreDequantTailUbFactor;
    uint64_t isDeterministic;
    uint64_t isDeterminTemplate;
};
#pragma pack()

inline void InitScatterNdTilingData(uint8_t* tiling, ScatterNdTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ScatterNdTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)          \
    ScatterNdTilingData tiling_data;                      \
    InitScatterNdTilingData(tiling_arg, &tiling_data)

#endif