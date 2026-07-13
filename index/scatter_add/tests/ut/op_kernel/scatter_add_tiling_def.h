/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_SCATTER_ADD_TILING_DEF_H_
#define _TEST_SCATTER_ADD_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct ScatterAddTilingData {
    uint64_t varShape[2];
    uint64_t blockFactor;
    uint64_t tailBlockFactor;
    uint64_t ubFactor;
    uint64_t tailUbFactor;
    uint64_t tailCoreTailUbFactor;
    uint64_t indicesSize;

    uint64_t indicesUbFactor;
    uint64_t indicesLoopSize;
    uint64_t indicesTailUbFactor;
    uint64_t tailCoreIndicesLoopSize;
    uint64_t tailCoreIndicesTailUbFactor;
    uint64_t updatesUbFactor;
    uint64_t updatesLoopSize;
    uint64_t updatesTailUbFactor;
    uint64_t copyCoreNum;
    uint64_t perCoreHandleVar;
    uint64_t atomicAddCoreNum;
    uint64_t perCoreHandleIndices;
    uint64_t postAxisSize;

    uint64_t perCoreHandleCol;
    uint64_t logicCoreNum;
    uint64_t isDeterministic;
    uint64_t tailCoreHandleCol;
    uint64_t tailCoreColsLoopSize;
    uint64_t tailCoreColsTailUbFactor;
    uint64_t perCoreHandleRows;
    uint64_t tailCoreHandleRows;
    uint64_t rowsInUb;
    uint64_t deQuantizeCoreNum;
    uint64_t isDeterminTemplate;
    uint64_t dequantizeBranch;

    uint64_t normBlockIndices;
    uint64_t indicesFactor;
    uint64_t normBlockLoop;
    uint64_t tailBlockLoop;
    uint64_t normBlockTail;
    uint64_t tailBlockTail;
    uint64_t sortCoreNum;

    uint64_t rowTileNum;
    uint64_t colTileNum;
    uint64_t normBlockRow;
    uint64_t tailBlockRow;
    uint64_t normBlockCol;
    uint64_t tailBlockCol;
    uint64_t ubFactorRow;
    uint64_t ubFactorCol;
    uint64_t indicesCastMode;
};
#pragma pack()

inline void InitScatterAddTilingData(uint8_t* tiling, ScatterAddTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ScatterAddTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)          \
    ScatterAddTilingData tiling_data;                     \
    InitScatterAddTilingData(tiling_arg, &tiling_data)

#endif