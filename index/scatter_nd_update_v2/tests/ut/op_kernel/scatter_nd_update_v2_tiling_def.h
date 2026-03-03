/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ND_UPDATE_V2_TILING_DEF_H
#define SCATTER_ND_UPDATE_V2_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#define __aicore__
constexpr uint64_t MAX_DIM_NUM = 8;

struct ScatterNdUpdateV2ScatterTilingData {
    uint64_t scatterLength;
    uint64_t tailRow;
    uint64_t frontRow;
    uint64_t frontNum;
    uint64_t tailNum;
    uint64_t ubLengthForUpdates;
    uint64_t scatterAlignLength;
    uint64_t formDim;
    uint64_t copyRow;
    uint64_t scatterTileNum;
    uint64_t scatterTileLength;
    uint64_t scatterTileTail;
    uint64_t scatterTileAlignLength;
};

struct ScatterNdUpdateV2LinearIndexTilingData {
    uint64_t coreNum;
    uint64_t ubSize;
    uint64_t indexDim;
    uint64_t blockLength;
    uint64_t blockNum;
    uint64_t blockRemainLength;
    uint64_t tailBlockNum;
    uint64_t frontBlockNum;
    uint64_t frontCoreNum;
    uint64_t tailCoreNum;
    uint64_t sortWorkspace;
    uint64_t indicesMask[MAX_DIM_NUM];
};

struct ScatterNdUpdateV2TilingData {
    ScatterNdUpdateV2ScatterTilingData scatterTiling;
    ScatterNdUpdateV2LinearIndexTilingData linearIndexTiling;
};

inline void InitScatterNdUpdateV2TilingData(uint8_t* tiling, ScatterNdUpdateV2TilingData* data)
{
    memcpy(data, tiling, sizeof(ScatterNdUpdateV2TilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    ScatterNdUpdateV2TilingData tiling_data;          \
    InitScatterNdUpdateV2TilingData(tiling_arg, &tiling_data)

#endif // SCATTER_ND_UPDATE_V2_TILING_DEF_H
