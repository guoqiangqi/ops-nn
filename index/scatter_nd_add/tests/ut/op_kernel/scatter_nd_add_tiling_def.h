/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_SCATTER_ND_ADD_TILING_DEF_H_
#define _TEST_SCATTER_ND_ADD_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

namespace ScatterNdAdd {

static constexpr uint16_t MAX_RANK_COUNT_NUM = 7;
static constexpr uint16_t MAX_SHAPE_RANK_NUM = 8;

class ScatterNdAddRegBaseTilingData {
public:
    uint64_t blockNum;
    uint32_t rankSize;
    uint64_t blockTilingSize;
    uint64_t tailBlockTilingSize;
    uint32_t ubTilingSize;
    uint64_t sliceSize;
    uint64_t outPutShape[MAX_SHAPE_RANK_NUM];
    uint64_t strideList[MAX_RANK_COUNT_NUM];
    uint64_t indiceCastMode;
    int64_t varInAxis;
    int64_t indexRankSize;
    int64_t afterAxis;

    int64_t updateLoopSize;
    int64_t updateTailNum;
    int64_t indicesLoopSize;
    int64_t indiceTailNum;

    int64_t usedCoreNumBefore;
    int64_t usedCoreNumAfter;
    int64_t indicesFactor;
    int64_t afterAxisFactor;
    int64_t eachCoreAfterAxisCount;
    int64_t tailCoreAfterAxisCount;
    int64_t tailUpdateLoopSize;
    int64_t tailUpdateAxisNum;

    int64_t ubQuantaIndxFactor;
    int64_t ubRowFactor;
    int64_t ubRowOptiFactor;
    int64_t eachCoreIndexCount;
    int64_t tailCoreIndexCount;
    int64_t eachCoreVarCount;
    int64_t tailCoreVarCount;
    int64_t isSplitAfterAxis;
    int64_t isDeterminstic;
    int64_t isSimdNonDeterminstic;
    int64_t isSort;
    int64_t isOpti;
    int64_t singleCol;
};

} // namespace ScatterNdAdd

inline void InitScatterNdAddTilingData(uint8_t* tiling, ScatterNdAdd::ScatterNdAddRegBaseTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ScatterNdAdd::ScatterNdAddRegBaseTilingData));
}

#define REGISTER_TILING_DEFAULT(TilingData) \
    ScatterNdAdd::ScatterNdAddRegBaseTilingData tilingData

#define GET_TILING_DATA(tiling_data, tiling_arg)              \
    ScatterNdAdd::ScatterNdAddRegBaseTilingData tiling_data;  \
    InitScatterNdAddTilingData(tiling_arg, &tiling_data)

#endif