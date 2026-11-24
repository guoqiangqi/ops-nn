/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_update_struct.h
 * \brief tiling base data
 */

#ifndef SCATTER_ND_UPDATE_STTRUCT_H
#define SCATTER_ND_UPDATE_STTRUCT_H

static constexpr uint16_t MAX_RANK_COUNT = 7;
static constexpr uint16_t MAX_SHAPE_RANK = 8;

class ScatterNdUpdateRegBaseTilingData {
public:
    uint64_t blockNum;
    uint32_t rankSize;
    uint64_t blockTilingSize;
    uint64_t tailBlockTilingSize;
    uint32_t ubTilingSize;
    uint64_t sliceSize;
    uint64_t outPutShape[MAX_SHAPE_RANK];
    uint64_t strideList[MAX_SHAPE_RANK];
    uint64_t outputStorageShapeSize;
    /* for determinstic */
    int64_t varInAxis;
    int64_t varStorageInAxis;
    int64_t indicesAxis;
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
    /* split after */
    int64_t eachCoreAfterAxisCount;
    int64_t tailCoreAfterAxisCount;
    int64_t tailUpdateLoopSize;
    int64_t tailUpdateAxisNum;

    int64_t ubQuantaIndxFactor;
    int64_t ubRowFactor;
    int64_t eachCoreIndexCount;
    int64_t tailCoreIndexCount;
    int64_t eachCoreVarCount;
    int64_t tailCoreVarCount;
    int64_t isSplitAfterAxis;
    int64_t isDeterminstic;
    int64_t isSimtWithSort;
    int64_t isSimdWithSort;
    int64_t isSimdNonDeterminstic;
    int64_t isMask;
    int64_t isSplitOneLine;
    int64_t IsContiguous;

    /* for determinstic */
    int64_t normCoreHandleIdx;
    int64_t tailCoreHandleIdx;
    int32_t calcMaskUsedCoreNum;
    int64_t maskNormBlockLen = 0;
    int64_t maskTailBlockLen = 0;
    int64_t isDeterminSimt = 0;

    int64_t indicesUbFactor = 0;
    int64_t normBlockLoop = 0;
    int64_t tailBlockLoop = 0;
    int64_t normBlockTail = 0;
    int64_t tailBlockTail = 0;

    /* for pcie through splitCol (deterministic simd) */
    int64_t isPcieThrough = 0;
    int64_t usedCoreNumForCol = 0;
    int64_t normBlockColNum = 0;
    int64_t tailBlockColNum = 0;
    int64_t updateColUbFactor = 0;
    int64_t colIndicesLoopSize = 0;
    int64_t colIndicesTailNum = 0;
};

// TBE 预编译阶段只能解析数值宏（constexpr 变量会报“can not be processed as numeric
// variables”且丢失该 tilingKey 的 kernelList 条目），与 gather_nd 的 #define 惯例保持一致
#define SCATTER_ND_UPDATE_FAST_TILING_KEY 300UL

// 小 shape（latency-bound）fast path 的紧凑 tiling header，只保留 kernel 必需标量，
// host 直接写入 raw tiling data 首部，kernel 标量直读（单条 cache line）。
class ScatterNdUpdateFastHeader {
public:
    uint32_t blockDim;      // ceil(updateElems / 128)，自适应核数
    uint32_t updateElems;    // indicesAxis * afterAxis
    uint32_t afterAxis;      // 索引后连续内层长度
    uint32_t varRows;        // varInAxis 行边界
    uint32_t divShift;        // afterAxis 为 2 的幂时的移位数
    uint32_t divPow2;         // afterAxis 为 2 的幂时为 1
    uint32_t reserved[2];
};
static_assert(sizeof(ScatterNdUpdateFastHeader) == 32, "fast header must fit one cache line");
#endif
