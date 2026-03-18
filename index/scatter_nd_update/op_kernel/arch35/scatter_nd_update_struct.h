/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License";
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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
    uint64_t strideList[MAX_RANK_COUNT];
    /* for determinstic */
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
    int64_t isSimdNonDeterminstic;
    int64_t isMask;
    int64_t isSplitOneLine;

    /* for determinstic */
    int64_t normCoreHandleIdx;
    int64_t tailCoreHandleIdx;
    int32_t calcMaskUsedCoreNum;
    int64_t maskNormBlockLen = 0;
    int64_t maskTailBlockLen = 0;
    int64_t isDeterminSimt = 0;
};
#endif