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
 * \file l2_normalize_tiling_data.h
 * \brief L2Normalize arch35 (Ascend950) plain tiling-data struct.
 *
 * One definition shared by host tiling (context->GetTilingData<L2NormalizeTilingData>()) and the
 * kernel (GET_TILING_DATA_WITH_STRUCT).
 *
 * Reduction model. After the host normalizes `axis` (negatives resolved, deduplicated, length-1 dims
 * dropped) and merges adjacent same-kind dims into segments, any element offset is
 *
 *   off = SUM_i o_i * outerStride[i]      (o  = index over the non-reduced "outer" segments)
 *       + SUM_j m_j * runStride[j]        (m  = index over all but the innermost reduce segment)
 *       + d * inner                       (d  = index inside the innermost reduce segment, d < dimLen)
 *       + c                               (c  = column inside the trailing non-reduced segment, c < inner)
 *
 * so one reduction group holds runNum * dimLen elements. The simple layouts collapse to the familiar
 * [outer, dimLen, inner] form with runNum == 1 and a single outer segment.
 */
#ifndef _L2_NORMALIZE_TILING_DATA_H_
#define _L2_NORMALIZE_TILING_DATA_H_

#include <cstdint>

// Max merged segments == max rank supported by the prototype (1D-8D).
constexpr int64_t L2N_MAX_SEG = 8;
constexpr int64_t L2N_SPLIT_D_CHUNK_ELEMENTS = 4096;
constexpr int64_t L2N_SPLIT_D_MAX_CHUNKS = 256;
constexpr int64_t L2N_SPLIT_D_MAX_ELEMENTS = L2N_SPLIT_D_CHUNK_ELEMENTS * L2N_SPLIT_D_MAX_CHUNKS;

struct L2NormalizeTilingData {
    int64_t outer = 0;          // number of group tiles = product of the outer (non-reduced) segment lengths
    int64_t dimLen = 0;         // D = length of the innermost reduce segment
    int64_t inner = 0;          // product of the trailing non-reduced segment (1 when the last segment reduces)
    int64_t runNum = 0;         // number of reduce-combinations outside the innermost reduce segment (>= 1)
    int64_t totalNum = 0;       // total element count retained for serialized TTK/DFX inspection
    int64_t blockFactor = 0;    // base number of work items assigned to each core
    int64_t blockRemainder = 0; // first blockRemainder cores process one extra work item
    int64_t usedCoreNum = 0;    // cores actually used
    int64_t colFactor = 0;      // inner columns per tile (strided key only)
    int64_t colTileNum = 0;     // number of inner-column tiles per outer group (strided key only)
    int64_t dFactor = 0;        // innermost-reduce rows per tile (strided key only)
    int64_t outerSegNum = 0;    // valid entries in outerLen / outerStride
    int64_t runSegNum = 0;      // valid entries in runLen / runStride
    int64_t outerLen[L2N_MAX_SEG] = {};
    int64_t outerStride[L2N_MAX_SEG] = {};
    int64_t runLen[L2N_MAX_SEG] = {};
    int64_t runStride[L2N_MAX_SEG] = {};
    float eps = 0.0f; // lower bound applied to the SUM OF SQUARES, before the square root
    float rsv = 0.0f; // keeps the struct 8-byte aligned
};

#endif // _L2_NORMALIZE_TILING_DATA_H_
