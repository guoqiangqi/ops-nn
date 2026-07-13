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
 * \file inplace_index_add_tiling_def.h
 * \brief
 */
#ifndef INPLACE_INDEX_ADD_TILING_DEF_H
#define INPLACE_INDEX_ADD_TILING_DEF_H

#include <cstdint>

// SIMT tiling data (keys: 100000-101112)
struct InplaceIndexAddSimtTilingData {
    int64_t preAxis = 0;
    int64_t varInAxis = 0;
    int64_t updatesInAxis = 0;
    int64_t afterAxis = 0;
    int64_t ubFactor = 0;
    int64_t colUbFactor = 0;
    int64_t indicesStride = 0;
    int64_t indicesUbFactor = 0;
};

// SIMD tiling data (key: 400000)
struct InplaceIndexAddSimdTilingData {
    int64_t preAxis = 0;
    int64_t varInAxis = 0;
    int64_t updatesInAxis = 0;
    int64_t afterAxis = 0;
    int64_t ubFactor = 0;
    int64_t usedCoreNumBefore = 0;
    int64_t ubIndexFactor = 0;
    int64_t afterAxisFactor = 0;
    int64_t eachCoreIndexCount = 0;
    int64_t tailCoreIndexCount = 0;
    int64_t mainCoreIndicesLoop = 0;
    int64_t tailCoreIndicesLoop = 0;
    int64_t mainCoreTailIndices = 0;
    int64_t tailCoreTailIndices = 0;
    int64_t eachCorePreAxisCount = 0;
    int64_t tailCorePreAxisCount = 0;
    int64_t updateLoopSize = 0;
    int64_t updateTailNum = 0;
    int64_t indicesLoopSize = 0;
    int64_t indiceAxisTailNum = 0;
    int64_t isSplitPreAxis = 0;
    int64_t eachCoreAfterAxisCount = 0;
    int64_t tailCoreAfterAxisCount = 0;
    int64_t tailUpdateLoopSize = 0;
    int64_t tailUpdateAxisNum = 0;
    int64_t isSplitAfterAxis = 0;
    int64_t isSplitIndicesAxis = 0;
    int64_t isWithAlpha = 0;
    int64_t indicesStride = 0;
};

// SIMD Sort tiling data (key: 200000)
struct InplaceIndexAddSimdSortTilingData {
    int64_t preAxis = 0;
    int64_t varInAxis = 0;
    int64_t updatesInAxis = 0;
    int64_t afterAxis = 0;
    int64_t usedCoreNumBefore = 0;
    int64_t ubIndexFactor = 0;
    int64_t afterAxisFactor = 0;
    int64_t eachCoreIndexCount = 0;
    int64_t tailCoreIndexCount = 0;
    int64_t mainCoreIndicesLoop = 0;
    int64_t tailCoreIndicesLoop = 0;
    int64_t mainCoreTailIndices = 0;
    int64_t tailCoreTailIndices = 0;
    int64_t eachCorePreAxisCount = 0;
    int64_t tailCorePreAxisCount = 0;
    int64_t updateLoopSize = 0;
    int64_t updateTailNum = 0;
    int64_t indicesLoopSize = 0;
    int64_t indiceAxisTailNum = 0;
    int64_t eachCoreAfterAxisCount = 0;
    int64_t tailCoreAfterAxisCount = 0;
    int64_t tailUpdateLoopSize = 0;
    int64_t tailUpdateAxisNum = 0;
    int64_t isSplitPreAxis = 0;
    int64_t isSplitAfterAxis = 0;
    int64_t isSplitIndicesAxis = 0;
    int64_t isWithAlpha = 0;
    int64_t indicesStride = 0;
    int64_t indicesCastMode = 0;
    int64_t isProcessSingleRow = 0;
};

// SIMT Sort tiling data (keys: 500000-500011)
struct InplaceIndexAddSimtSortTilingData {
    int64_t preAxis = 0;
    int64_t varInAxis = 0;
    int64_t updatesInAxis = 0;
    int64_t afterAxis = 0;
    int64_t indicesUbFactor = 0;
    int64_t indicesLoopSize = 0;
    int64_t indiceAxisTailNum = 0;
    int64_t tailBlockIndicesLoopSize = 0;
    int64_t eachCoreIndexCount = 0;
    int64_t sortShareBufSize = 0;
    int64_t normalUpdatesPreNum = 0;
    int64_t tailUpdatesPreNum = 0;
    int64_t updatesPreLoop = 0;
    int64_t usedCoreNum = 0;
    int64_t indicesStride = 0;
    int64_t indicesCastMode = 0;
};

// Determinstic tiling data (keys: 300000-300002)
struct InplaceIndexAddDeterminsticTilingData {
    int64_t preAxis = 0;
    int64_t varInAxis = 0;
    int64_t updatesInAxis = 0;
    int64_t afterAxis = 0;
    int64_t usedCoreNumBefore = 0;
    int64_t usedCoreNumAfter = 0;
    int64_t ubIndexFactor = 0;
    int64_t afterAxisFactor = 0;
    int64_t ubVarOptiFactor = 0;
    int64_t eachCorePreAxisCount = 0;
    int64_t tailCorePreAxisCount = 0;
    int64_t updateLoopSize = 0;
    int64_t updateTailNum = 0;
    int64_t indicesLoopSize = 0;
    int64_t indiceAxisTailNum = 0;
    int64_t isSplitPreAxis = 0;
    int64_t eachCoreAfterAxisCount = 0;
    int64_t tailCoreAfterAxisCount = 0;
    int64_t tailUpdateLoopSize = 0;
    int64_t tailUpdateAxisNum = 0;
    int64_t isSplitAfterAxis = 0;
    int64_t ubQuantaIndxFactor = 0;
    int64_t ubVarFactor = 0;
    int64_t eachCoreIndexCount = 0;
    int64_t tailCoreIndexCount = 0;
    int64_t eachCoreVarCount = 0;
    int64_t tailCoreVarCount = 0;
    int64_t isWithAlpha = 0;
    int64_t isDeterminstic = 0;
    int64_t isOpti = 0;
};

// Tiling key constants (must match inplace_index_add_apt.cpp)
#define IIA_UINT32_FP32 100000
#define IIA_UINT32_FP16 100001
#define IIA_UINT32_INT8 100002
#define IIA_UINT32_INT32 100003
#define IIA_UINT32_UINT8 100004
#define IIA_UINT32_INT16 100006
#define IIA_UINT32_BF16 100027
#define IIA_UINT32_INT64 100009
#define IIA_UINT32_BOOL 100012

#define IIA_UINT64_FP32 100100
#define IIA_UINT64_FP16 100101
#define IIA_UINT64_INT8 100102
#define IIA_UINT64_INT32 100103
#define IIA_UINT64_UINT8 100104
#define IIA_UINT64_INT16 100106
#define IIA_UINT64_BF16 100127
#define IIA_UINT64_INT64 100109
#define IIA_UINT64_BOOL 100112

#define IIA_WITH_ALPHA_UINT32_FP32 101000
#define IIA_WITH_ALPHA_UINT32_FP16 101001
#define IIA_WITH_ALPHA_UINT32_BF16 101027
#define IIA_WITH_ALPHA_UINT32_INT32 101003

#define IIA_WITH_ALPHA_UINT64_FP32 101100
#define IIA_WITH_ALPHA_UINT64_FP16 101101

#define TEMPLATE_SIMD_SORT    200000
#define DETERMINSTIC_FLOAT32  300000
#define DETERMINSTIC_FLOAT16  300001
#define DETERMINSTIC_BFLOAT16 300002
#define TEMPLATE_SIMD         400000
#define TEMPLATE_SIMT_SORT_UINT32_NO_ALPHA  500000
#define TEMPLATE_SIMT_SORT_UINT32_ALPHA     500001
#define TEMPLATE_SIMT_SORT_UINT64_NO_ALPHA  500010
#define TEMPLATE_SIMT_SORT_UINT64_ALPHA     500011

#endif  // INPLACE_INDEX_ADD_TILING_DEF_H