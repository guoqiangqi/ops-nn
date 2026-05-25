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
 * \file general_topk_tiling_data.h
 * \brief tiling data struct for general_topk
 */

#ifndef GENERAL_TOPK_TILING_DATA_H
#define GENERAL_TOPK_TILING_DATA_H

constexpr int64_t WS_SORT_OFFSET = 4096;
constexpr int64_t MB_THRESHOLD = 16384;
constexpr int64_t MB_SEGMENT_SIZE = 4096;
constexpr int64_t MAX_NDIM = 8;
constexpr int64_t INDEX_ELEM_SIZE = 8;
constexpr int64_t MB_MIN_CORE_NUM = 2;
constexpr int32_t WS_ALIGN = 128;
constexpr int32_t ALIGN_4K = 4096;
constexpr int32_t SMALL_SLICE_THRESHOLD = 32;
constexpr int64_t UB_SORT_MAX = 2048;

struct GeneralTopkTilingData {
    // Core split parameters
    int32_t needCoreNum = 0;
    int64_t totalSliceNum = 0;
    int64_t perCoreSliceNum = 0;
    int64_t lastCoreSliceNum = 0;

    // Slice geometry
    int64_t sliceSize = 0;
    int64_t sliceStride = 0;
    int64_t outerStride = 0;

    // Operator attributes
    int32_t k = 0;
    bool largest = true;
    bool sorted = true;
    int32_t dim = 0;

    // Output geometry
    int64_t valuesOutputElements = 0;
    int64_t indicesOutputElements = 0;
    int64_t totalElements = 0;

    // Shape information for slice base offset calculation
    int32_t ndim = 0;
    int64_t shape[8] = {0};
    int64_t strides[8] = {0};

    int64_t maxMergeSortN = 0;
};

#endif
