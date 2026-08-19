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
 * \file unsorted_segment_sum_tiling_key.h
 * \brief unsorted_segment_sum_tiling_key
 */

#ifndef UNSORTED_SEGMENT_SUM_TILING_KEY_H_
#define UNSORTED_SEGMENT_SUM_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

// TEMPLATE_MODE, 连续枚举 (编码时只取数组下标, 与旧版 tiling key 数值无关; deterministic 的 dtype-key 已并入 DTYPE_
// 自动实例化)
#define USS_TEMPLATE_SIMT 0
#define USS_TEMPLATE_DETERM 1
#define USS_TEMPLATE_OUT_FL 2
#define USS_TEMPLATE_SORT_SIMT 3
#define USS_TEMPLATE_SIMD_SPLIT_COL 4
#define USS_TEMPLATE_SIMD_NON_SORT 5
#define USS_TEMPLATE_SIMD_DYN_SORT 6
#define USS_TEMPLATE_DETERMINISTIC_BIG_INNERDIM 7
#define USS_TEMPLATE_DETERMINISTIC_SMALL_INNERDIM 8

// CAST_MODE, 与 sum 侧 CAST_NO/CAST_INT32_2_* 语义一致
#define USS_CAST_NONE 0
#define USS_CAST_INT32_TO_INT16 1
#define USS_CAST_INT64_TO_INT32 2
#define USS_CAST_INT64_TO_INT16 3
#define USS_CAST_INT32_TO_UINT8 4
#define USS_CAST_INT64_TO_UINT8 5

namespace UnsortedSegmentSum {
ASCENDC_TPL_ARGS_DECL(UnsortedSegmentSum,
                      ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, 4, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SIMT,
                                            USS_TEMPLATE_DETERM, USS_TEMPLATE_OUT_FL, USS_TEMPLATE_SORT_SIMT,
                                            USS_TEMPLATE_SIMD_SPLIT_COL, USS_TEMPLATE_SIMD_NON_SORT,
                                            USS_TEMPLATE_SIMD_DYN_SORT, USS_TEMPLATE_DETERMINISTIC_BIG_INNERDIM,
                                            USS_TEMPLATE_DETERMINISTIC_SMALL_INNERDIM),
                      ASCENDC_TPL_UINT_DECL(CAST_MODE, 3, ASCENDC_TPL_UI_LIST, USS_CAST_NONE, USS_CAST_INT32_TO_INT16,
                                            USS_CAST_INT64_TO_INT32, USS_CAST_INT64_TO_INT16, USS_CAST_INT32_TO_UINT8,
                                            USS_CAST_INT64_TO_UINT8));

ASCENDC_TPL_SEL(
    // Simt: 不做 cast，映射 SimtTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SIMT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimtTilingData)),
    // Deterministic: dtype 由 DTYPE_ 自动实例化，cast 不做，映射 DetermTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_DETERM),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDetermTilingData)),
    // OutFl: 不做 cast，映射 OutFlTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_OUT_FL),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumOutFlTilingData)),
    // SortSimt: 支持 0-5 cast，映射 SortSimtTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SORT_SIMT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE, USS_CAST_INT32_TO_INT16,
                                              USS_CAST_INT64_TO_INT32, USS_CAST_INT64_TO_INT16, USS_CAST_INT32_TO_UINT8,
                                              USS_CAST_INT64_TO_UINT8),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSortSimtTilingData)),
    // SimdSplitCol: 不做 cast，映射 SimdSplitColTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SIMD_SPLIT_COL),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdSplitColTilingData)),
    // SimdNonSort: 不做 cast，映射 SimdNonSortTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SIMD_NON_SORT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdNonSortTilingData)),
    // SimdDynSort: 支持 0-5 cast，映射 SimdDynSortTilingData
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_SIMD_DYN_SORT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE, USS_CAST_INT32_TO_INT16,
                                              USS_CAST_INT64_TO_INT32, USS_CAST_INT64_TO_INT16, USS_CAST_INT32_TO_UINT8,
                                              USS_CAST_INT64_TO_UINT8),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdDynSortTilingData)),
    // DeterministicBigInnerDim: dtype 自动实例化，映射 BigInnerDimTilingData
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_DETERMINISTIC_BIG_INNERDIM),
        ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
        ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDeterministicBigInnerDimTilingData)),
    // DeterministicSmallInnerDim: dtype 自动实例化，映射 SmallInnerDimTilingData
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, USS_TEMPLATE_DETERMINISTIC_SMALL_INNERDIM),
        ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, USS_CAST_NONE),
        ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDetermSmallInnerDimTilingData)));
} // namespace UnsortedSegmentSum

#endif // UNSORTED_SEGMENT_SUM_TILING_KEY_H_
