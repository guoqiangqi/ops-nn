/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file unsorted_segment_sum_tiling_key.h
 * \brief tiling key template declaration for unsorted_segment_sum
 */
#ifndef UNSORTED_SEGMENT_SUM_TILING_KEY_H_
#define UNSORTED_SEGMENT_SUM_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_MODE_OUT_FL 0
#define TPL_MODE_SORT_SIMT 1
#define TPL_MODE_SIMD_SPLIT_COL 2
#define TPL_MODE_SIMD_NON_SORT 3
#define TPL_MODE_SIMD_DYN_SORT 4
#define TPL_MODE_SIMT 5
#define TPL_MODE_DETERM 6
#define TPL_MODE_DETERM_BIG 7
#define TPL_MODE_DETERM_SMALL 8

#define TPL_CAST_NONE 0
#define TPL_CAST_INT32_TO_INT16 1
#define TPL_CAST_INT64_TO_INT32 2
#define TPL_CAST_INT64_TO_INT16 3
#define TPL_CAST_INT32_TO_UINT8 4
#define TPL_CAST_INT64_TO_UINT8 5

namespace UnsortedSegmentSum {

ASCENDC_TPL_ARGS_DECL(UnsortedSegmentSumTpl,
                      ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, 4, ASCENDC_TPL_UI_LIST, TPL_MODE_OUT_FL,
                                            TPL_MODE_SORT_SIMT, TPL_MODE_SIMD_SPLIT_COL, TPL_MODE_SIMD_NON_SORT,
                                            TPL_MODE_SIMD_DYN_SORT, TPL_MODE_SIMT, TPL_MODE_DETERM,
                                            TPL_MODE_DETERM_BIG, TPL_MODE_DETERM_SMALL),
                      ASCENDC_TPL_UINT_DECL(CAST_MODE, 3, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE, TPL_CAST_INT32_TO_INT16,
                                            TPL_CAST_INT64_TO_INT32, TPL_CAST_INT64_TO_INT16, TPL_CAST_INT32_TO_UINT8,
                                            TPL_CAST_INT64_TO_UINT8));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_OUT_FL),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumOutFlTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_SORT_SIMT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE, TPL_CAST_INT32_TO_INT16,
                                              TPL_CAST_INT64_TO_INT32, TPL_CAST_INT64_TO_INT16, TPL_CAST_INT32_TO_UINT8,
                                              TPL_CAST_INT64_TO_UINT8),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSortSimtTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_SIMD_SPLIT_COL),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdSplitColTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_SIMD_NON_SORT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdNonSortTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_SIMD_DYN_SORT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE, TPL_CAST_INT32_TO_INT16,
                                              TPL_CAST_INT64_TO_INT32, TPL_CAST_INT64_TO_INT16, TPL_CAST_INT32_TO_UINT8,
                                              TPL_CAST_INT64_TO_UINT8),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimdDynSortTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_SIMT),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumSimtTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_DETERM),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDetermTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_DETERM_BIG),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDeterministicBigInnerDimTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_MODE_DETERM_SMALL),
                         ASCENDC_TPL_UINT_SEL(CAST_MODE, ASCENDC_TPL_UI_LIST, TPL_CAST_NONE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(UnsortedSegmentSum::UnsortedSegmentSumDetermSmallInnerDimTilingData)));

} // namespace UnsortedSegmentSum

#endif // UNSORTED_SEGMENT_SUM_TILING_KEY_H_
