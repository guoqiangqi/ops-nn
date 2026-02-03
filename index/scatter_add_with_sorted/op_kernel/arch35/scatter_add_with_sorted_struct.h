/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
* \file scatter_add_with_sorted_struct.h
* \brief tiling base data
*/

#ifndef SCATTER_ADD_WITH_SORTED_STRUCT_H
#define SCATTER_ADD_WITH_SORTED_STRUCT_H

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_SIMD_KERNEL 0
#define TPL_SIMT_KERNEL 1

#define TPL_TENSOR 0
#define TPL_SCALAR 1

#define TPL_NON_DETERM 0
#define TPL_DETERM 1

#define TPL_ADDR32 0
#define TPL_ADDR64 1

ASCENDC_TPL_ARGS_DECL(ScatterAddWithSorted,
    ASCENDC_TPL_UINT_DECL(schMode, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_SIMD_KERNEL, TPL_SIMT_KERNEL),
    ASCENDC_TPL_UINT_DECL(isScalar, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_TENSOR, TPL_SCALAR),
    ASCENDC_TPL_UINT_DECL(isDeterm, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_NON_DETERM, TPL_DETERM),
    ASCENDC_TPL_UINT_DECL(addrType, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_ADDR32, TPL_ADDR64));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SIMD_KERNEL),
        ASCENDC_TPL_UINT_SEL(isScalar, ASCENDC_TPL_UI_LIST, TPL_TENSOR, TPL_SCALAR),
        ASCENDC_TPL_UINT_SEL(isDeterm, ASCENDC_TPL_UI_LIST, TPL_NON_DETERM),
        ASCENDC_TPL_UINT_SEL(addrType, ASCENDC_TPL_UI_LIST, TPL_ADDR32),
        ASCENDC_TPL_TILING_STRUCT_SEL(ScatterAddWithSortedSimdTilingData)),
    
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SIMD_KERNEL),
        ASCENDC_TPL_UINT_SEL(isScalar, ASCENDC_TPL_UI_LIST, TPL_TENSOR),
        ASCENDC_TPL_UINT_SEL(isDeterm, ASCENDC_TPL_UI_LIST, TPL_DETERM),
        ASCENDC_TPL_UINT_SEL(addrType, ASCENDC_TPL_UI_LIST, TPL_ADDR32),
        ASCENDC_TPL_TILING_STRUCT_SEL(ScatterAddWithSortedSimdTilingData)),
    
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SIMT_KERNEL),
        ASCENDC_TPL_UINT_SEL(isScalar, ASCENDC_TPL_UI_LIST, TPL_TENSOR, TPL_SCALAR),
        ASCENDC_TPL_UINT_SEL(isDeterm, ASCENDC_TPL_UI_LIST, TPL_NON_DETERM),
        ASCENDC_TPL_UINT_SEL(addrType, ASCENDC_TPL_UI_LIST, TPL_ADDR32, TPL_ADDR64),
        ASCENDC_TPL_TILING_STRUCT_SEL(ScatterAddWithSortedSimtTilingData)),
    
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SIMT_KERNEL),
        ASCENDC_TPL_UINT_SEL(isScalar, ASCENDC_TPL_UI_LIST, TPL_TENSOR),
        ASCENDC_TPL_UINT_SEL(isDeterm, ASCENDC_TPL_UI_LIST, TPL_DETERM),
        ASCENDC_TPL_UINT_SEL(addrType, ASCENDC_TPL_UI_LIST, TPL_ADDR32, TPL_ADDR64),
        ASCENDC_TPL_TILING_STRUCT_SEL(ScatterAddWithSortedSimtTilingData))
);

namespace ScatterAddWithSorted {

struct ScatterAddWithSortedSimtTilingData 
{
    int64_t varShape[2];
    int64_t indicesNum;
    int64_t normBlockIndices;
    int64_t tailBlockIndices;
    int64_t usedCoreNum;
    bool withPos;
};
struct ScatterAddWithSortedSimdTilingData 
{  
    int64_t needCoreNum{0};
    int64_t indicesNum{0};
    int64_t varShape[2];
    int64_t updatesInner{0};
    bool withPos{false};

    int64_t updatesBufferSize{0};
    int64_t outBufferSize{0};
    int64_t tmpBufferSize{0};    
    int64_t indicesBufferSize{0};
    int64_t posBufferSize{0};
    int64_t FrontAndBackIndexSize{0};

    int64_t normalCoreColNum{0};
    int64_t tailCoreColNum{0};
    int64_t normalCoreRowNum{0};
    int64_t tailCoreRowNum{0};

    int64_t normalCoreRowUbLoop{0};
    int64_t normalCoreNormalLoopRows{0};
    int64_t normalCoreTailLoopRows{0};
    int64_t tailCoreRowUbLoop{0};
    int64_t tailCoreNormalLoopRows{0};
    int64_t tailCoreTailLoopRows{0};

    int64_t normalCoreColUbLoop{0};
    int64_t normalCoreNormalLoopCols{0};
    int64_t normalCoreTailLoopCols{0};
    int64_t tailCoreColUbLoop{0};
    int64_t tailCoreNormalLoopCols{0};
    int64_t tailCoreTailLoopCols{0};
    int64_t coreNumInRow{0};
    int64_t coreNumInCol{0};

    int64_t vecAlignSize{0};
    int64_t indicesWorkspaceBufferSize{0};
    int64_t coreNumInColDeterm{0};
    int64_t tailCoreColUbDetermLoop{0};
    int64_t normalCoreColUbDetermLoop{0};
    int64_t tailCoreNormalLoopDetermCols{0};
    int64_t normalCoreNormalLoopDetermCols{0};
    int64_t tailCoreTailLoopDetermCols{0};
    int64_t normalCoreTailLoopDetermCols{0};
    int64_t updatesDeterminBufferSize{0};
    int64_t outBufferDeterminSize{0};
    int64_t normalCoreColDetermNum{0};
    int64_t tailCoreColNumDeterm{0};
    int64_t ubBlock{0};
};
} // namespace ScatterAddWithSorted

#endif 