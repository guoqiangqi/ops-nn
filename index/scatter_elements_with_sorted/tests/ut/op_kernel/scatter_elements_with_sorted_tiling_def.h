/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_with_sorted_tiling_def.h
 * \brief tiling data definition for kernel test
 */

#ifndef SCATTER_ELEMENTS_WITH_SORTED_TILING_DEF_H
#define SCATTER_ELEMENTS_WITH_SORTED_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#define DTYPE_X float

struct ScatterElementsWithSortedTilingData {
    int64_t outerSize;
    int64_t axisDataSize;
    int64_t axisIdxSize;
    int64_t innerSize;
    int64_t coreOuterStart;
    int64_t coreOuterLen;
    int64_t innerTileSize;
    int64_t idxBatchSize;
    int64_t dataSegSize;
    int32_t reductionMode;
    int32_t dataTypeSize;
    int32_t indicesTypeSize;
};

inline void InitScatterElementsWithSortedTilingData(uint8_t* tiling, ScatterElementsWithSortedTilingData* data)
{
    memcpy(data, tiling, sizeof(ScatterElementsWithSortedTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    ScatterElementsWithSortedTilingData tiling_data;      \
    InitScatterElementsWithSortedTilingData(tiling_arg, &tiling_data)

#endif // SCATTER_ELEMENTS_WITH_SORTED_TILING_DEF_H