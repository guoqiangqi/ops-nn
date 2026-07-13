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
 * \file map_index_tiling_def.h
 * \brief tiling data struct for map_index kernel UT
 */
#ifndef MAP_INDEX_TILING_DEF_H
#define MAP_INDEX_TILING_DEF_H

#include <cstdint>

struct MapIndexTilingData {
    int64_t totalCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t Dim1Size = 0;
    int64_t Dim1SizeAlign = 0;
    int64_t CopyInDim0 = 0;
    int64_t CopyInDim0Times = 0;
    int64_t tailCopyInDim0Times = 0;
    int64_t doubleBuffNum = 0;
};

#endif  // MAP_INDEX_TILING_DEF_H