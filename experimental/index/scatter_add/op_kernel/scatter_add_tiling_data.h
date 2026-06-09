/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __SCATTER_ADD_TILING_DATA_H__
#define __SCATTER_ADD_TILING_DATA_H__

#include <cstdint>

struct ScatterAddTilingData {
    uint64_t varRows;
    uint64_t sliceSize;
    uint64_t varShape[8];
    uint64_t indexShape[8];
    uint64_t varStride[8];
    uint64_t indexStride[8];
    uint64_t srcStride[8];
    uint64_t rank;
    uint64_t dim;
    uint64_t indicesNum;
    uint64_t varNum;
    uint64_t tileElems;
    uint64_t cacheElems;
    uint32_t usedCoreNum;
    uint32_t mode;
    uint32_t bufferNum;
};

#endif  // __SCATTER_ADD_TILING_DATA_H__
