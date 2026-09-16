/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL2D_WITH_MASK_TILING_DATA_H
#define MAX_POOL2D_WITH_MASK_TILING_DATA_H

#include <cstdint>

struct MaxPool2dWithMaskTilingData {
    int64_t batchSize;    // N (1 when input is 3D)
    int64_t channels;     // C
    int64_t inputHeight;  // H
    int64_t inputWidth;   // W
    int64_t outputHeight; // Ho
    int64_t outputWidth;  // Wo

    int32_t kernelH;
    int32_t kernelW;
    int32_t strideH;
    int32_t strideW;
    int32_t padH;
    int32_t padW;
    int32_t dilationH;
    int32_t dilationW;

    int64_t totalSlices;       // N * C
    int64_t slicesPerCore;     // slices handled by each core
    int64_t outputRowsPerTile; // output rows processed in one UB tile
};

#endif
