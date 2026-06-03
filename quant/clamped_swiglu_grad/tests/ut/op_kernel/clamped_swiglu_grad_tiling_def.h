/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CLAMPED_SWIGLU_GRAD_TILING_DEF_H_
#define CLAMPED_SWIGLU_GRAD_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

struct ClampedSwigluGradTilingData {
    int64_t coreNumAll;
    int64_t totalRows;
    int64_t H;
    int64_t blkH;
    int64_t splitHidden;
    float clampLimit;
    int64_t blockFactor;
    int64_t groupIndexG;
    int64_t ubChunkH;
    int64_t numChunksPerRow;
};

#endif // CLAMPED_SWIGLU_GRAD_TILING_DEF_H_