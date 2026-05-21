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
 * \file adaptive_max_pool2d_tiling_data.h
 * \brief AdaptiveMaxPool2d TilingData structure definition
 */

#ifndef _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
#define _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_

struct AdaptiveMaxPool2dTilingData {
    // Input dimensions
    uint32_t ncDim = 0;          // N*C (merged batch-channel dimension)
    uint32_t hInDim = 0;         // Input H
    uint32_t wInDim = 0;         // Input W
    // Output dimensions
    uint32_t hOutDim = 0;        // Output outH
    uint32_t wOutDim = 0;        // Output outW
    // Core distribution parameters
    uint32_t coreNum = 0;        // Actual number of cores used
    uint32_t totalOutputIdx = 0; // Total output points = NC * outH * outW
    uint32_t blockFactor = 0;    // Base points per core
    uint32_t blockTail = 0;      // First blockTail cores get 1 extra point
    // UB planning
    uint32_t maxCount = 0;       // Max elements per UB load (aligned)
    uint32_t outBatchSize = 0;   // Output batch flush size (1024)
};

#endif // _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
