/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#ifndef _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
#define _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_

struct AdaptiveMaxPool2dTilingData {
    // Input dimensions
    uint32_t ncDim = 0;       // N*C (merged batch-channel dim)
    uint32_t hInDim = 0;      // Input H
    uint32_t wInDim = 0;      // Input W
    // Output dimensions
    uint32_t hOutDim = 0;     // Output outH
    uint32_t wOutDim = 0;     // Output outW
    // Multi-core split params
    uint32_t coreNum = 0;         // Actual number of cores used
    uint32_t totalOutputIdx = 0;  // Total output points = NC * outH * outW
    uint32_t blockFactor = 0;     // Base points per core
    uint32_t blockTail = 0;       // First blockTail cores get one extra point
    // UB planning
    uint32_t maxCount = 0;        // Max elements per single UB load (aligned)
    uint32_t outBatchSize = 0;    // Output batch flush size (1024)
};

#endif // _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
