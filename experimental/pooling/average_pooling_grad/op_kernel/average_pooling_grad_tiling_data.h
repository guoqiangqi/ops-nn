/**
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 */

#ifndef _AVERAGE_POOLING_GRAD_TILING_DATA_H_
#define _AVERAGE_POOLING_GRAD_TILING_DATA_H_

struct AveragePoolingGradTilingData {
    uint32_t n = 0;
    uint32_t c = 0;
    uint32_t hIn = 0;
    uint32_t wIn = 0;
    uint32_t hOut = 0;
    uint32_t wOut = 0;
    uint32_t kernelH = 0;
    uint32_t kernelW = 0;
    uint32_t strideH = 0;
    uint32_t strideW = 0;
    uint32_t padTop = 0;
    uint32_t padBottom = 0;
    uint32_t padLeft = 0;
    uint32_t padRight = 0;
    uint32_t ceilMode = 0;
    uint32_t countIncludePad = 1;
    int32_t divisorOverride = 0;
    float invDivisor = 1.0f;
    uint32_t totalElements = 0;
    uint32_t normalCoreProcessNum = 0;
    uint32_t tailCoreProcessNum = 0;
    uint32_t usedCoreNum = 0;
    uint32_t tileH = 1;
    uint32_t tileW = 1;
    uint32_t tileTaskNum = 0;
    uint32_t gradOutCacheDataNum = 0;
};

#endif
