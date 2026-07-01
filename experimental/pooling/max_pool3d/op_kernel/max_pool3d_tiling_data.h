/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef MAX_POOL3D_TILING_DATA_H
#define MAX_POOL3D_TILING_DATA_H

#include <cstdint>

constexpr uint32_t MAX_POOL3D_STRATEGY_LEGACY = 0;
constexpr uint32_t MAX_POOL3D_STRATEGY_NDHWC_TILE = 1;
constexpr uint32_t MAX_POOL3D_STRATEGY_NCDHW_TILE = 2;
constexpr uint32_t MAX_POOL3D_STRATEGY_NCDHW_ROW_GROUP = 3;
constexpr uint32_t MAX_POOL3D_STRATEGY_NCDHW_WHOLE_CHANNEL = 4;
constexpr uint32_t MAX_POOL3D_STRATEGY_NCDHW_OUTD_PLANE = 5;
constexpr uint32_t MAX_POOL3D_STRATEGY_NCDHW_ROW_VECTOR = 6;

struct MaxPool3dTilingData {
    uint64_t n;
    uint64_t d;
    uint64_t h;
    uint64_t w;
    uint64_t c;
    uint64_t kd;
    uint64_t kh;
    uint64_t kw;
    uint64_t sd;
    uint64_t sh;
    uint64_t sw;
    uint64_t dd;
    uint64_t dh;
    uint64_t dw;
    uint64_t od;
    uint64_t oh;
    uint64_t ow;
    uint64_t padFront;
    uint64_t padBack;
    uint64_t padTop;
    uint64_t padBottom;
    uint64_t padLeft;
    uint64_t padRight;
    uint32_t dataFormat;
    uint32_t blockDim;
    // V14 generic pipeline metadata. These fields are appended so the
    // established dimension/attribute ABI remains unchanged.
    uint32_t strategyId;
    uint32_t tileOutputW;
    uint32_t tileChannel;
    uint32_t tileInputW;
    uint32_t tilesPerCore;
    uint32_t bufferNum;
};

#endif  // MAX_POOL3D_TILING_DATA_H
