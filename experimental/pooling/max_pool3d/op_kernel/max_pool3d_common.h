/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef MAX_POOL3D_COMMON_H
#define MAX_POOL3D_COMMON_H

#include "kernel_operator.h"
#include "max_pool3d_tiling_data.h"

constexpr float FLOAT_NEGATIVE_INFINITY = -__builtin_inff();
constexpr uint32_t DATA_FORMAT_NDHWC = 0;
constexpr uint32_t DATA_FORMAT_NCDHW = 1;
constexpr uint64_t DEBUG_BLOCK_CAPACITY = 64;
constexpr uint64_t CACHE_LINE_BYTES = 64;
constexpr uint64_t DEBUG_RECORD_WIDTH = 8;
constexpr uint32_t UB_TILE_BYTES = 256;
constexpr uint32_t NDHWC_SPATIAL_TILE_BYTES = 2048;
// A 16 KiB slot remains conservative on Ascend 910B3 while allowing one
// complete output tile and its reusable input span to stay in UB.
constexpr uint32_t GENERIC_TILE_BUFFER_BYTES = 16 * 1024;
constexpr uint32_t UB_BUFFER_BYTES = GENERIC_TILE_BUFFER_BYTES;
// Two input/output slots permit the next input span to be issued before the
// current span finishes vector reduction.
constexpr uint32_t UB_BUFFER_NUM = 2;
constexpr uint32_t DATA_COPY_ALIGNMENT_BYTES = 32;

using MaxPool3DKernelTilingData = MaxPool3dTilingData;

#endif  // MAX_POOL3D_COMMON_H
