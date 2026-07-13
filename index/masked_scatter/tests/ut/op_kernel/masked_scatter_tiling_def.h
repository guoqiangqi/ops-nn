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
 * \file masked_scatter_tiling_def.h
 * \brief
 */
#ifndef MASKED_SCATTER_TILING_DEF_H
#define MASKED_SCATTER_TILING_DEF_H

#include <cstdint>

// Tiling data struct for the new kernel (masked_scatter_apt.cpp)
// Must match the field layout of MaskedScatterTilingData defined in op_host/arch35/masked_scatter_tiling_arch35.h
struct MaskedScatterSimdTilingData {
    int64_t normalCoreData = 0;
    int64_t tailCoreData = 0;
    int64_t ubFactor = 0;
    int64_t blockFactor = 0;
    int64_t tailBlockFactor = 0;
    int64_t tailUbFactor = 0;
    int64_t tailCoreTailUbFactor = 0;
    int64_t updateEleNums = 0;
    int64_t bufferSize = 0;
    int64_t prefixSumUbSize = 0;
};

// Tiling key constants (must match masked_scatter_apt.cpp)
#define TILING_KEY_BIT_WIDTH_1_PREFIX_SUM_INT32 10
#define TILING_KEY_BIT_WIDTH_2_PREFIX_SUM_INT32 20
#define TILING_KEY_BIT_WIDTH_4_PREFIX_SUM_INT32 40
#define TILING_KEY_BIT_WIDTH_8_PREFIX_SUM_INT32 80
#define TILING_KEY_BIT_WIDTH_1_PREFIX_SUM_INT64 11
#define TILING_KEY_BIT_WIDTH_2_PREFIX_SUM_INT64 21
#define TILING_KEY_BIT_WIDTH_4_PREFIX_SUM_INT64 41
#define TILING_KEY_BIT_WIDTH_8_PREFIX_SUM_INT64 81

#endif  // MASKED_SCATTER_TILING_DEF_H