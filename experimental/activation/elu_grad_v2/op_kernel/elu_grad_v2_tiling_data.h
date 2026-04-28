/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file elu_grad_v2_tiling_data.h
 */
#ifndef ELU_GRAD_V2_TILING_DATA_H
#define ELU_GRAD_V2_TILING_DATA_H

#include <cstdint>

constexpr uint32_t ELU_GRAD_V2_COMPUTE_CHUNK = 1024U;

// Host tiling: shapes at or above this length use a slightly more aggressive UB
// budget for max tile size (large bucket in ascendoptest is 262144 / 262145).
constexpr uint32_t ELU_GRAD_V2_LARGE_SHAPE_THRESHOLD = 131072U;
constexpr uint32_t UB_BUFFER_COUNT_LARGE = 8U;

struct EluGradV2TilingData {
    uint32_t totalLength = 0;
    uint32_t alignNum = 0;
    uint32_t tilingSize = 0;
    uint32_t blockSize = 0;
    uint32_t coreNum = 0;
    uint32_t coreSize = 0;
    uint32_t coreRemain = 0;
    float alpha = 1.0F;
    float scale = 1.0F;
    float inputScale = 1.0F;
    bool isResult = false;
};

#endif // ELU_GRAD_V2_TILING_DATA_H
