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
 * @file silu_grad_tiling_data.h
 */
#ifndef SILU_GRAD_TILING_DATA_H
#define SILU_GRAD_TILING_DATA_H

#include <cstdint>

constexpr uint32_t SILU_GRAD_COMPUTE_CHUNK = 1024U;
constexpr uint32_t SILU_GRAD_LARGE_SHAPE_THRESHOLD = 131072U;
constexpr uint32_t UB_BUFFER_COUNT_LARGE = 10U;

struct SiluGradTilingData {
    uint32_t totalLength = 0;
    uint32_t alignNum = 0;
    uint32_t tilingSize = 0;
    uint32_t blockSize = 0;
    uint32_t coreNum = 0;
    uint32_t coreSize = 0;
    uint32_t coreRemain = 0;
    uint32_t sizeofdatatype = 4;
};

#endif // SILU_GRAD_TILING_DATA_H