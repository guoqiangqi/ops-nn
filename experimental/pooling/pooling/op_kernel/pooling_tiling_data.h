/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef POOLING_TILING_DATA_H_
#define POOLING_TILING_DATA_H_

#include <cstdint>

struct PoolingTilingData {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t outH;
    uint32_t outW;
    uint32_t mode;
    uint32_t globalPooling;
    uint32_t windowH;
    uint32_t windowW;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t padLeft;
    uint32_t padRight;
    uint32_t padTop;
    uint32_t padBottom;
    uint32_t ceilMode;
    uint32_t tileC;
    uint32_t baseTasks;
    uint32_t pivot;
    float windowRecip;
};

#endif  // POOLING_TILING_DATA_H_
