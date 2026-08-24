/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef Conv2DV2_TILING_DATA_H
#define Conv2DV2_TILING_DATA_H

#include <stdint.h>

// Define every serialized field once. The formal host TilingData class and
// the device POD must both expand this list so their ABI cannot drift.
#define Conv2DV2_TILING_FIELDS(FIELD) \
    FIELD(uint32_t, version)           \
    FIELD(uint32_t, profile)           \
    FIELD(uint32_t, batch)             \
    FIELD(uint32_t, inChannels)        \
    FIELD(uint32_t, inputH)            \
    FIELD(uint32_t, inputW)            \
    FIELD(uint32_t, outChannels)       \
    FIELD(uint32_t, outputH)           \
    FIELD(uint32_t, outputW)           \
    FIELD(uint32_t, kernelH)           \
    FIELD(uint32_t, kernelW)           \
    FIELD(uint32_t, strideH)           \
    FIELD(uint32_t, strideW)           \
    FIELD(uint32_t, dilationH)         \
    FIELD(uint32_t, dilationW)         \
    FIELD(uint32_t, padTop)            \
    FIELD(uint32_t, padBottom)         \
    FIELD(uint32_t, padLeft)           \
    FIELD(uint32_t, padRight)          \
    FIELD(uint32_t, groups)            \
    FIELD(uint32_t, hasBias)           \
    FIELD(int32_t, offsetX)

namespace conv2d_v2_tiling {
#define Conv2DV2_POD_FIELD(type, name) type name;
struct Conv2DV2TilingDataPod {
    Conv2DV2_TILING_FIELDS(Conv2DV2_POD_FIELD)
};
#undef Conv2DV2_POD_FIELD
}  // namespace conv2d_v2_tiling

#endif
