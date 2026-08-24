/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SoftplusV2_TILING_DATA_H
#define SoftplusV2_TILING_DATA_H

#include <stdint.h>

// Define every serialized field once. The formal host TilingData class and
// the device POD must both expand this list so their ABI cannot drift.
#define SoftplusV2_TILING_FIELDS(FIELD) \
    FIELD(uint32_t, version)            \
    FIELD(uint32_t, dtype)              \
    FIELD(uint64_t, totalLength)        \
    FIELD(uint32_t, tileLength)         \
    FIELD(uint32_t, flags)              \
    FIELD(float, beta)                  \
    FIELD(float, threshold)             \
    FIELD(float, invBeta)               \
    FIELD(float, reserved1)

namespace softplus_v2_tiling {
#define SoftplusV2_POD_FIELD(type, name) type name;
struct SoftplusV2TilingDataPod {
    SoftplusV2_TILING_FIELDS(SoftplusV2_POD_FIELD)
};
#undef SoftplusV2_POD_FIELD
}  // namespace softplus_v2_tiling

#endif
