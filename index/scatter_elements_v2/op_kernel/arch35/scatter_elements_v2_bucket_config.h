/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_
#define SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_

#include <cstdint>

namespace ScatterBucketConfig {
constexpr uint32_t BUCKET = 1U << 16; // A packed record has a 16-bit target offset.
constexpr uint32_t MAX_BUCKETS = 512;
constexpr uint32_t ATOMIC_CHUNK = 1U << 14;
constexpr uint32_t SORT_CHUNK = 11264;
constexpr uint32_t SMALL_CHUNK = 8192;
constexpr uint32_t MICRO = 2048;
constexpr uint32_t DIRECT_TILE = 8192;
constexpr uint32_t INPUT_PAIR_BYTES = sizeof(int64_t) + sizeof(uint16_t);
constexpr uint32_t USER_BYTES = 32U << 20;
constexpr uint32_t KEY = 4001002;
} // namespace ScatterBucketConfig
#endif // SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_
