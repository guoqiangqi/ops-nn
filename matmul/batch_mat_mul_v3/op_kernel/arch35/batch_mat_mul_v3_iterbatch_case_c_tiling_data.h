/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cstdint>

// Dedicated Case C ABI. Existing IterBatch tiling data and keys are unchanged.
namespace BatchMatMulV3CaseCMode {
constexpr uint32_t A_K = 1, B_K = 2, A_PANEL = 3, B_PANEL = 4;
}
struct BatchMatMulV3IterBatchCaseCTilingData {
    uint32_t batch = 0;
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    uint32_t blocks = 0;
    uint32_t mode = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t kL1 = 0;
    uint32_t panelM = 0;
    uint32_t panelN = 0;
    uint32_t aRows = 0;
    uint32_t aCols = 0;
    uint32_t bRows = 0;
    uint32_t bCols = 0;
    uint32_t aSlots = 0;
    uint32_t bSlots = 0;
    uint32_t residentPrefetch = 0;
    uint32_t hasTail = 0;
    uint32_t l2CacheDisable = 0;
};
static_assert(sizeof(BatchMatMulV3IterBatchCaseCTilingData) == 84, "Case C tiling ABI changed");
