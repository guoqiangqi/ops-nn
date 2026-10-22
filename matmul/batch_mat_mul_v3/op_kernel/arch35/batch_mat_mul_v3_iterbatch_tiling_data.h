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
#include <cstddef>
#include <cstdint>

// Include mat_mul_tiling_data.h before this operator-local extension.
// Only Tensor API, NN, ON_THE_FLY IterBatch (key 258) uses this wire layout.
// Other keys and operators retain BatchMatMulV3IterBatchBasicTilingData.
struct BatchMatMulV3IterBatchTilingData {
    BatchMatMulV3IterBatchBasicTilingData basic;
    uint32_t mode = 0; // 0: existing full-input path; 1..4: Case C resident modes.
    uint32_t kL1 = 0;
    uint32_t streamPanel = 0;
    uint32_t residentPrefetch = 0;
};
static_assert(sizeof(BatchMatMulV3IterBatchBasicTilingData) == 56, "Unexpected IterBatch prefix size");
static_assert(offsetof(BatchMatMulV3IterBatchTilingData, basic) == 0, "Unexpected IterBatch prefix offset");
static_assert(offsetof(BatchMatMulV3IterBatchTilingData, mode) == 56, "Unexpected IterBatch mode offset");
static_assert(sizeof(BatchMatMulV3IterBatchTilingData) == 72, "Unexpected IterBatch wire size");
