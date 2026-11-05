/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_NVFP4_BLOCK16_TILINGDATA_H
#define DYNAMIC_MX_QUANT_NVFP4_BLOCK16_TILINGDATA_H
#include <cstddef>
#include <type_traits>
#include "dynamic_mx_quant_tilingdata.h"
struct DynamicMxQuantNvfp4Block16TilingData {
    DynamicMxQuantNvfp4TilingData legacy{};
    int64_t layoutMode{0}; // 1: flat block16; 2: padded rows.
    int64_t rowPitch{0};
    int64_t blocksPerPaddedRow{0};
    int64_t rowsPerBatch{0};
    int64_t scaleSlotBytes{0};
};
static_assert(std::is_standard_layout<DynamicMxQuantNvfp4Block16TilingData>::value, "standard layout");
static_assert(offsetof(DynamicMxQuantNvfp4Block16TilingData, legacy) == 0, "legacy prefix");
static_assert(sizeof(DynamicMxQuantNvfp4TilingData) == 96, "legacy ABI");
static_assert(offsetof(DynamicMxQuantNvfp4TilingData, isDense) == 72, "legacy sentinel offset");
static_assert(offsetof(DynamicMxQuantNvfp4TilingData, maxLowBound) == 88, "legacy low bound offset");
static_assert(offsetof(DynamicMxQuantNvfp4Block16TilingData, layoutMode) == 96, "extension offset");
#endif
