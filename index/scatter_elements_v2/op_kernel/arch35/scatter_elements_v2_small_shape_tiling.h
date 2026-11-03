/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_SMALL_SHAPE_TILING_H_
#define SCATTER_ELEMENTS_V2_SMALL_SHAPE_TILING_H_

#include <cstdint>

namespace ScatterElements {
constexpr uint32_t SMALL_SHAPE_MAX_RANK = 8;
constexpr uint32_t SMALL_SHAPE_ND_MAX_THREADS = 512;
struct ScatterElementsV2SmallShapeTiling {
    uint32_t allAxis;
    uint32_t rank;
    uint32_t dim;
    uint32_t dataStride;
    uint32_t indicesStride;
    uint32_t updatesStride;
    uint32_t threads;
    uint32_t reserved;
};
static_assert(sizeof(ScatterElementsV2SmallShapeTiling) == 32);

// Keep the existing rank-1/2 header compact. Higher ranks carry independent
// strides; the scatter-axis target stride is zero because its index replaces
// that coordinate.
struct ScatterElementsV2SmallShapeNDTiling {
    ScatterElementsV2SmallShapeTiling header;
    uint32_t axisStride;
    uint32_t targetStrides[SMALL_SHAPE_MAX_RANK];
    uint32_t indicesStrides[SMALL_SHAPE_MAX_RANK - 1];
    uint32_t updatesStrides[SMALL_SHAPE_MAX_RANK - 1];
    uint32_t reserved;
};
static_assert(sizeof(ScatterElementsV2SmallShapeNDTiling) == 128);
} // namespace ScatterElements

#endif
