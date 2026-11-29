/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNIQUE_DIM_EMPTY_SHAPE_H
#define UNIQUE_DIM_EMPTY_SHAPE_H

#include <cstdint>

#include "unique_dim_constant.h"

#if defined(__CCE_AICORE__)
#define UNIQUE_DIM_AICORE __aicore__
#else
#define UNIQUE_DIM_AICORE
#endif

namespace UniqueDimMetadata {

UNIQUE_DIM_AICORE inline uint64_t EmptyShapeMetadataValue(uint32_t index, int64_t inputDimNum, const int64_t* inputDims)
{
    if (index == SHAPE0_SIZE_IDX) {
        return static_cast<uint64_t>(0x80000000) | static_cast<uint64_t>(inputDimNum);
    }
    if (index >= SHAPE0_DIM0_IDX && index < SHAPE1_SIZE_IDX) {
        uint32_t dimIndex = index - SHAPE0_DIM0_IDX;
        if (dimIndex < static_cast<uint32_t>(inputDimNum)) {
            return (dimIndex == 0) ? 0 : static_cast<uint64_t>(inputDims[dimIndex]);
        }
    }
    if (index == SHAPE1_SIZE_IDX || index == SHAPE2_SIZE_IDX) {
        return static_cast<uint64_t>(UINT64_SHAPE_DIM_ONE);
    }
    if (index == SHAPE1_DIM0_IDX || index == SHAPE2_DIM0_IDX) {
        return 0;
    }
    return 1;
}

} // namespace UniqueDimMetadata

#undef UNIQUE_DIM_AICORE

#endif // UNIQUE_DIM_EMPTY_SHAPE_H
