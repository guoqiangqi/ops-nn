/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_SHAPE_H
#define SORTED_SEGMENT_SUM_SHAPE_H

#include <cstdint>
#include <limits>

namespace Ops::NN {

template <typename Shape>
bool IsSortedSegmentSumShape(const Shape& dst, const Shape& src, const Shape& indices)
{
    if (dst.GetDimNum() != 3 || src.GetDimNum() != 3 || indices.GetDimNum() != 1 ||
        dst.GetDim(0) != src.GetDim(0) || dst.GetDim(2) != src.GetDim(2) ||
        indices.GetDim(0) != src.GetDim(1)) {
        return false;
    }
    const int64_t outer = src.GetDim(0);
    const int64_t rows = src.GetDim(1);
    const int64_t groups = dst.GetDim(1);
    const int64_t width = src.GetDim(2);
    constexpr int64_t maxRows = std::numeric_limits<int32_t>::max();
    constexpr int64_t maxElements = std::numeric_limits<int64_t>::max();
    if (outer < 0 || width < 0 || rows < 0 || rows > maxRows || groups < 0 || groups > maxRows ||
        (groups == 0 && rows != 0)) {
        return false;
    }
    if (outer == 0 || width == 0) {
        return true;
    }
    const int64_t maxAxis = rows > groups ? rows : groups;
    return maxAxis == 0 || outer <= maxElements / width / maxAxis;
}
} // namespace Ops::NN

#endif
