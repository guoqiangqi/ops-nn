/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ADD_RMS_NORM_QUANT_EMPTY_SHAPE_H
#define ADD_RMS_NORM_QUANT_EMPTY_SHAPE_H

#include <array>
#include <limits>
#include "exe_graph/runtime/shape.h"
#include "graph/types.h"

namespace AddRmsNormQuantEmpty {
// Native input order: x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, beta.
using InputShapes = std::array<const gert::Shape*, 8>;

inline bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

inline bool HasZeroDim(const gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) == 0) {
            return true;
        }
    }
    return false;
}

inline bool CompatibleShape(const gert::Shape& lhs, const gert::Shape& rhs, bool suffix = false)
{
    if (IsUnknownRank(lhs) || IsUnknownRank(rhs)) {
        return true;
    }
    if (lhs.GetDimNum() < rhs.GetDimNum() || (!suffix && lhs.GetDimNum() != rhs.GetDimNum())) {
        return false;
    }
    const size_t offset = lhs.GetDimNum() - rhs.GetDimNum();
    for (size_t i = 0; i < rhs.GetDimNum(); ++i) {
        const auto left = lhs.GetDim(offset + i);
        const auto right = rhs.GetDim(i);
        if (left >= 0 && right >= 0 && left != right) {
            return false;
        }
    }
    return true;
}

inline int64_t KnownNumel(const gert::Shape& shape)
{
    if (HasZeroDim(shape)) {
        return 0;
    }
    int64_t numel = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || numel > std::numeric_limits<int64_t>::max() / dim) {
            return -1;
        }
        numel *= dim;
    }
    return numel;
}

inline bool CompatibleQuantShape(const gert::Shape& gamma, const gert::Shape& scale)
{
    if (IsUnknownRank(gamma) || IsUnknownRank(scale)) {
        return true;
    }
    const auto gammaLast = gamma.GetDim(gamma.GetDimNum() - 1);
    const auto scaleLast = scale.GetDim(scale.GetDimNum() - 1);
    const auto gammaNumel = KnownNumel(gamma);
    const auto scaleNumel = KnownNumel(scale);
    return (gammaLast < 0 || scaleLast < 0 || gammaLast == scaleLast) &&
           (gammaNumel < 0 || scaleNumel < 0 || gammaNumel == scaleNumel);
}

// The empty fast path skips tiling; keep its shape relationships here as well.
// Unknown dimensions are deferred until concrete shapes become available.
inline bool CheckInputShapes(const InputShapes& shapes)
{
    constexpr size_t MAX_RANK = 8;
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (shapes[i] == nullptr) {
            if (i < 4) {
                return false;
            }
            continue;
        }
        if (!IsUnknownRank(*shapes[i]) && (shapes[i]->GetDimNum() == 0 || shapes[i]->GetDimNum() > MAX_RANK)) {
            return false;
        }
    }
    if (!CompatibleShape(*shapes[0], *shapes[1]) || !CompatibleShape(*shapes[0], *shapes[2], true) ||
        !CompatibleQuantShape(*shapes[2], *shapes[3])) {
        return false;
    }
    for (size_t i = 4; i < 7; ++i) {
        if (shapes[i] != nullptr && !CompatibleShape(*shapes[3], *shapes[i])) {
            return false;
        }
    }
    return shapes[7] == nullptr || CompatibleShape(*shapes[2], *shapes[7]);
}
} // namespace AddRmsNormQuantEmpty
#endif
