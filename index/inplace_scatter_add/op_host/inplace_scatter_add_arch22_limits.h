/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INPLACE_SCATTER_ADD_ARCH22_LIMITS_H
#define INPLACE_SCATTER_ADD_ARCH22_LIMITS_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include "log/log.h"

namespace Ops::NN {
struct InplaceScatterAddArch22Geometry {
    uint32_t rows = 0;
    uint64_t tail = 0;
    uint32_t indices = 0;
    uint64_t alignedTail = 0;
};

namespace InplaceScatterAddArch22 {
// The kernel stores row indices and source positions in int32_t; the last valid value is count - 1.
constexpr uint64_t MAX_ROW_COUNT = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1;
// The arch22 kernel supports FLOAT and INT32, with 32-byte aligned rows.
constexpr uint64_t ALIGN_ELEMENTS = 8;
// Keep the byte span of each FP32/INT32 buffer representable as int64_t. This also bounds
// alignment and the doubled aligned tail well below UINT64_MAX.
constexpr uint64_t MAX_ELEMENTS = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(int32_t);

template <typename Shape>
inline const char* GetGeometry(const Shape& varShape, const Shape& indicesShape,
                               InplaceScatterAddArch22Geometry& geometry)
{
    if (varShape.GetDimNum() == 0 || indicesShape.GetDimNum() != 1) {
        return "arch22 requires a non-scalar input and one-dimensional indices";
    }
    const auto rows = static_cast<uint64_t>(varShape.GetDim(0));
    const auto indices = static_cast<uint64_t>(indicesShape.GetDim(0));
    if (rows > MAX_ROW_COUNT || indices > MAX_ROW_COUNT) {
        return "arch22 requires the row and index counts to be at most 2147483648 because indices use int32";
    }
    uint64_t tail = 1;
    for (size_t i = 1; i < varShape.GetDimNum(); ++i) {
        const auto dim = varShape.GetDim(i);
        if (dim == 0) {
            tail = 0;
            break;
        }
    }
    if (tail != 0) {
        for (size_t i = 1; i < varShape.GetDimNum(); ++i) {
            const auto dim = static_cast<uint64_t>(varShape.GetDim(i));
            if (dim > MAX_ELEMENTS / tail) {
                return "arch22 requires one row to fit in a signed 64-bit byte span";
            }
            tail *= dim;
        }
    }
    if (tail != 0 && (rows > MAX_ELEMENTS / tail || indices > MAX_ELEMENTS / tail)) {
        return "arch22 requires the input and updates to each fit in a signed 64-bit byte span";
    }
    const uint64_t alignedTail = (tail + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
    geometry = {static_cast<uint32_t>(rows), tail, static_cast<uint32_t>(indices), alignedTail};
    return nullptr;
}

template <typename Shape>
inline std::string ShapeString(const Shape& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(i));
    }
    return result + "]";
}
} // namespace InplaceScatterAddArch22

template <typename Shape>
inline bool CheckInplaceScatterAddArch22Geometry(const Shape& varShape, const Shape& indicesShape, const char* opName,
                                                 const char* paramNames, InplaceScatterAddArch22Geometry& geometry)
{
    const char* reason = InplaceScatterAddArch22::GetGeometry(varShape, indicesShape, geometry);
    if (reason == nullptr) {
        return true;
    }
    const auto actualShapes = InplaceScatterAddArch22::ShapeString(varShape) + ", " +
                              InplaceScatterAddArch22::ShapeString(indicesShape);
    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, paramNames, actualShapes.c_str(), reason);
    return false;
}
} // namespace Ops::NN

#endif // INPLACE_SCATTER_ADD_ARCH22_LIMITS_H
