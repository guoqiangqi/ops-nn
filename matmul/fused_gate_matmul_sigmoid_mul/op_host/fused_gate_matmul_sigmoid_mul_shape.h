/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <limits>
#include "exe_graph/runtime/shape.h"

namespace FGM {
constexpr int64_t MAX_N = 128;
constexpr int64_t MAX_K = 65535;
constexpr int64_t MAX_DIM = std::numeric_limits<uint32_t>::max();

inline bool CanMatch(int64_t a, int64_t b) { return a == b || a == -1 || b == -1; }

inline bool CheckConcreteShapes(const gert::Shape& x, const gert::Shape& weight, const gert::Shape& attention)
{
    if (x.GetDimNum() != 2 || weight.GetDimNum() != 2 || attention.GetDimNum() != 3) {
        return false;
    }
    const int64_t m = x.GetDim(0);
    const int64_t k = x.GetDim(1);
    const int64_t n = weight.GetDim(0);
    const int64_t d = attention.GetDim(2);
    if (m < 0 || m > MAX_DIM || k < 0 || k > MAX_K || n < 0 || n > MAX_N || d < 0 || d > MAX_DIM ||
        weight.GetDim(1) != k || attention.GetDim(0) != m || attention.GetDim(1) != n) {
        return false;
    }
    constexpr int64_t maxBf16Elements = std::numeric_limits<int64_t>::max() / 2;
    return d == 0 || m * n <= maxBf16Elements / d;
}
} // namespace FGM
