/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_CONTRACT_H
#define UNION_SPARSE_GEN_CONTRACT_H
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <cstdint>
#include <limits>

namespace UnionSparseGenContract {
// The first seven GE attrs are internal geometry and the original block attrs.
constexpr size_t kMaxQ = 7, kMaxKv = 8, kLayout = 9, kSorted = 10, kResidual = 11;
inline bool Attributes(int64_t maxQ, int64_t maxKv, int64_t layout) { return maxQ >= -1 && maxKv >= -1 && layout == 4; }
inline bool Capacity(int64_t k, int64_t width, int64_t logical, int64_t residual, int64_t& capacity)
{
    if (k <= 0 || (width != 8 && width != 16 && width != 32) || logical <= 0 ||
        logical > std::numeric_limits<int32_t>::max() || (residual != 0 && residual != 1) ||
        k > std::numeric_limits<int64_t>::max() / width - residual) {
        return false;
    }
    capacity = std::min(width * (k + residual), logical);
    return true;
}
inline bool OutputFits(int64_t heads, int64_t groups, int64_t capacity, int64_t y)
{
    int64_t bytes = sizeof(int32_t);
    for (int64_t factor : {heads, groups, capacity, y}) {
        if (factor < 0 || (factor && bytes > std::numeric_limits<int64_t>::max() / factor)) {
            return false;
        }
        bytes *= factor;
    }
    return true;
}
inline bool InputFits(int64_t heads, int64_t totalQ, int64_t topK) { return OutputFits(heads, totalQ, topK, 1); }
} // namespace UnionSparseGenContract
#endif
