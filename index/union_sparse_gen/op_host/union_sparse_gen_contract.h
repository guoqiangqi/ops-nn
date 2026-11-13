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
// Shared GE attribute order; keep OpDef, L0, InferShape and tiling in sync.
constexpr size_t kBlockShape = 0, kUnionSize = 1, kMaskType = 2, kNumGroups = 3, kMaxLogical = 4, kMaxQ = 5, kMaxKv = 6,
                 kLayout = 7, kSorted = 8, kResidual = 9;
// Public specification and length element sizes, shared by all host entry points.
constexpr size_t kBlockShapeDimensions = 2;
constexpr int64_t kSupportedBlockX = 1, kSupportedBlockY = 128, kSupportedUnionSize = 8;
constexpr int64_t kSparsePatternLayout = 4;
constexpr int64_t kPrefixElementBytes = sizeof(int64_t), kUsedLengthElementBytes = sizeof(int32_t);
enum class MaskType : int64_t { NonCausal = 0, Causal = 1 };
inline bool SupportsMask(int64_t type) { return type == 0 || type == 1; }
inline bool SupportsBlockShape(const int64_t* data, size_t size)
{
    return size == kBlockShapeDimensions && data != nullptr && data[0] == kSupportedBlockX &&
           data[1] == kSupportedBlockY;
}
inline bool SupportsSpec(int64_t x, int64_t y, int64_t w, int64_t mask, int64_t layout, bool sorted, int64_t residual)
{
    return x == kSupportedBlockX && y == kSupportedBlockY && w == kSupportedUnionSize && SupportsMask(mask) &&
           layout == kSparsePatternLayout && sorted && residual == 0;
}
inline bool Attributes(int64_t layout) { return layout == kSparsePatternLayout; }
// A negative descriptor size denotes an absent optional input. Values stay on Device.
inline bool BatchSize(int64_t totalQ, int64_t cuQSize, int64_t usedQSize, int64_t& batch)
{
    if (totalQ < 0) {
        return false;
    }
    if (cuQSize >= 0) {
        if (cuQSize < 1 || cuQSize > std::numeric_limits<int64_t>::max() / kPrefixElementBytes) {
            return false;
        }
        batch = cuQSize - 1;
        return true;
    }
    if (usedQSize < 0 || usedQSize > std::numeric_limits<int64_t>::max() / kUsedLengthElementBytes - 1) {
        return false;
    }
    batch = usedQSize;
    return batch == 0 ? totalQ == 0 : totalQ % batch == 0;
}
// Prefix presence selects variable storage; absent Q prefix requires a fixed slot capacity.
// Effective lengths are device tensor values: callers guarantee the stated bounds;
// the public CPU-metadata entry also checks those values without device readback.
inline bool LengthGeometry(int64_t totalQ, int64_t cuQSize, int64_t usedQSize, int64_t maxQ, int64_t maxKv,
                           int64_t& batch)
{
    if (maxQ < -1 || maxKv < -1 || !BatchSize(totalQ, cuQSize, usedQSize, batch)) {
        return false;
    }
    if (cuQSize >= 0) {
        return true;
    }
    return maxQ > 0 && maxQ <= std::numeric_limits<int32_t>::max() &&
           (batch == 0 ? totalQ == 0 : totalQ / batch == maxQ);
}
inline bool Capacity(int64_t k, int64_t width, int64_t logical, int64_t residual, int64_t& capacity)
{
    if (k <= 0 || width != kSupportedUnionSize || logical <= 0 || logical > std::numeric_limits<int32_t>::max() ||
        residual != 0 || k > std::numeric_limits<int64_t>::max() / width - residual) {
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
