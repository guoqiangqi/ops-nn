/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_PLAN_H
#define INDEX_PUT_V2_GLOBAL_SORT_PLAN_H
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include "../op_kernel/arch35/index_put_v2_tiling_data.h"
#include "../../sort_lib/op_host/arch35/sort_lib_tiling.h"
namespace IndexPutV2 {
namespace GlobalSortPlan {
enum class Status { SUPPORTED, INVALID, UNSUPPORTED, RESOURCE_ERROR };
using Shape = std::vector<int64_t>;
constexpr uint64_t MAX_ADDRESS = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
inline bool Mul(uint64_t a, uint64_t b, uint64_t& out)
{
    if (b != 0 && a > MAX_ADDRESS / b)
        return false;
    out = a * b;
    return true;
}
inline bool Add(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a > MAX_ADDRESS || b > MAX_ADDRESS - a)
        return false;
    out = a + b;
    return true;
}
inline bool Product(const Shape& shape, uint64_t& n)
{
    n = 1;
    for (auto dim : shape) {
        if (dim < 0 || !Mul(n, static_cast<uint64_t>(dim), n))
            return false;
    }
    return true;
}
inline bool Reserve(uint64_t bytes, uint64_t& next, uint64_t& offset)
{
    uint64_t end;
    offset = next;
    if (!Add(next, bytes, end) || !Add(end, 127, end))
        return false;
    next = end / 128 * 128;
    return true;
}
// Direct IndexPutV2 requires materialized indices of a common shape, and materialized values.
inline Status Metadata(const Shape& self, const Shape& value, const Shape& mask, const std::vector<Shape>& indices,
                       uint32_t valueBytes, IndexPutV2GlobalSortTilingData& td)
{
    if (self.empty() || self.size() > 8 || mask.size() != self.size())
        return Status::INVALID;
    Shape axes, unindexed;
    for (size_t d = 0; d < self.size(); ++d) {
        const int64_t flag = mask[d];
        if (flag != 0 && flag != 1)
            return Status::INVALID;
        (flag ? axes : unindexed).push_back(d);
    }
    if (axes.empty() || axes.size() != indices.size() || indices[0].size() > 8)
        return Status::INVALID;
    for (const auto& shape : indices)
        if (shape != indices[0])
            return Status::UNSUPPORTED;
    uint64_t n, m, a = 1, bytes;
    if (!Product(self, n) || !Product(indices[0], m) || !Mul(n, valueBytes, bytes))
        return Status::RESOURCE_ERROR;
    Shape selfStride(self.size(), 1);
    uint64_t stride = 1;
    for (size_t d = self.size(); d-- > 0;) {
        selfStride[d] = stride;
        if (!Mul(stride, self[d], stride))
            return Status::RESOURCE_ERROR;
    }
    uint64_t lmax = 0;
    for (size_t j = 0; j < axes.size(); ++j) {
        auto d = axes[j];
        if (self[d] == 0 && m != 0)
            return Status::INVALID;
        td.indexedSize[j] = self[d];
        td.indexedSelfStride[j] = selfStride[d];
        uint64_t term;
        if (self[d] && (!Mul(self[d] - 1, selfStride[d], term) || !Add(lmax, term, lmax)))
            return Status::RESOURCE_ERROR;
    }
    for (size_t u = 0; u < unindexed.size(); ++u) {
        auto d = unindexed[u];
        td.sliceSize[u] = self[d];
        td.sliceSelfStride[u] = selfStride[d];
        if (!Mul(a, self[d], a))
            return Status::RESOURCE_ERROR;
    }
    const bool adjacent = axes.back() - axes.front() + 1 == static_cast<int64_t>(axes.size());
    Shape expected;
    std::vector<int64_t> sliceValueAxis(unindexed.size());
    size_t insertion = 0;
    if (!adjacent)
        expected = indices[0];
    for (size_t d = 0, u = 0; d < self.size(); ++d) {
        if (adjacent && d == static_cast<size_t>(axes[0])) {
            insertion = expected.size();
            expected.insert(expected.end(), indices[0].begin(), indices[0].end());
        }
        if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
            sliceValueAxis[u++] = expected.size();
            expected.push_back(self[d]);
        }
    }
    // Scalar indices introduce no dimension; p is always zero in that case.
    if (value != expected)
        return Status::UNSUPPORTED;
    Shape valueStride(value.size(), 1);
    stride = 1;
    for (size_t d = value.size(); d-- > 0;) {
        valueStride[d] = stride;
        if (!Mul(stride, value[d], stride))
            return Status::RESOURCE_ERROR;
    }
    uint64_t updates;
    if (!Mul(m, a, updates) || updates != stride || !Mul(updates, valueBytes, bytes))
        return Status::RESOURCE_ERROR;
    for (size_t u = 0; u < unindexed.size(); ++u)
        td.sliceValueStride[u] = valueStride[sliceValueAxis[u]];
    td.indexedValueStride = indices[0].empty() ? 0 : valueStride[insertion + indices[0].size() - 1];
    td.selfNumel = n;
    td.valueNumel = updates;
    td.m = m;
    td.a = a;
    td.indexedDims = axes.size();
    td.sliceDims = unindexed.size();
    td.keyBytes = lmax <= INT32_MAX ? 4 : 8;
    td.permBytes = m <= (1ULL << 30) ? 4 : 8;
    return Status::SUPPORTED;
}
inline Status Workspace(IndexPutV2GlobalSortTilingData& td, uint64_t sortBytes, bool accumulate, uint64_t limit)
{
    uint64_t next = 0, ignored, bytes;
    const uint64_t slots = accumulate && td.rows > 1 ? 2ULL * td.rows : 0;
    if (!Reserve(sortBytes, next, ignored) || !Mul(td.m, td.keyBytes, bytes) || !Reserve(bytes, next, td.wsLinear) ||
        !Reserve(bytes, next, td.wsSorted) || !Mul(td.m, td.permBytes, bytes) || !Reserve(bytes, next, td.wsPerm) ||
        !Mul(slots, 128, bytes) || !Reserve(bytes, next, td.wsEdgeMeta))
        return Status::RESOURCE_ERROR;
    uint64_t pitch = 0;
    if (!Mul(td.a, 4, bytes) || !Reserve(bytes, pitch, ignored))
        return Status::RESOURCE_ERROR;
    td.edgeSlotPitch = slots ? pitch : 0;
    if (!Mul(slots, td.edgeSlotPitch, bytes) || !Reserve(bytes, next, td.wsEdgeSum))
        return Status::RESOURCE_ERROR;
    td.userWorkspaceBytes = next;
    return next <= limit ? Status::SUPPORTED : Status::RESOURCE_ERROR;
}
inline uint64_t CeilDiv(uint64_t n, uint64_t d) { return n / d + (n % d != 0); }
inline uint64_t Phase3UbBytes(uint32_t h, uint32_t t, uint32_t keyBytes, uint32_t permBytes, uint32_t valueBytes)
{
    const auto align = [](uint64_t n) { return (n + 31) / 32 * 32; };
    return align(uint64_t(h) * keyBytes) + align(uint64_t(h) * permBytes) + align(uint64_t(t) * valueBytes) +
           align(uint64_t(t) * 4);
}
// Shared, device-independent candidate search: host UT exercises the exact production plan.
inline Status SelectPlan(IndexPutV2GlobalSortTilingData& td, uint32_t cores, uint64_t usableUb, uint64_t sortBytes,
                         bool accumulate, uint32_t valueBytes, uint64_t workspaceLimit)
{
    if (!cores || !td.m || !td.a)
        return Status::INVALID;
    for (uint32_t q = std::min<uint64_t>(cores, td.m); q; --q) {
        const uint64_t rb = CeilDiv(td.m, q);
        if (CeilDiv(td.m, rb) != q)
            continue;
        // V2 assigns all A columns to one row core; T3 only controls its UB loop.
        for (uint32_t t = std::min<uint64_t>(td.a, 1024); t; t /= 2) {
            for (uint32_t h = std::min<uint64_t>(rb, 256); h; h /= 2) {
                if (Phase3UbBytes(h, t, td.keyBytes, td.permBytes, valueBytes) > usableUb)
                    continue;
                td.rows = q;
                td.cols = 1;
                if (Workspace(td, sortBytes, accumulate, workspaceLimit) != Status::SUPPORTED)
                    continue;
                td.rowBlockFactor = rb;
                td.rowTailBlockFactor = td.m - (q - 1) * rb;
                td.colBlockFactor = td.a;
                td.colTailBlockFactor = td.a;
                td.indicesFactor = h;
                td.ubFactor = t;
                return Status::SUPPORTED;
            }
        }
    }
    return Status::RESOURCE_ERROR;
}
// Platform-independent full plan shared by API preflight and runtime host tiling.
// The callback is injectable so UB/SortLib failures can be tested without a device.
template <typename SortPlanner>
inline Status Resources(IndexPutV2GlobalSortTilingData& td, uint32_t cores, uint64_t ub, uint64_t systemWorkspace,
                        bool accumulate, uint32_t valueBytes, uint32_t& blocks, uint64_t& localMemory,
                        SortPlanner sortPlanner)
{
    constexpr uint64_t fixedUb = 512;
    if (!cores || ub <= fixedUb + SortLib::DCACHE_SIZE || systemWorkspace > SIZE_MAX)
        return Status::RESOURCE_ERROR;
    blocks = std::max<uint64_t>(1, std::min<uint64_t>(cores, CeilDiv(uint64_t(td.selfNumel) * valueBytes, 1024)));
    localMemory = 1536;
    if (!td.m || !td.a)
        return Status::SUPPORTED;
    auto sort = sortPlanner(td.m, cores, ub - fixedUb, td.keyBytes, td.permBytes, td.permBytes == 4,
                            td.keyBytes == 4 ? ge::DT_INT32 : ge::DT_INT64);
    if (sort.errCode || !sort.numTileData || !sort.tileCount || sort.workspaceBytes < 0 ||
        uint64_t(sort.numTileData) * sort.tileCount < uint64_t(td.m) || !sort.coreNumNeed || sort.coreNumNeed > cores)
        return Status::RESOURCE_ERROR;
    td.numTileData = sort.numTileData;
    td.tileCount = sort.tileCount;
    td.activeCores = sort.activeCores;
    td.tmpUbSize = sort.tmpUbSize;
    td.isSingleCore = sort.isSingleCore;
    localMemory = ub - fixedUb - SortLib::DCACHE_SIZE;
    const auto status = SelectPlan(td, cores, localMemory, sort.workspaceBytes, accumulate, valueBytes,
                                   SIZE_MAX - systemWorkspace);
    if (status != Status::SUPPORTED)
        return status;
    const uint32_t phase1Cores = std::min<uint64_t>(cores, CeilDiv(td.m, 1024));
    blocks = std::max({sort.coreNumNeed, td.rows, phase1Cores});
    return Status::SUPPORTED;
}
inline Status Resources(IndexPutV2GlobalSortTilingData& td, uint32_t cores, uint64_t ub, uint64_t systemWorkspace,
                        bool accumulate, uint32_t valueBytes, uint32_t& blocks, uint64_t& localMemory)
{
    return Resources(
        td, cores, ub, systemWorkspace, accumulate, valueBytes, blocks, localMemory,
        [](int64_t m, uint32_t ncores, uint64_t available, uint32_t key, uint32_t perm, bool safe, ge::DataType dtype) {
            return SortLib::SortTilingCompute(m, ncores, available, key, perm, safe, dtype);
        });
}
// Infer only the normalized shapes: no allocation, broadcast kernel, or tensor mutation in preflight.
inline Status BroadcastMetadata(const Shape& self, const Shape& value, const Shape& mask,
                                const std::vector<Shape>& indices, uint32_t bytes, IndexPutV2GlobalSortTilingData& td)
{
    if (indices.empty() || self.empty() || mask.size() != self.size())
        return Status::INVALID;
    Shape broadcast;
    for (const auto& shape : indices) {
        if (shape.size() > 8)
            return Status::INVALID;
        if (broadcast.size() < shape.size())
            broadcast.insert(broadcast.begin(), shape.size() - broadcast.size(), 1);
        for (size_t i = 0; i < shape.size(); ++i) {
            auto& dim = broadcast[broadcast.size() - shape.size() + i];
            if (shape[i] < 0 || (dim != 1 && shape[i] != 1 && dim != shape[i]))
                return Status::INVALID;
            if (dim == 1)
                dim = shape[i];
        }
    }
    Shape axes;
    for (size_t d = 0; d < mask.size(); ++d) {
        if (mask[d] != 0 && mask[d] != 1)
            return Status::INVALID;
        if (mask[d])
            axes.push_back(d);
    }
    if (axes.size() != indices.size())
        return Status::INVALID;
    const bool adjacent = axes.back() - axes.front() + 1 == int64_t(axes.size());
    Shape expected;
    if (!adjacent)
        expected = broadcast;
    for (size_t d = 0; d < self.size(); ++d) {
        if (adjacent && int64_t(d) == axes.front())
            expected.insert(expected.end(), broadcast.begin(), broadcast.end());
        if (!mask[d])
            expected.push_back(self[d]);
    }
    if (value.size() > expected.size())
        return Status::INVALID;
    for (size_t d = 0; d < value.size(); ++d)
        if (value[d] != 1 && value[d] != expected[expected.size() - value.size() + d])
            return Status::INVALID;
    return Metadata(self, expected, mask, std::vector<Shape>(indices.size(), broadcast), bytes, td);
}
} // namespace GlobalSortPlan
} // namespace IndexPutV2
#endif
