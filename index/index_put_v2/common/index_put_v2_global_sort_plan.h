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
#include "graph/types.h"
#include "op_common/op_host/util/op_const_def.h"
#include "../op_kernel/arch35/index_put_v2_tiling_data.h"

namespace IndexPutV2 {
namespace GlobalSortPlan {
constexpr uint32_t GLOBAL_SORT_MAX_DIMS = 8;
constexpr uint32_t INT32_BYTES = sizeof(int32_t);
constexpr uint32_t INT64_BYTES = sizeof(int64_t);
constexpr int64_t PERM_INT32_COUNT_LIMIT = 1LL << 30;
constexpr uint64_t SIMD_SLICE_THRESHOLD_BYTES = 256;
constexpr uint32_t GLOBAL_SORT_PHASE3_SIMD = 0;
constexpr uint32_t GLOBAL_SORT_PHASE3_SIMT = 1;

enum class Status { SUPPORTED, INVALID, UNSUPPORTED, RESOURCE_ERROR };
using Shape = std::vector<int64_t>;
constexpr uint64_t MAX_ADDRESS = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

inline Status Failure(Status status, const char* message, const char** reason)
{
    if (reason != nullptr) {
        *reason = message;
    }
    return status;
}

inline bool IsSupportedPlatform(NpuArch arch)
{
    return arch == Ops::Base::DAV_3510 || arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202;
}
inline uint32_t ValueBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT64:
            return INT64_BYTES;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return INT32_BYTES;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1;
        default:
            return 0;
    }
}
inline bool IsSupportedDtype(ge::DataType dtype, bool /*accumulate*/) { return ValueBytes(dtype) != 0; }
inline uint32_t AccumulationBytes(uint32_t valueBytes)
{
    // Among supported dtypes only FP16/BF16 are 16-bit; all other types accumulate at native width.
    return valueBytes == 2 ? sizeof(float) : valueBytes;
}
inline bool Mul(uint64_t left, uint64_t right, uint64_t& result)
{
    if (left > MAX_ADDRESS || (right != 0 && left > MAX_ADDRESS / right)) {
        return false;
    }
    result = left * right;
    return true;
}
inline bool Add(uint64_t left, uint64_t right, uint64_t& result)
{
    if (left > MAX_ADDRESS || right > MAX_ADDRESS - left) {
        return false;
    }
    result = left + right;
    return true;
}
inline bool Product(const Shape& shape, uint64_t& elements)
{
    elements = 1;
    for (auto dim : shape) {
        if (dim < 0 || !Mul(elements, static_cast<uint64_t>(dim), elements)) {
            return false;
        }
    }
    return true;
}
inline uint64_t CeilDiv(uint64_t value, uint64_t divisor) { return value / divisor + (value % divisor != 0); }

// Normalized values layout for host-side contract validation.
inline Status BuildValueShape(const Shape& self, const Shape& mask, const Shape& indexShape, Shape& expected,
                              Shape* sliceValueAxes = nullptr, size_t* indexInsertion = nullptr,
                              const char** reason = nullptr)
{
    if (self.empty() || self.size() > GLOBAL_SORT_MAX_DIMS || self.size() != mask.size() ||
        indexShape.size() > GLOBAL_SORT_MAX_DIMS) {
        return Failure(Status::INVALID, "self/mask/index rank is invalid", reason);
    }
    Shape indexedAxes;
    for (size_t axis = 0; axis < self.size(); ++axis) {
        if (self[axis] < 0 || (mask[axis] != 0 && mask[axis] != 1)) {
            return Failure(Status::INVALID, "negative self dimension or mask outside 0/1", reason);
        }
        if (mask[axis]) {
            indexedAxes.push_back(axis);
        }
    }
    if (indexedAxes.empty() || std::any_of(indexShape.begin(), indexShape.end(), [](int64_t dim) { return dim < 0; })) {
        return Failure(Status::INVALID, "missing indexed axis or negative index dimension", reason);
    }
    const bool adjacent = indexedAxes.back() - indexedAxes.front() + 1 == static_cast<int64_t>(indexedAxes.size());
    expected.clear();
    if (sliceValueAxes != nullptr) {
        sliceValueAxes->clear();
    }
    if (indexInsertion != nullptr) {
        *indexInsertion = 0;
    }
    if (!adjacent) {
        expected = indexShape;
    }
    for (size_t axis = 0; axis < self.size(); ++axis) {
        if (adjacent && axis == static_cast<size_t>(indexedAxes.front())) {
            if (indexInsertion != nullptr) {
                *indexInsertion = expected.size();
            }
            expected.insert(expected.end(), indexShape.begin(), indexShape.end());
        }
        if (!mask[axis]) {
            if (sliceValueAxes != nullptr) {
                sliceValueAxes->push_back(expected.size());
            }
            expected.push_back(self[axis]);
        }
    }
    return Status::SUPPORTED;
}

inline Status BuildStrides(const Shape& shape, Shape& strides, const char** reason)
{
    strides.resize(shape.size());
    uint64_t stride = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
        strides[axis] = stride;
        if (shape[axis] < 0 || !Mul(stride, shape[axis], stride)) {
            return Failure(Status::RESOURCE_ERROR, "contiguous stride exceeds signed 64-bit addressing", reason);
        }
    }
    return Status::SUPPORTED;
}

inline Status BuildAddressMetadata(const Shape& self, const Shape& value, const Shape& mask, const Shape& indexShape,
                                   const Shape& sliceValueAxes, size_t indexInsertion,
                                   IndexPutV2GlobalSortTilingData& plan, const char** reason)
{
    Shape selfStrides, valueStrides;
    auto status = BuildStrides(self, selfStrides, reason);
    if (status != Status::SUPPORTED) {
        return status;
    }
    status = BuildStrides(value, valueStrides, reason);
    if (status != Status::SUPPORTED) {
        return status;
    }
    uint64_t sliceElements = 1;
    for (size_t axis = 0; axis < self.size(); ++axis) {
        if (mask[axis]) {
            if (self[axis] == 0 && plan.m != 0) {
                return Failure(Status::INVALID, "nonempty indices address a zero-sized indexed axis", reason);
            }
            plan.indexedSize[plan.indexedDims] = self[axis];
            plan.indexedSelfStride[plan.indexedDims++] = selfStrides[axis];
        } else {
            plan.sliceSize[plan.sliceDims] = self[axis];
            plan.sliceSelfStride[plan.sliceDims] = selfStrides[axis];
            plan.sliceValueStride[plan.sliceDims] = valueStrides[sliceValueAxes[plan.sliceDims]];
            ++plan.sliceDims;
            if (!Mul(sliceElements, self[axis], sliceElements)) {
                return Failure(Status::RESOURCE_ERROR, "slice element count overflow", reason);
            }
        }
    }
    plan.a = sliceElements;
    plan.indexedValueStride = indexShape.empty() ? 0 : valueStrides[indexInsertion + indexShape.size() - 1];
    return Status::SUPPORTED;
}

inline Status CheckAddressBounds(const IndexPutV2GlobalSortTilingData& plan, uint32_t valueBytes,
                                 uint64_t& maxLinearIndex, const char** reason)
{
    uint64_t bytes = 0, updates = 0;
    if (!valueBytes || !Mul(plan.selfNumel, valueBytes, bytes) || !Mul(plan.m, plan.a, updates) ||
        updates != static_cast<uint64_t>(plan.valueNumel) || !Mul(updates, valueBytes, bytes)) {
        return Failure(Status::RESOURCE_ERROR, "tensor/update byte size exceeds signed 64-bit addressing", reason);
    }
    maxLinearIndex = 0;
    for (uint32_t axis = 0; axis < plan.indexedDims; ++axis) {
        uint64_t term = 0;
        if (plan.indexedSize[axis] && (!Mul(plan.indexedSize[axis] - 1, plan.indexedSelfStride[axis], term) ||
                                       !Add(maxLinearIndex, term, maxLinearIndex))) {
            return Failure(Status::RESOURCE_ERROR, "linear key upper bound overflow", reason);
        }
    }
    if (!plan.m || !plan.a) {
        return Status::SUPPORTED;
    }
    uint64_t selfOffset = maxLinearIndex, valueOffset = 0;
    if (!Mul(plan.m - 1, plan.indexedValueStride, valueOffset)) {
        return Failure(Status::RESOURCE_ERROR, "indexed values offset overflow", reason);
    }
    for (uint32_t axis = 0; axis < plan.sliceDims; ++axis) {
        uint64_t term = 0;
        if (!Mul(plan.sliceSize[axis] - 1, plan.sliceSelfStride[axis], term) || !Add(selfOffset, term, selfOffset) ||
            !Mul(plan.sliceSize[axis] - 1, plan.sliceValueStride[axis], term) || !Add(valueOffset, term, valueOffset)) {
            return Failure(Status::RESOURCE_ERROR, "slice address upper bound overflow", reason);
        }
    }
    if (selfOffset >= static_cast<uint64_t>(plan.selfNumel) || valueOffset >= static_cast<uint64_t>(plan.valueNumel)) {
        return Failure(Status::INVALID, "F/G address exceeds the normalized tensor", reason);
    }
    return Status::SUPPORTED;
}
inline void ChooseSortTypes(uint64_t maxLinearIndex, IndexPutV2GlobalSortTilingData& plan)
{
    plan.keyBytes = maxLinearIndex <= INT32_MAX ? INT32_BYTES : INT64_BYTES;
    plan.permBytes = plan.m <= PERM_INT32_COUNT_LIMIT ? INT32_BYTES : INT64_BYTES;
}
inline Status ChoosePhase3Mode(const Shape& self, const Shape& mask, uint32_t valueBytes,
                               IndexPutV2GlobalSortTilingData& plan, const char** reason = nullptr)
{
    uint64_t sliceBytes = 0;
    if (!Mul(plan.a, valueBytes, sliceBytes)) {
        return Failure(Status::RESOURCE_ERROR, "slice byte size overflow", reason);
    }
    const auto first = std::find(mask.begin(), mask.end(), 1);
    const auto last = std::find(mask.rbegin(), mask.rend(), 1).base();
    bool simd = plan.m > 1 && sliceBytes > SIMD_SLICE_THRESHOLD_BYTES && first != mask.end() && last != mask.end();
    if (simd) {
        simd = std::all_of(first, last, [](int64_t flag) { return flag == 1; });
        for (size_t axis = 0; axis < static_cast<size_t>(first - mask.begin()); ++axis) {
            simd = simd && self[axis] == 1;
        }
    }
    plan.phase3Mode = simd ? GLOBAL_SORT_PHASE3_SIMD : GLOBAL_SORT_PHASE3_SIMT;
    return Status::SUPPORTED;
}

// This shared layer validates normalized metadata only. SortLib/UB/workspace planning belongs to host tiling.
inline Status Metadata(const Shape& self, const Shape& value, const Shape& mask, const std::vector<Shape>& indices,
                       uint32_t valueBytes, IndexPutV2GlobalSortTilingData& plan, const char** reason = nullptr)
{
    plan = {};
    if (reason != nullptr) {
        *reason = "";
    }
    if (indices.empty()) {
        return Failure(Status::INVALID, "missing indices", reason);
    }
    Shape expected, sliceValueAxes;
    size_t indexInsertion = 0;
    auto status = BuildValueShape(self, mask, indices.front(), expected, &sliceValueAxes, &indexInsertion, reason);
    if (status != Status::SUPPORTED) {
        return status;
    }
    if (static_cast<size_t>(std::count(mask.begin(), mask.end(), 1)) != indices.size()) {
        return Failure(Status::INVALID, "mask/indices count mismatch", reason);
    }
    for (const auto& shape : indices) {
        if (shape != indices.front()) {
            return Failure(Status::UNSUPPORTED, "indices must be materialized to a common shape", reason);
        }
    }
    if (value != expected) {
        return Failure(Status::UNSUPPORTED, "values must match the normalized mask/index layout", reason);
    }
    uint64_t selfElements = 0, indexCount = 0, valueElements = 0;
    if (!Product(self, selfElements) || !Product(indices.front(), indexCount) || !Product(value, valueElements)) {
        return Failure(Status::RESOURCE_ERROR, "normalized tensor element count overflow", reason);
    }
    plan.selfNumel = selfElements;
    plan.valueNumel = valueElements;
    plan.m = indexCount;
    status = BuildAddressMetadata(self, value, mask, indices.front(), sliceValueAxes, indexInsertion, plan, reason);
    if (status != Status::SUPPORTED) {
        return status;
    }
    uint64_t maxLinearIndex = 0;
    status = CheckAddressBounds(plan, valueBytes, maxLinearIndex, reason);
    if (status != Status::SUPPORTED) {
        return status;
    }
    ChooseSortTypes(maxLinearIndex, plan);
    return ChoosePhase3Mode(self, mask, valueBytes, plan, reason);
}
} // namespace GlobalSortPlan
} // namespace IndexPutV2
#endif
