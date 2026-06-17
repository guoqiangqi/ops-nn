/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file fast_hadamard_quant_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/fast_hadamard_quant_tiling_data.h"

namespace optiling {

constexpr uint32_t MAX_HADAMARD_N = 16384;
constexpr size_t X_IDX = 0;
constexpr size_t SCALES_IDX = 1;
constexpr size_t OFFSETS_IDX = 2;
constexpr size_t ATTR_SCALE = 0;
constexpr size_t ATTR_GROUP_SIZE = 1;
constexpr size_t ATTR_Q_OFFSET = 2;

struct FastHadamardQuantCompileInfo {};

static ge::graphStatus TilingParseForFastHadamardQuant([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Stride into a grouped scale/offset tensor: per-row groups for a 2D [batch, groups] tensor,
// shared (stride 0) for a 1D [groups] or broadcast [1, groups] tensor. Mirrors the pto host
// helper resolve_grouped_quant_config.
static uint32_t GroupStride(const gert::StorageShape* storageShape, uint32_t batch, uint32_t groupsPerRow)
{
    if (storageShape == nullptr) {
        return 0;
    }
    const gert::Shape& shape = storageShape->GetStorageShape();
    size_t dimNum = shape.GetDimNum();
    if (dimNum >= 2 && static_cast<uint32_t>(shape.GetDim(0)) == batch) {
        return groupsPerRow;
    }
    return 0;
}

static ge::graphStatus FastHadamardQuantTilingFunc(gert::TilingContext* context)
{
    FastHadamardQuantTilingData* tiling = context->GetTilingData<FastHadamardQuantTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FastHadamardQuantTilingData), 0, sizeof(FastHadamardQuantTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0, OP_LOGE(context, "aivNum is 0"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(context->GetInputShape(X_IDX) == nullptr, OP_LOGE(context, "x shape is nullptr"),
        return ge::GRAPH_FAILED);
    const gert::Shape& xShape = context->GetInputShape(X_IDX)->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();
    OP_CHECK_IF(dimNum == 0, OP_LOGE(context, "x rank is 0"), return ge::GRAPH_FAILED);

    int64_t totalElems = xShape.GetShapeSize();
    int64_t n = xShape.GetDim(dimNum - 1);
    OP_CHECK_IF(n <= 1 || n > static_cast<int64_t>(MAX_HADAMARD_N) || (n & (n - 1)) != 0,
        OP_LOGE(context, "last dim n=%ld must be a power of two in (2, %u]", n, MAX_HADAMARD_N),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalElems % n != 0, OP_LOGE(context, "total elements not divisible by n"),
        return ge::GRAPH_FAILED);

    uint32_t logN = 0;
    for (int64_t v = n; v > 1; v >>= 1) {
        ++logN;
    }
    uint32_t batch = static_cast<uint32_t>(totalElems / n);

    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* scalePtr = attrs->GetAttrPointer<float>(ATTR_SCALE);
    const int64_t* groupSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_GROUP_SIZE);
    const float* qOffsetPtr = attrs->GetAttrPointer<float>(ATTR_Q_OFFSET);

    const gert::StorageShape* scalesShape = context->GetOptionalInputShape(SCALES_IDX);
    const gert::StorageShape* offsetsShape = context->GetOptionalInputShape(OFFSETS_IDX);

    // Resolve group size: explicit attr wins; else infer from group_scales last dim; else whole row.
    uint32_t groupSize = static_cast<uint32_t>(n);
    if (groupSizePtr != nullptr && *groupSizePtr > 0) {
        groupSize = static_cast<uint32_t>(*groupSizePtr);
    } else if (scalesShape != nullptr) {
        const gert::Shape& s = scalesShape->GetStorageShape();
        size_t sd = s.GetDimNum();
        int64_t gpr = s.GetDim(sd - 1);
        OP_CHECK_IF(gpr <= 0 || n % gpr != 0, OP_LOGE(context, "group_scales last dim must divide n"),
            return ge::GRAPH_FAILED);
        groupSize = static_cast<uint32_t>(n / gpr);
    }
    OP_CHECK_IF(groupSize == 0 || (static_cast<int64_t>(groupSize) & 1) != 0 || n % groupSize != 0,
        OP_LOGE(context, "group_size=%u must be an even divisor of n", groupSize), return ge::GRAPH_FAILED);

    uint32_t groupsPerRow = static_cast<uint32_t>(n) / groupSize;

    tiling->batch = batch;
    tiling->n = static_cast<uint32_t>(n);
    tiling->logN = logN;
    tiling->groupSize = groupSize;
    tiling->scaleGroupStride = GroupStride(scalesShape, batch, groupsPerRow);
    tiling->offsetGroupStride = GroupStride(offsetsShape, batch, groupsPerRow);
    tiling->scale = (scalePtr != nullptr) ? *scalePtr : 1.0f;
    tiling->qOffset = (qOffsetPtr != nullptr) ? *qOffsetPtr : 0.0f;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    uint32_t blockDim = (batch < aivNum) ? batch : aivNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FastHadamardQuant).Tiling(FastHadamardQuantTilingFunc).TilingParse<FastHadamardQuantCompileInfo>(
    TilingParseForFastHadamardQuant);
} // namespace optiling
