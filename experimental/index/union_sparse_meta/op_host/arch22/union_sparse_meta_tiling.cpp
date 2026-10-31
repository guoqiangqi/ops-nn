/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "register/op_impl_registry.h"
#include "op_host/tiling_util.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/union_sparse_meta_tiling_data.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <initializer_list>

namespace optiling {
namespace {
constexpr char kOpName[] = "UnionSparseMeta";
constexpr int64_t kRequiredBlockX = 1;
constexpr uint64_t kWorkspaceAlign = 512U;

bool ProductFitsInt32(std::initializer_list<int64_t> values)
{
    int64_t product = 1;
    for (const int64_t value : values) {
        if (value < 0 || (value != 0 && product > std::numeric_limits<int32_t>::max() / value)) {
            return false;
        }
        product *= value;
    }
    return true;
}

ge::graphStatus GetAttrInt(const gert::TilingContext* context, size_t index, const char* name, int64_t& value)
{
    const auto* attrs = context->GetAttrs();
    const int64_t* ptr = attrs->GetAttrPointer<int64_t>(index);
    if (ptr == nullptr) {
        OP_LOGE(kOpName, "attribute %s is null", name);
        return ge::GRAPH_FAILED;
    }
    value = *ptr;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateInputs(const gert::TilingContext* context, int64_t blockX, int64_t blockY,
    int64_t unionSize, bool isCausal, int64_t capacity, int64_t numGroups, int64_t maxLogicalBlocks)
{
    if (blockX != kRequiredBlockX || (blockY != 8 && blockY != 16 && blockY != 128) ||
        (unionSize != 8 && unionSize != 16 && unionSize != 32) || !isCausal) {
        OP_LOGE(kOpName, "unsupported attributes blockX=%ld blockY=%ld unionSize=%ld isCausal=%d", blockX,
            blockY, unionSize, static_cast<int32_t>(isCausal));
        return ge::GRAPH_FAILED;
    }
    if (numGroups < 0 || maxLogicalBlocks <= 0 || capacity <= 0) {
        OP_LOGE(kOpName, "numGroups/maxLogicalBlocks/capacity must be valid");
        return ge::GRAPH_FAILED;
    }
    const auto* sparseShape = context->GetInputShape(0);
    const auto* countShape = context->GetInputShape(1);
    const auto* qShape = context->GetInputShape(2);
    const auto* kvShape = context->GetInputShape(3);
    if (sparseShape == nullptr || countShape == nullptr || qShape == nullptr || kvShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& sd = sparseShape->GetStorageShape();
    const auto& cd = countShape->GetStorageShape();
    if (sd.GetDimNum() != 3 || cd.GetDimNum() != 2 || qShape->GetStorageShape().GetDimNum() != 1 ||
        kvShape->GetStorageShape().GetDimNum() != 1 || cd.GetDim(0) != sd.GetDim(0) ||
        cd.GetDim(1) != sd.GetDim(1) || qShape->GetStorageShape().GetDim(0) != kvShape->GetStorageShape().GetDim(0)) {
        OP_LOGE(kOpName, "invalid input shapes");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 4; i <= 5; ++i) {
        if (context->GetOptionalInputDesc(i) == nullptr) {
            continue;
        }
        const auto* shape = context->GetOptionalInputShape(i);
        if (shape == nullptr || shape->GetStorageShape().GetDimNum() != 1 ||
            shape->GetStorageShape().GetDim(0) != qShape->GetStorageShape().GetDim(0) - 1) {
            OP_LOGE(kOpName, "optional sequence input has invalid shape");
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t topK = sd.GetDim(2);
    if (topK <= 0 || !ProductFitsInt32({sd.GetDim(0), sd.GetDim(1), topK}) ||
        !ProductFitsInt32({sd.GetDim(0), numGroups, capacity, blockY}) ||
        !ProductFitsInt32({maxLogicalBlocks, blockY}) ||
        capacity < std::min(unionSize * topK, maxLogicalBlocks)) {
        OP_LOGE(kOpName, "input or output product exceeds A2/A3 int32 constraints");
        return ge::GRAPH_FAILED;
    }
    if (capacity > std::numeric_limits<int64_t>::max() / blockY) {
        OP_LOGE(kOpName, "mask dimension overflows int64");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingUnionSparseMeta(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* blockX = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* blockY = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* unionSize = attrs->GetAttrPointer<int64_t>(2);
    const bool* causal = attrs->GetAttrPointer<bool>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockX);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockY);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, causal);
    int64_t capacity = 0;
    int64_t numGroups = 0;
    int64_t maxLogicalBlocks = 0;
    if (GetAttrInt(context, 4, "max_union_sparse_count", capacity) != ge::GRAPH_SUCCESS ||
        GetAttrInt(context, 5, "num_q_union_groups", numGroups) != ge::GRAPH_SUCCESS ||
        GetAttrInt(context, 6, "max_logical_blocks", maxLogicalBlocks) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateInputs(context, *blockX, *blockY, *unionSize, *causal, capacity, numGroups, maxLogicalBlocks) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize == 0) {
        OP_LOGE(kOpName, "target AIV/UB resource is unavailable");
        return ge::GRAPH_FAILED;
    }
    const auto* sparseShape = context->GetInputShape(0);
    const auto* qShape = context->GetInputShape(2);
    const int64_t heads = sparseShape->GetStorageShape().GetDim(0);
    const int64_t totalQ = sparseShape->GetStorageShape().GetDim(1);
    const int64_t topK = sparseShape->GetStorageShape().GetDim(2);
    const int64_t batch = qShape->GetStorageShape().GetDim(0) - 1;
    const int64_t totalWork = heads * numGroups;
    const int64_t usedCore = std::max<int64_t>(1, std::min(coreNum, std::max<int64_t>(1, totalWork)));
    const int64_t workPerCore = totalWork / usedCore;
    const int64_t workTail = totalWork % usedCore;
    auto* tiling = context->GetTilingData<UnionSparseMetaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK) {
        return ge::GRAPH_FAILED;
    }
    tiling->batchSize = batch;
    tiling->headCount = heads;
    tiling->totalQ = totalQ;
    tiling->topK = topK;
    tiling->numGroups = numGroups;
    tiling->maxLogicalBlocks = maxLogicalBlocks;
    tiling->unionCapacity = capacity;
    tiling->unionSize = *unionSize;
    tiling->blockY = *blockY;
    tiling->usedCoreNum = usedCore;
    tiling->workPerCore = workPerCore;
    tiling->workTail = workTail;
    tiling->blockMaskCapacity = 0;
    tiling->blockMaskChunks = 0;
    tiling->useInt32 = 0;
    tiling->threadNum = 1;
    tiling->hasSeqUsedQ = context->GetOptionalInputDesc(4) != nullptr ? 1 : 0;
    tiling->hasSeqUsedKv = context->GetOptionalInputDesc(5) != nullptr ? 1 : 0;
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    const uint64_t base = platform.GetLibApiWorkSpaceSize();
    workspaces[0] = static_cast<size_t>(base + 512U);
    context->SetBlockDim(static_cast<uint32_t>(usedCore));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareUnionSparseMeta(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UnionSparseMeta)
    .Tiling(TilingUnionSparseMeta)
    .TilingParse<UnionSparseMetaCompileInfo>(TilingPrepareUnionSparseMeta);
} // namespace optiling
