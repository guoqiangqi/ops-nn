/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file general_topk_tiling.cpp
 * \brief Tiling implementation for general_topk
 *
 * Tiling flow (following broadcast_add pattern):
 *   GeneralTopkTilingFunc:
 *     1. GetPlatformInfo     → ubSize, coreNum
 *     2. memset tiling data
 *     3. ComputeTopkTiling   → all tiling fields + workspace size + tiling key
 *     4. GetWorkspaceSize    → set workspace
 *     5. SetBlockDim / SetLocalMemorySize / SetTilingKey
 *
 * Core split paths inside ComputeTopkTiling:
 *   1. EMPTY      (totalSliceNum <= 0)  → 1 core, no slices
 *   2. MULTI_BLOCK (single slice, sliceSize > MB_THRESHOLD, k < sliceSize/needCore)
 *   3. MULTI_SLICE (multiple slices)   → each core handles perCoreSliceNum slices
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/general_topk_tiling_data.h"
#include "../../op_kernel/arch35/general_topk_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t STATIC_UB_ESTIMATE = 0;

struct GeneralTopkCompileInfo {};

static int64_t AlignUp(int64_t value, int64_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static void ComputeStrides(const int64_t* shape, int32_t ndim, int64_t* strides)
{
    if (ndim == 0) {
        strides[0] = 1;
        return;
    }
    strides[ndim - 1] = 1;
    for (int32_t i = ndim - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
}

static int64_t Product(const int64_t* shape, int32_t ndim)
{
    int64_t total = 1;
    for (int32_t i = 0; i < ndim; i++) { total *= shape[i]; }
    return total;
}

enum class TilingPath : int32_t { EMPTY, MULTI_BLOCK, MULTI_SLICE };

struct TopkTilingContext {
    int64_t shape[MAX_NDIM] = {0};
    int64_t strides[MAX_NDIM] = {0};
    int32_t ndim = 0;
    int64_t totalElements = 1;
    int32_t k = 0;
    int32_t dim = 0;
    bool largest = true;
    bool sorted = true;
    uint32_t elemSize = 0;
    int64_t sliceSize = 0;
    int64_t totalSliceNum = 0;
    int64_t sliceStride = 0;
    int64_t outerStride = 0;
    int64_t coreNum = 0;

    TilingPath path = TilingPath::EMPTY;
    int32_t needCoreNum = 0;
    int64_t perCoreSliceNum = 0;
    int64_t lastCoreSliceNum = 0;
    int64_t maxMergeSortN = 0;
    int64_t userWorkspaceSize = 0;
};

static ge::graphStatus ParseShapeAndAttrs(gert::TilingContext* context, TopkTilingContext& tc)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    tc.ndim = static_cast<int32_t>(storageShape.GetDimNum());

    if (tc.ndim == 0) {
        tc.shape[0] = 1;
        tc.ndim = 1;
        tc.totalElements = 1;
    } else {
        for (int32_t i = 0; i < tc.ndim && i < MAX_NDIM; i++) {
            tc.shape[i] = static_cast<int64_t>(storageShape.GetDim(static_cast<size_t>(i)));
        }
        tc.totalElements = Product(tc.shape, tc.ndim);
    }
    ComputeStrides(tc.shape, tc.ndim, tc.strides);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* kPtr = attrs->GetAttrPointer<int64_t>(0);
    tc.k = (kPtr != nullptr) ? static_cast<int32_t>(*kPtr) : 0;

    int32_t dim = -1;
    const auto* dimPtr = attrs->GetAttrPointer<int64_t>(1);
    if (dimPtr != nullptr) { dim = static_cast<int32_t>(*dimPtr); }
    if (dim < 0) { dim += tc.ndim; }
    if (dim < 0 || dim >= tc.ndim) { dim = tc.ndim - 1; }
    tc.dim = dim;

    const auto* largestPtr = attrs->GetAttrPointer<bool>(2);
    tc.largest = (largestPtr != nullptr) ? *largestPtr : true;

    const auto* sortedPtr = attrs->GetAttrPointer<bool>(3);
    tc.sorted = (sortedPtr != nullptr) ? *sortedPtr : true;

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    tc.elemSize = static_cast<uint32_t>(ge::GetSizeByDataType(inputDesc->GetDataType()));
    OP_CHECK_IF(tc.elemSize == 0, OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    tc.sliceSize = tc.shape[tc.dim];
    OP_CHECK_IF(tc.k < 0, OP_LOGE(context, "k(%d) must be >= 0", tc.k), return ge::GRAPH_FAILED);
    OP_CHECK_IF(tc.k > tc.sliceSize,
        OP_LOGE(context, "k(%d) must be <= dim size(%ld)", tc.k, tc.sliceSize),
        return ge::GRAPH_FAILED);

    tc.totalSliceNum = (tc.sliceSize > 0) ? (tc.totalElements / tc.sliceSize) : 0;
    tc.sliceStride = tc.strides[tc.dim];
    tc.outerStride = tc.shape[tc.dim];

    return ge::GRAPH_SUCCESS;
}

static void ComputeCoreSplit(TopkTilingContext& tc)
{
    if (tc.totalSliceNum <= 0) {
        tc.path = TilingPath::EMPTY;
        tc.needCoreNum = 1;
        tc.perCoreSliceNum = 0;
        tc.lastCoreSliceNum = 0;
        return;
    }

    int64_t mbNeedCore = std::min(tc.coreNum,
        AlignUp(tc.sliceSize, MB_SEGMENT_SIZE) / MB_SEGMENT_SIZE);
    if (mbNeedCore < MB_MIN_CORE_NUM) { mbNeedCore = MB_MIN_CORE_NUM; }

    bool mbCondition = (tc.totalSliceNum == 1 && tc.sliceSize > MB_THRESHOLD && tc.k > 0
        && static_cast<int64_t>(tc.k) < tc.sliceSize / mbNeedCore && mbNeedCore > 1);

    if (mbCondition) {
        tc.path = TilingPath::MULTI_BLOCK;
        tc.needCoreNum = static_cast<int32_t>(mbNeedCore);
        tc.perCoreSliceNum = 1;
        tc.lastCoreSliceNum = 1;
        return;
    }

    tc.path = TilingPath::MULTI_SLICE;
    tc.perCoreSliceNum = (tc.totalSliceNum + tc.coreNum - 1) / tc.coreNum;
    if (tc.perCoreSliceNum < 1) { tc.perCoreSliceNum = 1; }
    tc.needCoreNum = static_cast<int32_t>(
        (tc.totalSliceNum + tc.perCoreSliceNum - 1) / tc.perCoreSliceNum);
    tc.lastCoreSliceNum = tc.totalSliceNum
        - tc.perCoreSliceNum * (tc.needCoreNum - 1);
    if (tc.lastCoreSliceNum <= 0) { tc.lastCoreSliceNum = tc.perCoreSliceNum; }
}

static int64_t ComputeMaxSortN(const TopkTilingContext& tc)
{
    if (!tc.sorted) { return 0; }
    if (tc.k >= tc.sliceSize) { return tc.sliceSize; }
    if (tc.path == TilingPath::MULTI_BLOCK) {
        return static_cast<int64_t>(tc.needCoreNum) * static_cast<int64_t>(tc.k);
    }
    return tc.k;
}

static void ComputeWorkspace(TopkTilingContext& tc)
{
    tc.maxMergeSortN = ComputeMaxSortN(tc);

    if (tc.path == TilingPath::MULTI_BLOCK) {
        int64_t localTopkTotal = static_cast<int64_t>(tc.needCoreNum) * static_cast<int64_t>(tc.k);
        int64_t localTopkIOff = AlignUp(localTopkTotal * tc.elemSize, WS_ALIGN);
        int64_t wsSortOff = AlignUp(localTopkIOff + localTopkTotal * INDEX_ELEM_SIZE, ALIGN_4K);
        if (wsSortOff < WS_SORT_OFFSET) { wsSortOff = WS_SORT_OFFSET; }
        tc.userWorkspaceSize = wsSortOff
            + AlignUp(tc.maxMergeSortN * tc.elemSize, WS_ALIGN)
            + tc.maxMergeSortN * INDEX_ELEM_SIZE;
    } else if (tc.maxMergeSortN > UB_SORT_MAX && tc.needCoreNum > 1) {
        int64_t perCoreWsVStride = AlignUp(tc.maxMergeSortN * tc.elemSize, WS_ALIGN);
        int64_t perCoreWsIStride = AlignUp(tc.maxMergeSortN * INDEX_ELEM_SIZE, WS_ALIGN);
        tc.userWorkspaceSize = WS_SORT_OFFSET
            + static_cast<int64_t>(tc.needCoreNum) * (perCoreWsVStride + perCoreWsIStride);
    } else {
        tc.userWorkspaceSize = WS_SORT_OFFSET
            + AlignUp(tc.maxMergeSortN * tc.elemSize, WS_ALIGN)
            + tc.maxMergeSortN * INDEX_ELEM_SIZE;
    }
}

static void FillTilingData(GeneralTopkTilingData* tiling, const TopkTilingContext& tc)
{
    tiling->needCoreNum = tc.needCoreNum;
    tiling->totalSliceNum = tc.totalSliceNum;
    tiling->perCoreSliceNum = tc.perCoreSliceNum;
    tiling->lastCoreSliceNum = tc.lastCoreSliceNum;
    tiling->sliceSize = tc.sliceSize;
    tiling->sliceStride = tc.sliceStride;
    tiling->outerStride = tc.outerStride;
    tiling->k = tc.k;
    tiling->largest = tc.largest;
    tiling->sorted = tc.sorted;
    tiling->dim = tc.dim;
    tiling->valuesOutputElements = tc.totalSliceNum * tc.k;
    tiling->indicesOutputElements = tc.totalSliceNum * tc.k;
    tiling->totalElements = tc.totalElements;
    tiling->ndim = tc.ndim;
    tiling->maxMergeSortN = tc.maxMergeSortN;
    for (int32_t i = 0; i < tc.ndim && i < MAX_NDIM; i++) {
        tiling->shape[i] = tc.shape[i];
        tiling->strides[i] = tc.strides[i];
    }
}

static ge::graphStatus ComputeTopkTiling(gert::TilingContext* context,
    GeneralTopkTilingData* tiling, int64_t coreNum,
    int64_t& userWorkspaceSize)
{
    TopkTilingContext tc;
    tc.coreNum = coreNum;

    OP_CHECK_IF(ParseShapeAndAttrs(context, tc) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ParseShapeAndAttrs error"), return ge::GRAPH_FAILED);

    ComputeCoreSplit(tc);
    ComputeWorkspace(tc);
    FillTilingData(tiling, tc);

    userWorkspaceSize = tc.userWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static uint64_t GetTilingKey(bool largest, bool sorted, int64_t sliceSize)
{
    uint64_t sceneMode = 0;
    if (largest) {
        sceneMode = sorted ? TOPK_SCH_MODE_LARGEST_SORTED : TOPK_SCH_MODE_LARGEST_UNSORTED;
    } else {
        sceneMode = sorted ? TOPK_SCH_MODE_SMALLEST_SORTED : TOPK_SCH_MODE_SMALLEST_UNSORTED;
    }
    bool isLargeSlice = (sliceSize > static_cast<int64_t>(INT32_MAX));
    return GET_TPL_TILING_KEY(sceneMode,
        static_cast<uint64_t>(isLargeSlice ? TOPK_SLICE_64BIT : TOPK_SLICE_32BIT));
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context,
    int64_t userWorkspaceSize)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(userWorkspaceSize + static_cast<int64_t>(sysWorkspaceSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GeneralTopkTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "GeneralTopkTiling is running");

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    GeneralTopkTilingData* tiling = context->GetTilingData<GeneralTopkTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(GeneralTopkTilingData), 0, sizeof(GeneralTopkTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    int64_t userWorkspaceSize = 0;
    OP_CHECK_IF(ComputeTopkTiling(context, tiling, coreNum, userWorkspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ComputeTopkTiling error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context, userWorkspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(tiling->needCoreNum);
    // ScheduleMode=1 is required when kernel uses full-core synchronization (SyncAll),
    // not for all SIMT operators. ProcessMultiBlock uses SyncAll after Phase1.
    context->SetScheduleMode(1);
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    context->SetTilingKey(GetTilingKey(tiling->largest, tiling->sorted, tiling->sliceSize));

    const char* pathStr = (tiling->totalSliceNum <= 0) ? "EMPTY"
        : (tiling->perCoreSliceNum == 1 && tiling->sliceSize > MB_THRESHOLD) ? "MULTI_BLOCK"
        : (tiling->maxMergeSortN > UB_SORT_MAX && tiling->needCoreNum > 1) ? "MULTI_SLICE_PERCORE_WS"
        : "MULTI_SLICE_SHARED_WS";
    OP_LOGI(context->GetNodeName(),
        "TilingResult: path=%s, needCoreNum=%d, totalSliceNum=%ld, perCoreSliceNum=%ld, "
        "lastCoreSliceNum=%ld, sliceSize=%ld, k=%d, largest=%d, sorted=%d, dim=%d, "
        "maxMergeSortN=%ld, maxMergeSortN>UB_SORT_MAX=%d, userWorkspaceSize=%ld, ubSize=%lu, tilingKey=%lu",
        pathStr, tiling->needCoreNum, tiling->totalSliceNum, tiling->perCoreSliceNum,
        tiling->lastCoreSliceNum, tiling->sliceSize, tiling->k,
        static_cast<int32_t>(tiling->largest), static_cast<int32_t>(tiling->sorted),
        tiling->dim, tiling->maxMergeSortN,
        static_cast<int32_t>(tiling->maxMergeSortN > UB_SORT_MAX),
        userWorkspaceSize, ubSize, GetTilingKey(tiling->largest, tiling->sorted, tiling->sliceSize));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGeneralTopk(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GeneralTopk)
    .Tiling(GeneralTopkTilingFunc)
    .TilingParse<GeneralTopkCompileInfo>(TilingParseForGeneralTopk);

}  // namespace optiling