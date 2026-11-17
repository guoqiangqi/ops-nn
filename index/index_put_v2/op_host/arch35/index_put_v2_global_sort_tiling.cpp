/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "index_put_v2_global_sort_tiling.h"
#include <cstring>
#include "../../op_kernel/arch35/index_put_v2_tiling_key.h"

namespace optiling {
using namespace IndexPutV2;
using namespace IndexPutV2::GlobalSortPlan;
namespace {
constexpr uint32_t GLOBAL_SORT_DIM_CAPACITY = 8;
constexpr uint32_t SORT_INT32_BYTES = sizeof(int32_t);
constexpr uint32_t KEY_GENERATION_THREADS = 1024;
constexpr uint32_t UB_ALIGNMENT_BYTES = 32;
constexpr uint64_t EDGE_META_SLOT_BYTES = 128;
constexpr uint32_t SIMT_PHASE3_MODE = 1;
// Shape, self/value strides and uint64 division magic/shift arrays shared by the two SIMT VFs.
constexpr uint32_t SIMT_LAYOUT_ARRAY_COUNT = 5;
constexpr uint32_t SIMT_LAYOUT_BYTES = SIMT_LAYOUT_ARRAY_COUNT * GLOBAL_SORT_DIM_CAPACITY * sizeof(int64_t);
constexpr uint32_t GLOBAL_SORT_TILING_ABI_BYTES = 504;
// Inputs: self, values, axis mask, indexed strides, then dynamic indices.
constexpr uint32_t INDICES_INPUT_INDEX = 4;
constexpr uint32_t MAX_COLUMN_TILE_ELEMENTS = 1024;
constexpr uint32_t MAX_INDEX_TILE_ELEMENTS = 256;
constexpr uint64_t FIXED_UB_BYTES = 512;
constexpr uint64_t WORKSPACE_ALIGNMENT = 128;
static_assert(sizeof(IndexPutV2GlobalSortTilingData) == GLOBAL_SORT_TILING_ABI_BYTES,
              "global sort tiling ABI must remain 504 bytes");

bool ReserveWorkspace(uint64_t bytes, uint64_t& nextOffset, uint64_t& offset)
{
    uint64_t end = 0;
    offset = nextOffset;
    if (!Add(nextOffset, bytes, end) || !Add(end, WORKSPACE_ALIGNMENT - 1, end)) {
        return false;
    }
    nextOffset = end / WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT;
    return true;
}
} // namespace

ge::graphStatus IndexPutV2GlobalSortTiling::GetShapeAttrsInfo()
{
    auto selfDesc = context_->GetInputDesc(0);
    auto valueDesc = context_->GetInputDesc(1);
    auto maskTensor = context_->GetInputTensor(2);
    if (!selfDesc || !valueDesc || !context_->GetInputShape(0) || !context_->GetInputShape(1) || !maskTensor ||
        maskTensor->GetDataType() != ge::DT_INT64 || !maskTensor->GetData<int64_t>()) {
        return ReportFailure(Status::INVALID, "missing shapes or constant int64 axis mask");
    }
    auto attrs = context_->GetAttrs();
    auto accumulate = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    accumulate_ = accumulate && *accumulate;
    valueBytes_ = ValueBytes(selfDesc->GetDataType());
    if (!IsSupportedDtype(selfDesc->GetDataType(), accumulate_)) {
        return ReportFailure(Status::UNSUPPORTED, "dtype/accumulate is outside the GlobalSort contract");
    }
    selfShape_ = ReadShape(context_->GetInputShape(0));
    valueShape_ = ReadShape(context_->GetInputShape(1));
    if (!context_->GetOutputShape(0) || ReadShape(context_->GetOutputShape(0)) != selfShape_ ||
        !IsContinuous(selfShape_, context_->GetOutputStride(0))) {
        return ReportFailure(Status::INVALID, "output must have the same contiguous shape as self");
    }
    const int64_t maskLength = maskTensor->GetShapeSize();
    if (!context_->GetInputShape(2) || context_->GetInputShape(2)->GetShape().GetDimNum() != 1 || maskLength <= 0 ||
        maskLength > GLOBAL_SORT_DIM_CAPACITY || static_cast<size_t>(maskLength) != selfShape_.size()) {
        return ReportFailure(Status::INVALID, "mask must be rank one and match self rank (1..8)");
    }
    axisMask_.assign(maskTensor->GetData<int64_t>(), maskTensor->GetData<int64_t>() + maskLength);
    uint32_t indexedAxisCount = 0;
    for (auto flag : axisMask_) {
        if (flag != 0 && flag != 1) {
            return ReportFailure(Status::INVALID, "indexed_sizes must contain only 0/1 axis flags");
        }
        indexedAxisCount += flag;
    }
    auto nodeInfo = context_->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, nodeInfo);
    auto indicesInstanceInfo = nodeInfo->GetInputInstanceInfo(INDICES_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesInstanceInfo);
    if (!indexedAxisCount || indicesInstanceInfo->GetInstanceNum() != indexedAxisCount) {
        return ReportFailure(Status::INVALID, "mask/indices count mismatch");
    }
    if (!IsContinuous(selfShape_, context_->GetInputStride(0)) ||
        !IsContinuous(valueShape_, context_->GetInputStride(1))) {
        return ReportFailure(Status::UNSUPPORTED, "direct IndexPutV2 requires contiguous self and values");
    }
    if (selfDesc->GetDataType() != valueDesc->GetDataType() || !context_->GetOutputDesc(0) ||
        selfDesc->GetDataType() != context_->GetOutputDesc(0)->GetDataType()) {
        return ReportFailure(Status::INVALID, "self/value/output dtype mismatch");
    }
    indexShapes_.clear();
    ge::DataType indexType = ge::DT_UNDEFINED;
    for (uint32_t index = 0; index < indexedAxisCount; ++index) {
        auto shape = context_->GetDynamicInputShape(INDICES_INPUT_INDEX, index);
        auto desc = context_->GetDynamicInputDesc(INDICES_INPUT_INDEX, index);
        if (!shape || !desc) {
            return ReportFailure(Status::INVALID, "missing dynamic index");
        }
        if (index == 0) {
            indexType = desc->GetDataType();
        }
        if ((indexType != ge::DT_INT32 && indexType != ge::DT_INT64) || desc->GetDataType() != indexType) {
            return ReportFailure(Status::INVALID, "indices must share int32 or int64 dtype");
        }
        indexShapes_.push_back(ReadShape(shape));
        if (!IsContinuous(indexShapes_.back(), context_->GetDynamicInputStride(INDICES_INPUT_INDEX, index))) {
            return ReportFailure(Status::UNSUPPORTED, "indices must be contiguous tensors");
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2GlobalSortTiling::GetPlatformInfo()
{
    // Unlike the legacy tilers, this path needs runtime resources and cannot use compile-info defaults.
    auto platformInfo = context_->GetPlatformInfo();
    if (!platformInfo) {
        return ReportFailure(Status::RESOURCE_ERROR, "missing runtime platform");
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    // Hardware AIV capacity; blockDim_ and rows/cols describe the selected launch plan.
    coreNum_ = platform.GetCoreNumAiv();
    if (!coreNum_ || coreNum_ > UINT32_MAX) {
        return ReportFailure(Status::RESOURCE_ERROR, "invalid AIV core count");
    }
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    systemWorkspaceBytes_ = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2GlobalSortTiling::DoOpTiling()
{
    auto status = Metadata(selfShape_, valueShape_, axisMask_, indexShapes_, valueBytes_, tilingData_, &failureReason_);
    if (status != Status::SUPPORTED) {
        return ReportFailure(status, failureReason_);
    }
    status = PlanResources();
    return status == Status::SUPPORTED ? ge::GRAPH_SUCCESS : ReportFailure(status, failureReason_);
}

ge::graphStatus IndexPutV2GlobalSortTiling::GetWorkspaceSize()
{
    auto workspace = context_->GetWorkspaceSizes(1);
    if (!workspace) {
        return ReportFailure(Status::RESOURCE_ERROR, "missing workspace output");
    }
    // The AscendC generated wrapper passes usrWorkspace to the source kernel.
    // Runtime allocation must include its system prefix; ws* offsets remain relative to usrWorkspace.
    uint64_t totalWorkspaceBytes = 0;
    if (!Add(systemWorkspaceBytes_, tilingData_.userWorkspaceBytes, totalWorkspaceBytes) ||
        totalWorkspaceBytes > SIZE_MAX) {
        return ReportFailure(Status::RESOURCE_ERROR, "system plus user workspace size overflow");
    }
    workspace[0] = totalWorkspaceBytes;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2GlobalSortTiling::PostTiling()
{
    auto raw = context_->GetRawTilingData();
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(tilingData_) || blockDim_ > coreNum_) {
        return ReportFailure(Status::RESOURCE_ERROR, "insufficient tiling storage or invalid block count");
    }
    std::memcpy(raw->GetData(), &tilingData_, sizeof(tilingData_));
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetBlockDim(blockDim_);
    context_->SetScheduleMode(1);
    if (context_->SetLocalMemorySize(localMemoryBytes_) != ge::GRAPH_SUCCESS) {
        return ReportFailure(Status::RESOURCE_ERROR, "SetLocalMemorySize failed");
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexPutV2GlobalSortTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(0, 0, 0, 0, 0, static_cast<uint64_t>(accumulate_), 0, 1);
}

void IndexPutV2GlobalSortTiling::DumpTilingInfo()
{
    OP_LOGI(context_->GetNodeName(),
            "GlobalSort FIRST mode=%u M=%ld A=%ld rows=%u keyBytes=%u permBytes=%u blocks=%u workspace=%lu H3=%u T3=%u",
            tilingData_.phase3Mode, tilingData_.m, tilingData_.a, tilingData_.rows, tilingData_.keyBytes,
            tilingData_.permBytes, blockDim_, tilingData_.userWorkspaceBytes, tilingData_.indicesFactor,
            tilingData_.ubFactor);
}

IndexPutV2GlobalSortTiling::Shape IndexPutV2GlobalSortTiling::ReadShape(const gert::StorageShape* shape)
{
    Shape result;
    if (shape && shape->GetOriginShape().GetDimNum() == 0 && shape->GetShape().GetShapeSize() == 1) {
        return result;
    }
    if (shape) {
        for (size_t axis = 0; axis < shape->GetShape().GetDimNum(); ++axis) {
            result.push_back(shape->GetShape().GetDim(axis));
        }
    }
    return result;
}

bool IndexPutV2GlobalSortTiling::IsContinuous(const Shape& shape, const gert::Stride* strides)
{
    if (shape.empty() || !strides || strides->GetDimNum() == 0) {
        return true;
    }
    if (strides->GetDimNum() != shape.size()) {
        return false;
    }
    uint64_t expectedStride = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
        if (shape[axis] != 1 && static_cast<uint64_t>((*strides)[axis]) != expectedStride) {
            return false;
        }
        if (shape[axis] < 0 || !Mul(expectedStride, shape[axis], expectedStride)) {
            return false;
        }
    }
    return true;
}

ge::graphStatus IndexPutV2GlobalSortTiling::ReportFailure(Status status, const char* reason) const
{
    switch (status) {
        case Status::INVALID:
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "GlobalSort metadata", "invalid", reason);
            break;
        case Status::UNSUPPORTED:
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "self/values/indices", "normalized layout",
                                                  reason);
            break;
        default:
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "GlobalSort resources", "unavailable",
                                                  reason);
            break;
    }
    return ge::GRAPH_FAILED;
}

IndexPutV2GlobalSortTiling::Status IndexPutV2GlobalSortTiling::PlanResources()
{
    if (!coreNum_ || coreNum_ > UINT32_MAX || ubSize_ <= FIXED_UB_BYTES + SortLib::DCACHE_SIZE) {
        return Failure(Status::RESOURCE_ERROR, "insufficient cores or UB after framework/cache reserve",
                       &failureReason_);
    }
    // Empty in-place updates need no copy, sorting or local buffers.
    blockDim_ = 1;
    localMemoryBytes_ = 0;
    if (!tilingData_.m || !tilingData_.a) {
        return Status::SUPPORTED;
    }
    sortResult_ = ComputeSortPlan();
    if (sortResult_.errCode || !sortResult_.numTileData || !sortResult_.tileCount || sortResult_.workspaceBytes < 0 ||
        uint64_t(sortResult_.numTileData) * sortResult_.tileCount < uint64_t(tilingData_.m) ||
        !sortResult_.coreNumNeed || sortResult_.coreNumNeed > coreNum_) {
        return Failure(Status::RESOURCE_ERROR, "SortLib failed or returned incomplete tile coverage", &failureReason_);
    }
    tilingData_.numTileData = sortResult_.numTileData;
    tilingData_.tileCount = sortResult_.tileCount;
    tilingData_.activeCores = sortResult_.activeCores;
    tilingData_.tmpUbSize = sortResult_.tmpUbSize;
    tilingData_.isSingleCore = sortResult_.isSingleCore;
    localMemoryBytes_ = ubSize_ - FIXED_UB_BYTES - SortLib::DCACHE_SIZE;
    const auto status = SelectPlan(localMemoryBytes_, SIZE_MAX - systemWorkspaceBytes_);
    if (status != Status::SUPPORTED) {
        return status;
    }
    const uint32_t phase1Cores = std::min<uint64_t>(coreNum_, CeilDiv(tilingData_.m, KEY_GENERATION_THREADS));
    blockDim_ = std::max({sortResult_.coreNumNeed, tilingData_.rows, phase1Cores});
    return Status::SUPPORTED;
}

SortLib::SortTilingResult IndexPutV2GlobalSortTiling::ComputeSortPlan()
{
    return SortLib::SortTilingCompute(tilingData_.m, coreNum_, ubSize_ - FIXED_UB_BYTES, tilingData_.keyBytes,
                                      tilingData_.permBytes, tilingData_.permBytes == SORT_INT32_BYTES,
                                      tilingData_.keyBytes == SORT_INT32_BYTES ? ge::DT_INT32 : ge::DT_INT64);
}

IndexPutV2GlobalSortTiling::Status IndexPutV2GlobalSortTiling::SelectPlan(uint64_t usableUbBytes,
                                                                          uint64_t workspaceLimit)
{
    if (!coreNum_ || !tilingData_.m || !tilingData_.a || tilingData_.phase3Mode > SIMT_PHASE3_MODE) {
        return Failure(Status::INVALID, "invalid row/column count or Phase3 mode", &failureReason_);
    }
    const bool simt = tilingData_.phase3Mode == SIMT_PHASE3_MODE;
    if (simt && usableUbBytes < SIMT_LAYOUT_BYTES) {
        return Failure(Status::RESOURCE_ERROR, "SIMT layout requires 320 UB bytes", &failureReason_);
    }
    for (uint32_t rowCores = std::min<uint64_t>(coreNum_, tilingData_.m); rowCores; --rowCores) {
        const uint64_t rowsPerCore = CeilDiv(tilingData_.m, rowCores);
        if (CeilDiv(tilingData_.m, rowsPerCore) != rowCores) {
            continue;
        }
        tilingData_.rows = rowCores;
        tilingData_.cols = 1;
        if (PlanWorkspace(workspaceLimit) != Status::SUPPORTED) {
            continue;
        }
        for (uint32_t columns = simt ? 1 : std::min<uint64_t>(tilingData_.a, MAX_COLUMN_TILE_ELEMENTS); columns;
             columns /= 2) {
            for (uint32_t indices = simt ? 1 : std::min<uint64_t>(rowsPerCore, MAX_INDEX_TILE_ELEMENTS); indices;
                 indices /= 2) {
                if (!simt && Phase3UbBytes(indices, columns, tilingData_.keyBytes, tilingData_.permBytes, valueBytes_) >
                                 usableUbBytes) {
                    continue;
                }
                tilingData_.rowBlockFactor = rowsPerCore;
                tilingData_.rowTailBlockFactor = tilingData_.m - (rowCores - 1) * rowsPerCore;
                tilingData_.colBlockFactor = tilingData_.a;
                tilingData_.colTailBlockFactor = tilingData_.a;
                tilingData_.indicesFactor = indices;
                tilingData_.ubFactor = columns;
                return Status::SUPPORTED;
            }
        }
    }
    return Failure(Status::RESOURCE_ERROR, "no row plan fits workspace and Phase3 UB budgets", &failureReason_);
}

IndexPutV2GlobalSortTiling::Status IndexPutV2GlobalSortTiling::PlanWorkspace(uint64_t workspaceLimit)
{
    uint64_t nextOffset = 0, ignored = 0, bytes = 0;
    const uint64_t edgeSlots = accumulate_ && tilingData_.rows > 1 ? 2ULL * tilingData_.rows : 0;
    if (!ReserveWorkspace(sortResult_.workspaceBytes, nextOffset, ignored) ||
        !Mul(tilingData_.m, tilingData_.keyBytes, bytes) ||
        !ReserveWorkspace(bytes, nextOffset, tilingData_.wsLinear) ||
        !ReserveWorkspace(bytes, nextOffset, tilingData_.wsSorted) ||
        !Mul(tilingData_.m, tilingData_.permBytes, bytes) || !ReserveWorkspace(bytes, nextOffset, tilingData_.wsPerm) ||
        !Mul(edgeSlots, EDGE_META_SLOT_BYTES, bytes) || !ReserveWorkspace(bytes, nextOffset, tilingData_.wsEdgeMeta)) {
        return Failure(Status::RESOURCE_ERROR, "sort/key/perm/edge metadata workspace overflow", &failureReason_);
    }
    uint64_t edgePitch = 0;
    if (!Mul(tilingData_.a, sizeof(float), bytes) || !ReserveWorkspace(bytes, edgePitch, ignored)) {
        return Failure(Status::RESOURCE_ERROR, "edge partial pitch overflow", &failureReason_);
    }
    tilingData_.edgeSlotPitch = edgeSlots ? edgePitch : 0;
    if (!Mul(edgeSlots, tilingData_.edgeSlotPitch, bytes) ||
        !ReserveWorkspace(bytes, nextOffset, tilingData_.wsEdgeSum) || nextOffset > workspaceLimit) {
        return Failure(Status::RESOURCE_ERROR, "edge partial workspace exceeds address/size limit", &failureReason_);
    }
    tilingData_.userWorkspaceBytes = nextOffset;
    return Status::SUPPORTED;
}

uint64_t IndexPutV2GlobalSortTiling::Phase3UbBytes(uint32_t indicesTile, uint32_t columnTile, uint32_t keyBytes,
                                                   uint32_t permBytes, uint32_t valueBytes)
{
    const auto align = [](uint64_t bytes) {
        return (bytes + UB_ALIGNMENT_BYTES - 1) / UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES;
    };
    return align(uint64_t(indicesTile) * keyBytes) + align(uint64_t(indicesTile) * permBytes) +
           align(uint64_t(columnTile) * valueBytes) + align(uint64_t(columnTile) * sizeof(float));
}

bool IsIndexPutV2GlobalSort(gert::TilingContext* context)
{
    if (!(context->GetDeterministic() || context->GetDeterministicLevel() == 1) || !context->GetInputDesc(0)) {
        return false;
    }
    auto platform = context->GetPlatformInfo();
    if (platform && !IsSupportedPlatform(platform_ascendc::PlatformAscendC(platform).GetSocVersion())) {
        return false;
    }
    auto attrs = context->GetAttrs();
    auto accumulate = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    return IsSupportedDtype(context->GetInputDesc(0)->GetDataType(), accumulate && *accumulate);
}

ge::graphStatus TilingIndexPutV2GlobalSort(gert::TilingContext* context)
{
    IndexPutV2GlobalSortTiling tiling(context);
    return tiling.DoTiling();
}
} // namespace optiling
