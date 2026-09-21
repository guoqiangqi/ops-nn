/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "graph/utils/type_utils.h"
#include "unique_sort_tiling.h"
#include <cstring>
#include <limits>
#include <vector>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"
#include "../../op_kernel/arch35/unique_with_counts_and_sorting_tiling_data.h"
namespace optiling {
namespace {
constexpr uint32_t BINS = 256;
constexpr uint32_t SIMT_RESERVE = 32768;
constexpr uint32_t UB_EXTRA = BINS * (sizeof(uint32_t) * 3 + sizeof(uint16_t) * 2);
constexpr int64_t MIN_ELEMENTS = 1;
constexpr int64_t COMPACT_RADIX_MIN_ELEMENTS = 65536;
constexpr int64_t UC_ONE_CORE_MAX_ELEMENTS = 8192;
// Two lookback state bits leave 30 bits for the accumulated element count.
constexpr int64_t MAX_ELEMENTS = int64_t{1} << 30;
// UC writes three 9-element shape records for values and the two private placeholder outputs.
constexpr int64_t SHAPE_STORAGE_ELEMENTS = 27;
constexpr uint32_t CORE_COUNT_STRIDE = 128;
// Keep shared radix metadata aligned when the value count has a partial DMA block.
// Adjacent tiles update histogram/lookback flags independently.
constexpr uint32_t WORKSPACE_REGION_ALIGNMENT = 512;
constexpr uint32_t INDEX_QUEUE_ALIGNMENT_SCALE = 2;
uint64_t DivUp(uint64_t value, uint64_t divisor) { return (value + divisor - 1) / divisor; }
uint64_t Align(uint64_t value, uint64_t alignment) { return DivUp(value, alignment) * alignment; }
uint32_t SortTemporary(uint32_t elements)
{
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = false;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maximum = 0;
    uint32_t minimum = 0;
    AscendC::GetSortMaxMinTmpSize(ge::Shape(std::vector<int64_t>{elements}), ge::DT_UINT8, ge::DT_UINT32, false, config,
                                  maximum, minimum);
    return maximum;
}
ge::graphStatus TilingGenericUnique(gert::TilingContext* context, int64_t count, ge::DataType dtype, uint32_t ub,
                                    uint32_t cores, uint32_t block, uint64_t systemWorkspace)
{
    unique_with_counts_and_sorting_sort::UniqueSortPlan plan;
    if (unique_with_counts_and_sorting_sort::PlanUniqueSort(context, count, dtype, ub, cores, plan) !=
            ge::GRAPH_SUCCESS ||
        plan.cores == 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t elementBytes = 0;
    if (!ge::TypeUtils::GetDataTypeLength(dtype, elementBytes) || elementBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    UniqueWithCountsAndSortingTilingData data{};
    data.sort = plan.tiling;
    data.valuesBytes = Align(uint64_t(count) * elementBytes, WORKSPACE_REGION_ALIGNMENT);
    // The final output is dead until UC. Use its capacity for temporary indices if it is wide enough.
    data.indicesBytes = plan.needsIndices && elementBytes < sizeof(int32_t) ?
                            Align(uint64_t(count) * sizeof(int32_t), WORKSPACE_REGION_ALIGNMENT) :
                            0;
    auto& unique = data.unique;
    cores = plan.cores;
    unique.totalSize = count;
    unique.useCoreNums = cores;
    const uint32_t usable = std::min(plan.usableUb, ub - SIMT_RESERVE);
    const uint64_t singleBytes = Align(uint64_t(count) * elementBytes, block) * 2 +
                                 Align(uint64_t(count) * sizeof(int64_t), block) +
                                 Align(uint64_t(count) * sizeof(int32_t), block) +
                                 Align(SHAPE_STORAGE_ELEMENTS * sizeof(uint64_t), block);
    data.uniqueSingleCore = count <= UC_ONE_CORE_MAX_ELEMENTS && singleBytes <= usable;
    unique.tileLengthPerCore = DivUp(count, cores);
    unique.tileLengthTailCore = count - (cores - 1) * unique.tileLengthPerCore;
    unique.collectingCntBufSize = Align(cores * sizeof(int64_t), block);
    unique.offsetCntBufSize = unique.collectingCntBufSize;
    unique.prevIdxBufSize = block;
    unique.shapeBufSize = Align(SHAPE_STORAGE_ELEMENTS * sizeof(uint64_t), block);
    const uint64_t fixed = unique.collectingCntBufSize + unique.offsetCntBufSize + unique.prevIdxBufSize +
                           unique.shapeBufSize;
    if (fixed >= usable || unique.tileLengthTailCore <= 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tile = (usable - fixed) / (elementBytes * 2 + sizeof(int64_t) * 2);
    unique.valueQueueSize = tile * elementBytes / block * block;
    unique.countQueueSize = tile * sizeof(int64_t) / block * block;
    unique.idxQueueSize = tile * sizeof(int64_t) / (block * INDEX_QUEUE_ALIGNMENT_SCALE) *
                          (block * INDEX_QUEUE_ALIGNMENT_SCALE);
    unique.adjUbTileLength = std::min(uint64_t(unique.valueQueueSize) / elementBytes,
                                      uint64_t(unique.countQueueSize) / sizeof(int64_t));
    if (unique.adjUbTileLength <= 1) {
        return ge::GRAPH_FAILED;
    }
    auto ws = context->GetWorkspaceSizes(1);
    auto raw = context->GetRawTilingData();
    if (ws == nullptr || raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(data)) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = systemWorkspace + data.valuesBytes +
            std::max(data.indicesBytes + plan.workspaceBytes, uint64_t(cores) * CORE_COUNT_STRIDE);
    std::memcpy(raw->GetData(), &data, sizeof(data));
    raw->SetDataSize(sizeof(data));
    context->SetBlockDim(cores);
    context->SetLocalMemorySize(usable);
    context->SetScheduleMode(1);
    context->SetTilingKey(100 + plan.schedule);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingUniqueWithCountsAndSorting(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputDesc(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    constexpr size_t RETURN_INVERSE_ATTR = 0;
    constexpr size_t RETURN_COUNTS_ATTR = 1;
    constexpr size_t OUT_IDX_ATTR = 3;
    const auto* inverse = attrs->GetAttrPointer<bool>(RETURN_INVERSE_ATTR);
    const auto* counts = attrs->GetAttrPointer<bool>(RETURN_COUNTS_ATTR);
    const auto* indexType = attrs->GetAttrPointer<int64_t>(OUT_IDX_ATTR);
    if (inverse == nullptr || counts == nullptr || indexType == nullptr || *inverse || *counts ||
        *indexType != ge::DT_INT64) {
        return ge::GRAPH_FAILED;
    }
    const auto inputType = context->GetInputDesc(0)->GetDataType();
    if (inputType == ge::DT_DOUBLE || context->GetOutputDesc(0) == nullptr ||
        context->GetOutputDesc(0)->GetDataType() != inputType) {
        return ge::GRAPH_FAILED;
    }
    for (size_t output = 1; output < 3; ++output) {
        if (context->GetOutputDesc(output) == nullptr ||
            context->GetOutputDesc(output)->GetDataType() != ge::DT_INT64) {
            return ge::GRAPH_FAILED;
        }
    }
    int64_t count = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (count < MIN_ELEMENTS || count >= MAX_ELEMENTS) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    uint32_t cores = platform.GetCoreNumAiv();
    uint32_t block = Ops::Base::GetUbBlockSize(context);
    if (cores == 0 || block == 0 || ub <= SIMT_RESERVE + UB_EXTRA || ub > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    uint32_t usable = ub - SIMT_RESERVE;
    auto dtype = context->GetInputDesc(0)->GetDataType();
    dtype = dtype == ge::DT_BOOL ? ge::DT_UINT8 : dtype;
    if (count < COMPACT_RADIX_MIN_ELEMENTS) {
        return TilingGenericUnique(context, count, dtype, ub, cores, block, platform.GetLibApiWorkSpaceSize());
    }
    uint32_t elementBytes = 0;
    if (!ge::TypeUtils::GetDataTypeLength(dtype, elementBytes) || elementBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t tileFactor = elementBytes + sizeof(uint32_t) * 2 + sizeof(uint8_t) * 2;
    uint32_t tile = (usable - UB_EXTRA) / tileFactor / BINS * BINS;
    uint32_t temporary = 0;
    while (tile != 0) {
        temporary = SortTemporary(tile);
        if (temporary != 0 && std::max(temporary, tile * elementBytes) <= usable - UB_EXTRA - tile * tileFactor) {
            break;
        }
        tile -= BINS;
    }
    if (tile == 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t tiles = DivUp(count, tile);
    if (tiles % cores != 0) {
        uint64_t activeSlots = DivUp(tiles, cores) * cores;
        tile = std::max<uint64_t>(BINS, Align(DivUp(count, activeSlots), BINS));
        temporary = SortTemporary(tile);
    }
    if (tile * tileFactor + UB_EXTRA >= usable) {
        return ge::GRAPH_FAILED;
    }
    uint32_t remain = usable - UB_EXTRA - tile * tileFactor;
    if (temporary == 0 || temporary > remain) {
        return ge::GRAPH_FAILED;
    }
    uint32_t padding = remain - temporary;
    padding = padding > block ? padding - block : 0;
    temporary += padding / block * block;
    if (temporary < tile * elementBytes) {
        return ge::GRAPH_FAILED;
    }
    tiles = DivUp(count, tile);
    cores = std::min(cores, tiles);
    UniqueWithCountsAndSortingTilingData data{};
    auto& sort = data.sort;
    sort.numTileDataSize = tile;
    sort.unsortedDimParallel = 1;
    sort.lastDimTileNum = tiles;
    sort.sortLoopTimes = 1;
    sort.lastDimNeedCore = cores;
    sort.lastAxisNum = count;
    sort.unsortedDimNum = 1;
    sort.tmpUbSize = temporary;
    const uint64_t allHist = uint64_t{BINS} * tiles * elementBytes;
    if (allHist > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t allBins = BINS * elementBytes;
    sort.keyParams5 = std::max<uint64_t>(DivUp(allHist, cores), block);
    sort.keyParams0 = DivUp(allHist, sort.keyParams5);
    sort.keyParams3 = DivUp(sort.keyParams5, temporary / sizeof(uint32_t));
    sort.keyParams2 = std::min<uint32_t>(sort.keyParams5, temporary / sizeof(uint32_t));
    sort.keyParams4 = std::max<uint64_t>(DivUp(allBins, cores), block);
    sort.keyParams1 = DivUp(allBins, sort.keyParams4);
    uint64_t binsBytes = Align(uint64_t(sort.keyParams1) * sort.keyParams4 * sizeof(uint32_t), block);
    uint64_t histBytes = Align(uint64_t(sort.keyParams3) * sort.keyParams2 * sort.keyParams0 * sizeof(uint32_t), block);
    data.valuesBytes = Align(uint64_t(count) * elementBytes, WORKSPACE_REGION_ALIGNMENT);
    auto& unique = data.unique;
    unique.totalSize = count;
    const uint64_t singleUcBytes = Align(uint64_t(count) * elementBytes, block) * 2 +
                                   Align(uint64_t(count) * sizeof(int64_t), block) +
                                   Align(uint64_t(count) * sizeof(int32_t), block) +
                                   Align(SHAPE_STORAGE_ELEMENTS * sizeof(uint64_t), block);
    // UC chooses its own single/multi-core family after Sort has synchronized all producers.
    data.uniqueSingleCore = count <= UC_ONE_CORE_MAX_ELEMENTS && singleUcBytes <= usable;
    unique.useCoreNums = cores;
    unique.tileLengthPerCore = DivUp(count, cores);
    unique.tileLengthTailCore = count - (cores - 1) * unique.tileLengthPerCore;
    unique.collectingCntBufSize = Align(cores * sizeof(int64_t), block);
    unique.offsetCntBufSize = unique.collectingCntBufSize;
    unique.prevIdxBufSize = block;
    unique.shapeBufSize = Align(SHAPE_STORAGE_ELEMENTS * sizeof(uint64_t), block);
    uint64_t uniqueFixed = unique.collectingCntBufSize + unique.offsetCntBufSize + unique.prevIdxBufSize +
                           unique.shapeBufSize;
    if (uniqueFixed >= usable) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t UNIQUE_ELEMENT_BYTES = elementBytes * 2 + sizeof(int64_t) * 2;
    uint64_t uniqueTile = (usable - uniqueFixed) / UNIQUE_ELEMENT_BYTES;
    unique.valueQueueSize = uniqueTile * elementBytes / block * block;
    unique.countQueueSize = uniqueTile * sizeof(int64_t) / block * block;
    unique.idxQueueSize = uniqueTile * sizeof(int64_t) / (block * INDEX_QUEUE_ALIGNMENT_SCALE) *
                          (block * INDEX_QUEUE_ALIGNMENT_SCALE);
    unique.adjUbTileLength = std::min(unique.valueQueueSize / int64_t(elementBytes),
                                      unique.countQueueSize / int64_t(sizeof(int64_t)));
    if (unique.adjUbTileLength <= 1 || unique.tileLengthTailCore <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr || context->GetRawTilingData() == nullptr || context->GetRawTilingData()->GetData() == nullptr ||
        context->GetRawTilingData()->GetCapacity() < sizeof(data)) {
        return ge::GRAPH_FAILED;
    }
    // Cache the radix byte and per-tile histogram/prefix between the two passes.
    // Recomputing these in the scatter pass saves workspace but adds vector work on every radix round.
    constexpr uint32_t HISTOGRAM_AND_PREFIX_BUFFERS = 2;
    const uint64_t tileMetadataBytes = uint64_t(tiles) * BINS * sizeof(uint16_t) * HISTOGRAM_AND_PREFIX_BUFFERS;
    const uint64_t radixBytes = Align(uint64_t(tiles) * tile, block);
    ws[0] = platform.GetLibApiWorkSpaceSize() + data.valuesBytes +
            std::max<uint64_t>(binsBytes + histBytes + tileMetadataBytes + radixBytes, cores * CORE_COUNT_STRIDE);
    std::memcpy(context->GetRawTilingData()->GetData(), &data, sizeof(data));
    context->GetRawTilingData()->SetDataSize(sizeof(data));
    context->SetBlockDim(cores);
    // SIMT validates UB addresses against this runtime limit, in addition to the Host allocation budget.
    context->SetLocalMemorySize(usable);
    context->SetScheduleMode(1);
    context->SetTilingKey(dtype == ge::DT_FLOAT ? 0 : 112);
    return ge::GRAPH_SUCCESS;
}
} // namespace
struct UniqueWithCountsAndSortingCompileInfo {};
static ge::graphStatus ParseUniqueWithCountsAndSorting(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(UniqueWithCountsAndSorting)
    .Tiling(TilingUniqueWithCountsAndSorting)
    .TilingParse<UniqueWithCountsAndSortingCompileInfo>(ParseUniqueWithCountsAndSorting);
} // namespace optiling
