/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file unique_sort_tiling.cpp
 * \brief sort ac tiling impl
 */
#include "../../../kth_value/op_host/arch35/kth_value_tiling_common.h"
#include "unique_sort_tiling.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/sort/unique_sort_tiling_data.h"
#include <string>
#include <vector>
namespace unique_with_counts_and_sorting_sort {
using namespace optiling;
constexpr uint64_t SORT_SCHID_0 = 0;
constexpr uint64_t SORT_SCHID_1 = 1;
constexpr uint64_t SORT_SCHID_2 = 2;
constexpr uint64_t SORT_SCHID_3 = 3;
constexpr uint64_t SORT_SCHID_4 = 4;
constexpr uint64_t SORT_SCHID_5 = 5;
constexpr uint64_t SORT_SCHID_6 = 6;
constexpr uint64_t SORT_SCHID_7 = 7;
constexpr uint64_t SORT_SCHID_8 = 8;
constexpr uint64_t SORT_SCHID_9 = 9;
constexpr uint64_t SORT_SCHID_10 = 10;
constexpr uint64_t SORT_SCHID_11 = 11;
void SetSortTmpSize(ge::DataType dataType, uint32_t tileData, bool isDescend, SortKthTileInfo& sortTileInfo)
{
    int64_t realLen = std::min(sortTileInfo.lastAxis, static_cast<int64_t>(tileData));
    std::vector<int64_t> shapeVec = {realLen};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    // The one-core kernel uses Sort's implicit-index overload. sourceOrder is
    // consumed only after Sort to restore signed-zero signs by output index.
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGI("RadixSortTiling", "api of sort shape is %ld, maxUb is %u", realLen, maxValue);
    sortTileInfo.tmpUbSize = maxValue;
    return;
}

// =============================================================================
// Non-last axis helpers
// =============================================================================
static bool TryGetSortNonLastTileCount(const SortKthTileInfo& info, uint32_t innerChunk, uint32_t& innerLoopNum,
                                       uint64_t& tileCount)
{
    if (innerChunk == 0U || info.innerSize <= 0 || info.outerSize <= 0) {
        return false;
    }
    uint64_t innerLoopNum64 = Ops::Base::CeilDiv(static_cast<uint64_t>(info.innerSize),
                                                 static_cast<uint64_t>(innerChunk));
    if (innerLoopNum64 == 0U || innerLoopNum64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    tileCount = static_cast<uint64_t>(info.outerSize) * innerLoopNum64;
    innerLoopNum = static_cast<uint32_t>(innerLoopNum64);
    return tileCount > 0U;
}

// Clamp batchSize to innerSize, then compute total tile count across all outer batches.
// Returns false on overflow or zero tile count.
bool ComputeSortNonLastBatchPlan(const SortKthTileInfo& sortTileInfo, uint32_t& batchSize, uint32_t& innerLoopNum,
                                 uint32_t& batchNum)
{
    batchSize = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(batchSize), static_cast<uint64_t>(sortTileInfo.innerSize)));
    if (!ComputeNonLastBatchNum(sortTileInfo.outerSize, sortTileInfo.innerSize, batchSize, batchNum)) {
        return false;
    }
    uint64_t tileCount64 = 0;
    if (!TryGetSortNonLastTileCount(sortTileInfo, batchSize, innerLoopNum, tileCount64)) {
        return false;
    }
    if (tileCount64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    batchNum = static_cast<uint32_t>(tileCount64);
    return batchNum > 0;
}

bool IsRadixSortOneCore(SortKthTileInfo& sortTileInfo)
{
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        return false;
    }
    uint32_t xUbSize = 0;
    uint32_t y2UbSize = 0;
    if (!ComputeRadixOneCoreUbSizes(sortTileInfo.lastAxis, sortTileInfo.dtypeSize,
                                    static_cast<uint32_t>(sizeof(int32_t)), sortTileInfo.blockUbSize, xUbSize,
                                    y2UbSize)) {
        return false;
    }

    // Sort API writes uint32 indices first. For int64 output, reserve the other half for Cast result.
    const uint32_t halfNum = y2UbSize / static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.y2DtypeSize == static_cast<uint32_t>(sizeof(int64_t))) {
        y2UbSize = y2UbSize * static_cast<uint32_t>(sizeof(int64_t) / sizeof(int32_t));
    }
    sortTileInfo.keyParams0 = xUbSize;
    sortTileInfo.keyParams1 = y2UbSize;
    sortTileInfo.keyParams2 = halfNum;
    sortTileInfo.keyParams3 = 1;
    int64_t sourceOrderBytes = NeedsSignedZeroSourceOrder(sortTileInfo.dataType) ?
                                   static_cast<int64_t>(halfNum) * sizeof(uint32_t) :
                                   0;
    // keyParams3 records whether the queues can use double buffer after reserving Sort tmp UB.
    int64_t oneBufferQueSize = static_cast<int64_t>(xUbSize) * 2 + static_cast<int64_t>(y2UbSize);
    int64_t remainUb = static_cast<int64_t>(sortTileInfo.ubSize) - oneBufferQueSize - sourceOrderBytes;
    if (remainUb <= static_cast<int64_t>(0)) {
        return false;
    }
    remainUb = (remainUb / static_cast<int64_t>(sortTileInfo.blockUbSize)) *
               static_cast<int64_t>(sortTileInfo.blockUbSize);
    SetSortTmpSize(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis), sortTileInfo.isDescend,
                   sortTileInfo);
    int64_t tmpUb = static_cast<int64_t>(sortTileInfo.tmpUbSize);
    OP_LOGI("RadixSortTiling", "remainUb is %ld, tmpUb is %ld", remainUb, tmpUb);
    if (tmpUb > remainUb) {
        return false;
    }

    int64_t doubleBufferRemainUb = static_cast<int64_t>(sortTileInfo.ubSize) - oneBufferQueSize * DOUBLE_BUFFER_NUM -
                                   sourceOrderBytes;
    doubleBufferRemainUb = (doubleBufferRemainUb / static_cast<int64_t>(sortTileInfo.blockUbSize)) *
                           static_cast<int64_t>(sortTileInfo.blockUbSize);
    if (tmpUb <= doubleBufferRemainUb) {
        sortTileInfo.keyParams3 = DOUBLE_BUFFER_NUM;
    }
    OP_LOGI("RadixSortTiling", "radix one-core bufferNum is %u", sortTileInfo.keyParams3);
    return true;
}

// =============================================================================
// Individual strategy Set functions
// =============================================================================
bool IsAxisOneCopy(const SortKthTileInfo& sortTileInfo) { return sortTileInfo.lastAxis == static_cast<int64_t>(1); }

ge::graphStatus SetAxisOneCopyTiling(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    // double buffer
    uint64_t bytesPerElem = static_cast<uint64_t>(2) * (static_cast<uint64_t>(sortTileInfo.dtypeSize) +
                                                        static_cast<uint64_t>(sortTileInfo.y2DtypeSize));
    if (bytesPerElem == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
                                              Ops::Base::ToString(sortTileInfo.dataType).c_str(),
                                              "The dtype size of x must be greater than 0.");
        return ge::GRAPH_FAILED;
    }
    // The runtime local-memory limit excludes the SIMT scratch reserve.
    uint64_t copyElemsPerLoop64 = ComputeUbAfterSimtReserve(sortTileInfo.ubSize) / bytesPerElem;
    if (copyElemsPerLoop64 == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "copyElemsPerLoop",
                                              std::to_string(copyElemsPerLoop64).c_str(),
                                              "The value of copyElemsPerLoop must be greater than 0.");
        return ge::GRAPH_FAILED;
    }
    if (copyElemsPerLoop64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "copyElemsPerLoop", std::to_string(copyElemsPerLoop64).c_str(),
            "The value of copyElemsPerLoop must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    uint32_t copyElemsPerLoop = static_cast<uint32_t>(copyElemsPerLoop64);
    uint64_t totalElems = static_cast<uint64_t>(sortTileInfo.unsortedDim) *
                          static_cast<uint64_t>(sortTileInfo.lastAxis);
    uint64_t loopTimes64 = (totalElems + copyElemsPerLoop64 - 1) / copyElemsPerLoop64;
    if (loopTimes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "loopTimes", std::to_string(loopTimes64).c_str(),
                                              "The value of loopTimes must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    uint32_t loopTimes = static_cast<uint32_t>(loopTimes64);

    uint32_t coreNumNeed = std::min(sortTileInfo.maxCoreNum, loopTimes);
    sortTileInfo.numTileDataSize = copyElemsPerLoop;
    sortTileInfo.keyParams0 = copyElemsPerLoop;
    sortTileInfo.keyParams1 = loopTimes;
    sortTileInfo.coreNumNeed = coreNumNeed;
    sortTileInfo.unsortedDimParallel = coreNumNeed;
    sortTileInfo.lastDimTileNum = 1;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.sortLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(loopTimes), static_cast<int64_t>(coreNumNeed));
    sortTileInfo.tmpUbSize = 0;

    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
    OP_LOGI("AxisOneCopyTiling", "totalElems %lu, copyElemsPerLoop %u, loopTimes %u, coreNumNeed %u", totalElems,
            sortTileInfo.keyParams0, sortTileInfo.keyParams1, coreNumNeed);
    return ge::GRAPH_SUCCESS;
}

void FillSmallAxisBatched(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, const SmallAxisRoutePlan& plan)
{
    sortTileInfo.ubSize = sortTileInfo.ubSize - SIMT_UB; // reserve 32KB for SIMT kernel scratch
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.keyParams0 = plan.batchSize;                // rows per batch
    sortTileInfo.keyParams1 = plan.batchNum;                 // total batches
    sortTileInfo.keyParams2 = plan.useRankInverse ? 1U : 0U; // enable rank-inverse second pass
    // A non-last axis whose trailing-dimension product is one is physically contiguous.
    bool useNonLastLayout = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize != 1;
    sortTileInfo.keyParams3 = useNonLastLayout ? 1U : 0U; // non-last axis flag
    sortTileInfo.keyParams4 = 0U;                         // grouped outer slices per batch
    if (useNonLastLayout) {
        if (plan.groupOuterSlices) {
            sortTileInfo.keyParams4 = plan.batchSize / static_cast<uint32_t>(sortTileInfo.innerSize);
            sortTileInfo.innerLoopNum = 1U;
        } else {
            uint64_t tileCount64 = 0;
            TryGetSortNonLastTileCount(sortTileInfo, plan.batchSize, sortTileInfo.innerLoopNum, tileCount64);
        }
    }
    sortTileInfo.coreNumNeed = plan.blockDim;
    sortTileInfo.tmpUbSize = plan.tmpUbSize;
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
}

// Budget one element in each merge window, then derive the number of elements
// each window can process at once via ComputeMergeMoreCoreTiling.
ge::graphStatus SetMergeMoreCoreTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    constexpr uint32_t MERGE_SORT_RECORD_BUFFERS = 2; // input and output sort-record buffers
    uint32_t byteNum = MERGE_SORT_LIST_NUM * MERGE_SORT_DATA_BYTES * MERGE_SORT_RECORD_BUFFERS;
    byteNum += MERGE_SORT_LIST_NUM * static_cast<uint32_t>(sizeof(uint32_t)); // int32 index
    if (info.y2DtypeSize == sizeof(int64_t)) {
        byteNum += MERGE_SORT_LIST_NUM * static_cast<uint32_t>(sizeof(int64_t)); // int64 index extra
    }
    byteNum += MERGE_SORT_LIST_NUM * info.dtypeSize;
    OP_CHECK_IF(!ComputeMergeMoreCoreTiling(context, info, byteNum),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ComputeMergeMoreCoreTiling", "false",
                                                      "The value of ComputeMergeMoreCoreTiling must be true."),
                return ge::GRAPH_FAILED);
    OP_LOGI("[mergeSort]", "maxDealingNum: %u", info.keyParams0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetRadixOneCoreTiling(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    sortTileInfo.lastDimNeedCore = static_cast<uint32_t>(1);
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(1);
    uint64_t sortLoopTimes64 = Ops::Base::CeilDiv(sortTileInfo.unsortedDim,
                                                  static_cast<int64_t>(sortTileInfo.maxCoreNum));
    if (sortLoopTimes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "sortLoopTimes",
                                              std::to_string(sortLoopTimes64).c_str(),
                                              "The value of sortLoopTimes must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    sortTileInfo.sortLoopTimes = static_cast<uint32_t>(sortLoopTimes64);
    if (sortTileInfo.sortLoopTimes > static_cast<uint32_t>(1)) {
        sortTileInfo.coreNumNeed = sortTileInfo.maxCoreNum;
    } else {
        uint32_t core = static_cast<uint32_t>(sortTileInfo.unsortedDim) % sortTileInfo.maxCoreNum;
        sortTileInfo.coreNumNeed = core == uint32_t(0) ? sortTileInfo.maxCoreNum : core;
    }
    sortTileInfo.unsortedDimParallel = sortTileInfo.coreNumNeed;
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetRadixMoreCoreTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    OP_CHECK_IF(!FillRadixMoreCoreInfo(info),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "FillRadixMoreCoreInfo", "false",
                                                      "The value of FillRadixMoreCoreInfo must be true."),
                return ge::GRAPH_FAILED);
    info.ubSize = info.ubSize - SIMT_UB;
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = info.workspaceSize;
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Fill and print functions
// =============================================================================
void FillTilingDataSort(SortKthTileInfo& info, UniqueSortRegBaseTilingData* sortTilingData)
{
    PlanToTilingData(info, sortTilingData);
    sortTilingData->outputIndexRowBytes = info.outputIndexRowBytes;
    return;
}

void PrintTilingDataSort(gert::TilingContext* context, const SortKthTileInfo& sortTileInfo)
{
    OP_LOGI(context->GetNodeName(),
            "realCoreNum %u, numTileDataSize %u, unsortedDimParallel %u, "
            "lastDimTileNum %u, sortLoopTimes %u, lastDimNeedCore %u, keyParams0 %u, keyParams1 %u "
            "keyParams2 %u, keyParams3 %u, keyParams4 %u, keyParams5 %u, tmpUbSize %u, "
            "lastAxisNum %ld, unsortedDimNum %ld, outerSize %ld, innerSize %ld, innerChunk %u ",
            sortTileInfo.coreNumNeed, sortTileInfo.numTileDataSize, sortTileInfo.unsortedDimParallel,
            sortTileInfo.lastDimTileNum, sortTileInfo.sortLoopTimes, sortTileInfo.lastDimNeedCore,
            sortTileInfo.keyParams0, sortTileInfo.keyParams1, sortTileInfo.keyParams2, sortTileInfo.keyParams3,
            sortTileInfo.keyParams4, sortTileInfo.keyParams5, sortTileInfo.tmpUbSize, sortTileInfo.lastAxis,
            sortTileInfo.unsortedDim, sortTileInfo.outerSize, sortTileInfo.innerSize, sortTileInfo.innerChunk);
    return;
}

ge::graphStatus SetMergeSortTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    OP_CHECK_IF(!ComputeMergeSortTiling(context, info, info.y2DtypeSize),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ComputeMergeSortTiling", "false",
                                                      "The value of ComputeMergeSortTiling must be true."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetMergeIntraCoreTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    OP_CHECK_IF(!ComputeMergeIntraCoreTiling(context, info),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ComputeMergeIntraCoreTiling", "false",
                                                      "The value of ComputeMergeIntraCoreTiling must be true."),
                return ge::GRAPH_FAILED);
    OP_LOGI("MergeIntraCoreTiling",
            "B %ld, N %ld, batchPerCore %u, actualCoreNum %u, blockSortSize %u, extractChunkSize %u, "
            "blocksPerRow %u, alignNum %u, ubSize %u",
            info.unsortedDim, info.lastAxis, info.keyParams0, info.coreNumNeed, info.numTileDataSize, info.keyParams4,
            info.lastDimTileNum, info.keyParams3, info.ubSize);
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Try functions
// =============================================================================
bool TrySmallAxis(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (sortTileInfo.lastAxis > static_cast<int64_t>(SMALL_AXIS_THRESHOLD)) {
        return false;
    }
    if (IsAxisOneCopy(sortTileInfo)) {
        if (SetAxisOneCopyTiling(context, sortTileInfo) != ge::GRAPH_SUCCESS) {
            return false;
        }
        schId = SORT_SCHID_7;
        return true;
    }
    SmallAxisRoutePlan smallAxisRoutePlan;
    bool isPhysicallyContiguous = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize == 1;
    bool selected = false;
    if (isPhysicallyContiguous) {
        selected = SelectSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    } else if (sortTileInfo.isNonLastAxis) {
        selected = SelectSortNonLastSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    } else {
        selected = SelectSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    }
    if (!selected) {
        return false;
    }
    // Small-axis schedules also support non-last axes by batching adjacent inner positions.
    // Try them before the generic tile-local transpose path because they have lower setup cost.
    if (smallAxisRoutePlan.kind == SmallAxisRouteKind::TWO_STAGE) {
        // Keep sch6 for last-axis and physically contiguous innerSize==1 layouts. Strided non-last layouts use
        // sch11 so their Sort-only batching and GM mapping cannot change the KthValue/last-axis binary.
        schId = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize != 1 ? SORT_SCHID_11 : SORT_SCHID_6;
    } else if (smallAxisRoutePlan.kind == SmallAxisRouteKind::INSERTION) {
        schId = SORT_SCHID_5;
    } else {
        return false;
    }
    FillSmallAxisBatched(context, sortTileInfo, smallAxisRoutePlan);
    return true;
}

static bool TryAlignBytesToUint32(uint64_t bytes, uint32_t alignBytes, uint32_t& alignedBytes)
{
    if (bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    uint64_t alignedBytes64 = Ops::Base::CeilAlign<uint64_t>(bytes, static_cast<uint64_t>(alignBytes));
    if (alignedBytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    alignedBytes = static_cast<uint32_t>(alignedBytes64);
    return true;
}

static bool AddBankRotationPadding(uint32_t blockBytes, uint32_t& rowBytes)
{
    // A merge row stride spanning a multiple of four 32-byte blocks repeatedly addresses the same bank groups.
    // One allocated block of padding rotates successive row starts without changing the logical Sort length.
    constexpr uint32_t bankConcentrationStrideBlocks = 4U;
    if (blockBytes == 0U || blockBytes > std::numeric_limits<uint32_t>::max() / bankConcentrationStrideBlocks) {
        return false;
    }
    uint32_t bankConcentrationGranularityBytes = bankConcentrationStrideBlocks * blockBytes;
    if (rowBytes % bankConcentrationGranularityBytes != 0U) {
        return true;
    }
    if (rowBytes > std::numeric_limits<uint32_t>::max() - blockBytes) {
        return false;
    }
    rowBytes += blockBytes;
    return true;
}

struct SortNonLastUbLayout {
    uint32_t inputRowBytes = 0;       // one row of input along inner axis
    uint32_t valueAxisBytes = 0;      // sort-axis value buffer per inner position
    uint32_t indexAxisBytes = 0;      // sort-axis index buffer per inner position
    uint32_t outputIndexRowBytes = 0; // one row of output index along inner axis
};

static bool ComputeSortNonLastUbLayout(const SortKthTileInfo& sortTileInfo, uint32_t innerChunk, uint32_t sortCount,
                                       bool useMergeSort, SortNonLastUbLayout& layout)
{
    const uint32_t align = sortTileInfo.blockUbSize;
    const uint32_t sortDtypeSize = GetNonLastSortDtypeSize(sortTileInfo.dtypeSize, useMergeSort, sortTileInfo.dataType);
    uint64_t valueAxisRawBytes = static_cast<uint64_t>(sortCount) * sortDtypeSize;
    if (useMergeSort) {
        // Advanced merge sort stores value/index pairs internally, so each aligned value row
        // must reserve at least sortCount * 8 bytes even for fp16/bf16 inputs.
        valueAxisRawBytes = std::max(valueAxisRawBytes, static_cast<uint64_t>(sortCount) * SORT_STRUCT_BYTES);
    }
    if (!TryAlignBytesToUint32(static_cast<uint64_t>(innerChunk) * sortTileInfo.dtypeSize, align,
                               layout.inputRowBytes) ||
        !TryAlignBytesToUint32(valueAxisRawBytes, align, layout.valueAxisBytes) ||
        !TryAlignBytesToUint32(static_cast<uint64_t>(sortCount) * sizeof(uint32_t), align, layout.indexAxisBytes) ||
        !TryAlignBytesToUint32(static_cast<uint64_t>(innerChunk) * sortTileInfo.y2DtypeSize, align,
                               layout.outputIndexRowBytes)) {
        return false;
    }
    return !useMergeSort || (AddBankRotationPadding(align, layout.valueAxisBytes) &&
                             AddBankRotationPadding(align, layout.indexAxisBytes));
}

// Estimate peak UB consumption for a non-last-axis small-axis sort candidate.
// innerChunk: number of adjacent inner positions batched into one sort invocation.
// On success, writes peak UB bytes to peakUb and the chosen layout to candidate.
static uint64_t ComputeNonLastPhasePeakUb(SortKthTileInfo& info, uint32_t innerChunk, const SortNonLastUbLayout& layout,
                                          uint64_t sortedIndexBytes, uint64_t sortPhaseUb, uint64_t usableUb)
{
    if (innerChunk <= 1U) {
        return sortPhaseUb;
    }
    const uint64_t outputIndexBytes = static_cast<uint64_t>(info.lastAxis) * layout.outputIndexRowBytes;
    const uint64_t regularPeakUb = sortPhaseUb + outputIndexBytes;
    if (regularPeakUb <= usableUb) {
        return regularPeakUb;
    }
    // The input/value/tmp region is dead after the value MTE3 copy. Reuse its
    // prefix for transposed output indices while retaining sortedIndex at end.
    info.keyParams4 = 1U;
    return std::max(sortPhaseUb, sortedIndexBytes + outputIndexBytes);
}

static bool EstimateSortNonLastSmallAxisUb(SortKthTileInfo& sortTileInfo, uint32_t innerChunk, uint64_t usableUb,
                                           uint64_t& peakUb, bool useMergeSort, NonLastSmallAxisCandidate& candidate)
{
    if (innerChunk == 0U) {
        return false;
    }
    sortTileInfo.keyParams4 = 0U;
    uint32_t axisLen = static_cast<uint32_t>(sortTileInfo.lastAxis);
    uint32_t sortCount = GetNonLastSortCount(sortTileInfo.dataType, axisLen);
    SortNonLastUbLayout layout;
    if (!ComputeSortNonLastUbLayout(sortTileInfo, innerChunk, sortCount, useMergeSort, layout)) {
        return false;
    }

    // 8/16-bit gather uses uint16_t offsets represented through signed 16-bit RangeType bit patterns.
    uint64_t inputRowElems = static_cast<uint64_t>(layout.inputRowBytes) / sortTileInfo.dtypeSize;
    uint64_t valueAxisElems = static_cast<uint64_t>(layout.valueAxisBytes) /
                              GetNonLastSortDtypeSize(sortTileInfo.dtypeSize, useMergeSort, sortTileInfo.dataType);
    if (sortTileInfo.dtypeSize <= sizeof(uint16_t) &&
        ((static_cast<uint64_t>(axisLen) - 1U) * inputRowElems > std::numeric_limits<uint16_t>::max() ||
         static_cast<uint64_t>(innerChunk - 1U) * valueAxisElems > std::numeric_limits<uint16_t>::max())) {
        // Keep 16-bit offset bit patterns addressable after reinterpret-casting to uint16_t.
        return false;
    }

    // BF16 merge-sort needs an extra bf16 staging buffer (innerChunk rows) before Cast to fp32.
    uint64_t bf16CastBytes = 0;
    if (useMergeSort && sortTileInfo.dataType == ge::DT_BF16) {
        // BF16 merge uses an extra bf16 staging row before casting to fp32. It is a
        // real producer buffer because its aligned padding is consumed by Cast.
        uint32_t inputValueAxisBytes = 0;
        if (!TryAlignBytesToUint32(static_cast<uint64_t>(sortCount) * sortTileInfo.dtypeSize, sortTileInfo.blockUbSize,
                                   inputValueAxisBytes)) {
            return false;
        }
        bf16CastBytes = static_cast<uint64_t>(innerChunk) * inputValueAxisBytes;
    }

    uint64_t sortedIndexBytes = static_cast<uint64_t>(innerChunk) * layout.indexAxisBytes;
    uint64_t sortPhaseUb = static_cast<uint64_t>(axisLen) * layout.inputRowBytes +
                           static_cast<uint64_t>(innerChunk) * layout.valueAxisBytes * 2U + sortedIndexBytes +
                           bf16CastBytes + static_cast<uint64_t>(sortTileInfo.tmpUbSize);
    peakUb = ComputeNonLastPhasePeakUb(sortTileInfo, innerChunk, layout, sortedIndexBytes, sortPhaseUb, usableUb);

    // Write back layout to both candidate (for comparison) and sortTileInfo (for kernel)
    candidate.inputRowBytes = layout.inputRowBytes;
    candidate.valueAxisBytes = layout.valueAxisBytes;
    candidate.indexAxisBytes = layout.indexAxisBytes;
    candidate.outputIndexRowBytes = layout.outputIndexRowBytes;
    sortTileInfo.inputRowBytes = layout.inputRowBytes;
    sortTileInfo.valueAxisBytes = layout.valueAxisBytes;
    sortTileInfo.indexAxisBytes = layout.indexAxisBytes;
    sortTileInfo.outputIndexRowBytes = layout.outputIndexRowBytes;
    return true;
}

bool ApplyNonLastSmallAxisResult(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId,
                                 bool useMergeSort, const NonLastSmallAxisCandidate& best, uint64_t usableUb)
{
    sortTileInfo.innerChunk = best.innerChunk;
    sortTileInfo.innerLoopNum = best.innerLoopNum;
    sortTileInfo.coreNumNeed = best.activeCore;
    sortTileInfo.inputRowBytes = best.inputRowBytes;
    sortTileInfo.valueAxisBytes = best.valueAxisBytes;
    sortTileInfo.indexAxisBytes = best.indexAxisBytes;
    sortTileInfo.outputIndexRowBytes = best.outputIndexRowBytes;
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.lastDimTileNum = 1;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.sortLoopTimes = 1;
    sortTileInfo.ubSize = sortTileInfo.ubSize - SIMT_UB;
    // Schedule 9 and 10 share the same GM/UB layout. Only the per-row sort primitive
    // differs, so use the selected sort type to choose the binary.
    schId = useMergeSort ? SORT_SCHID_9 : SORT_SCHID_10;
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    if (userWorkSpaceSize == nullptr) {
        OP_LOGE(context->GetNodeName(), "get workspace size pointer failed");
        return false;
    }
    userWorkSpaceSize[0] = WORK_SPACE_SIZE;
    OP_LOGI(context->GetNodeName(),
            "non-last small-axis no-transpose selected axis=%ld inner=%ld outer=%ld innerChunk=%u tileCount=%lu "
            "activeCore=%u peakUb=%lu usableUb=%lu",
            sortTileInfo.lastAxis, sortTileInfo.innerSize, sortTileInfo.outerSize, best.innerChunk, best.tileCount,
            best.activeCore, best.peakUb, usableUb);
    return true;
}

bool TryNonLastSmallAxis(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (!sortTileInfo.isNonLastAxis) {
        return false;
    }
    if (sortTileInfo.lastAxis < NON_LAST_SMALL_AXIS_MIN_AXIS_LEN ||
        sortTileInfo.lastAxis > NON_LAST_SMALL_AXIS_THRESHOLD) {
        return false;
    }
    if (sortTileInfo.innerSize <= 0 || sortTileInfo.outerSize <= 0) {
        return false;
    }
    uint64_t usableUb = ComputeUbAfterSimtReserve(sortTileInfo.ubSize);
    if (usableUb == 0) {
        return false;
    }

    uint32_t sortCount = GetNonLastSortCount(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis));
    bool useMergeSort = UseNonLastMergeSort(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis));
    // Query Sort tmp with the same aligned sortCount and effective dtype that the
    // kernel will use; BF16 merge sorts as fp32 after the UB cast.
    uint32_t tmpUb = 0;
    GetNonLastSortTmpSize(sortTileInfo.dataType, sortCount, useMergeSort, sortTileInfo.isDescend, tmpUb);
    sortTileInfo.tmpUbSize = tmpUb;

    NonLastSmallAxisCandidate best;
    SortKthTileInfo selectedInfo = sortTileInfo;
    // Bind useMergeSort into a callback so SearchNonLastSmallAxisPlan can evaluate
    // each innerChunk candidate without knowing the sort-type decision.
    auto estimateUb = [useMergeSort, usableUb](SortKthTileInfo& candidateInfo, uint32_t innerChunk, uint64_t& peakUb,
                                               NonLastSmallAxisCandidate& candidate) -> bool {
        return EstimateSortNonLastSmallAxisUb(candidateInfo, innerChunk, usableUb, peakUb, useMergeSort, candidate);
    };
    if (!SearchNonLastSmallAxisPlan(sortTileInfo, usableUb, estimateUb, best, &selectedInfo)) {
        OP_LOGI(context->GetNodeName(), "non-last small-axis no-transpose no valid innerChunk");
        return false;
    }
    sortTileInfo = selectedInfo;
    return ApplyNonLastSmallAxisResult(context, sortTileInfo, schId, useMergeSort, best, usableUb);
}

bool TryMerge(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (IsMergeSortSupported(sortTileInfo.dataType, sortTileInfo.lastAxis)) {
        SortKthTileInfo candidate = sortTileInfo;
        if (SetMergeSortTiling(context, candidate) == ge::GRAPH_SUCCESS) {
            sortTileInfo = candidate;
            schId = (sortTileInfo.lastAxis <= SORT32_SMALL_AXIS_THRESHOLD) ? SORT_SCHID_8 : static_cast<uint64_t>(0);
            return true;
        }
    }

    if (IsMergeMoreCoreProfitable(sortTileInfo.dataType, sortTileInfo.lastAxis, sortTileInfo.unsortedDim,
                                  sortTileInfo.maxCoreNum)) {
        SortKthTileInfo candidate = sortTileInfo;
        if (SetMergeMoreCoreTiling(context, candidate) == ge::GRAPH_SUCCESS) {
            sortTileInfo = candidate;
            schId = SORT_SCHID_3;
            return true;
        }
    }

    return false;
}

bool TryRadixOneCore(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    SortKthTileInfo candidate = sortTileInfo;
    if (!IsRadixSortOneCore(candidate) || SetRadixOneCoreTiling(context, candidate) != ge::GRAPH_SUCCESS) {
        return false;
    }
    sortTileInfo = candidate;
    schId = static_cast<uint64_t>(1);
    return true;
}

bool TryMergeIntraCore(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (!IsMergeIntraCoreSupported(sortTileInfo.dataType, sortTileInfo.lastAxis, sortTileInfo.unsortedDim,
                                   sortTileInfo.maxCoreNum, sortTileInfo.ubSize)) {
        return false;
    }
    SortKthTileInfo candidate = sortTileInfo;
    if (SetMergeIntraCoreTiling(context, candidate) != ge::GRAPH_SUCCESS) {
        return false;
    }
    sortTileInfo = candidate;
    schId = SORT_SCHID_4;
    return true;
}

// =============================================================================
// Route selection
// =============================================================================
ge::graphStatus SelectSortSchedule(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (TrySmallAxis(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }
    if (TryNonLastSmallAxis(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }
    if (sortTileInfo.isNonLastAxis) {
        // L0 Sort cannot fall back to full-tensor transpose here. aclnnSort should only
        // dispatch non-last axes that satisfy one of the no-transpose schedules above.
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "sortAxis", std::to_string(sortTileInfo.sortAxis).c_str(),
            "The value of sortAxis must be the last axis or meet no-transpose schedule constraints.");
        return ge::GRAPH_FAILED;
    }
    if (TryMerge(context, sortTileInfo, schId) || TryRadixOneCore(context, sortTileInfo, schId) ||
        TryMergeIntraCore(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }

    schId = SORT_SCHID_2;
    OP_CHECK_IF(SetRadixMoreCoreTiling(context, sortTileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "SetRadixMoreCoreTiling", "GRAPH_FAILED",
                                                      "The value of SetRadixMoreCoreTiling must be GRAPH_SUCCESS."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SelectExplicitUniqueSchedule(gert::TilingContext* context, SortKthTileInfo& info,
                                                    int requestedSchedule, uint64_t& schedule)
{
    schedule = requestedSchedule;
    switch (requestedSchedule) {
        case SORT_SCHID_0:
        case SORT_SCHID_8:
            return SetMergeSortTiling(context, info);
        case SORT_SCHID_1:
            return TryRadixOneCore(context, info, schedule) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
        case SORT_SCHID_2:
            return SetRadixMoreCoreTiling(context, info);
        case SORT_SCHID_3:
            return SetMergeMoreCoreTiling(context, info);
        case SORT_SCHID_4:
            return SetMergeIntraCoreTiling(context, info);
        case SORT_SCHID_5:
        case SORT_SCHID_6: {
            SmallAxisRoutePlan plan;
            if (!PlanExplicitSmallAxis(info, requestedSchedule == SORT_SCHID_6, plan)) {
                return ge::GRAPH_FAILED;
            }
            FillSmallAxisBatched(context, info, plan);
            return ge::GRAPH_SUCCESS;
        }
        case SORT_SCHID_7:
            return info.lastAxis == 1 ? SetAxisOneCopyTiling(context, info) : ge::GRAPH_FAILED;
        default:
            return ge::GRAPH_FAILED; // Non-last layouts do not describe a flattened global Unique.
    }
}

ge::graphStatus PlanUniqueSort(gert::TilingContext* context, int64_t count, ge::DataType dtype, uint32_t ub,
                               uint32_t cores, UniqueSortPlan& result, int requestedSchedule)
{
    if (context == nullptr || count <= 0 || cores == 0 || ub <= SIMT_UB || Ops::Base::GetUbBlockSize(context) == 0) {
        return ge::GRAPH_FAILED;
    }
    SortKthTileInfo info;
    info.lastAxis = count;
    info.unsortedDim = 1;
    info.outerSize = 1;
    info.innerSize = 1;
    info.rank = 1;
    info.sortAxis = 0;
    info.dataType = dtype;
    info.ubSize = ub;
    info.blockUbSize = Ops::Base::GetUbBlockSize(context);
    info.maxCoreNum = cores;
    info.isInt32 = 1;
    info.isDescend = false;
    info.y2DtypeSize = sizeof(int32_t);
    if (!ge::TypeUtils::GetDataTypeLength(dtype, info.dtypeSize)) {
        return ge::GRAPH_FAILED;
    }
    uint64_t schedule = 0;
    // Explicit selection is a C++ planning helper for isolated template tests, not an op attribute.
    const ge::graphStatus status = requestedSchedule < 0 ?
                                       SelectSortSchedule(context, info, schedule) :
                                       SelectExplicitUniqueSchedule(context, info, requestedSchedule, schedule);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    if (schedule == SORT_SCHID_2) {
        // Generic radix skips original-index GM buffers and borrows y for values ping-pong.
        // Large-input values-only tiling is planned separately by UniqueWithCountsAndSorting.
        // SetRadixMoreCoreTiling already populated the plan and deducted SIMT_UB.
        // Replanning here would reserve SIMT_UB twice and repeat the Sort workspace queries.
        const uint64_t values = Ops::Base::CeilAlign(uint64_t(count) * info.dtypeSize, uint64_t(info.blockUbSize));
        const uint64_t indices = Ops::Base::CeilAlign(uint64_t(count) * info.unsortedDimParallel * sizeof(int32_t),
                                                      uint64_t(info.blockUbSize));
        if (info.workspaceSize < WORK_SPACE_SIZE + values + indices) {
            return ge::GRAPH_FAILED;
        }
        info.workspaceSize -= values + indices;
    }
    result.schedule = schedule;
    result.cores = info.coreNumNeed;
    result.usableUb = info.ubSize;
    result.workspaceBytes = info.workspaceSize > WORK_SPACE_SIZE ? info.workspaceSize - WORK_SPACE_SIZE : 0;
    result.needsIndices = schedule != SORT_SCHID_1 && schedule != SORT_SCHID_2;
    PlanToTilingData(info, &result.tiling);
    result.tiling.outputIndexRowBytes = info.outputIndexRowBytes;
    return ge::GRAPH_SUCCESS;
}
} // namespace unique_with_counts_and_sorting_sort
