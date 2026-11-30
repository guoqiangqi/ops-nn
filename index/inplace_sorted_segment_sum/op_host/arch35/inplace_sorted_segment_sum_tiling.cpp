/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <limits>
#include <numeric>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../sorted_segment_sum_shape.h"
#include "../../op_kernel/arch35/sorted_segment_sum_tiling_data.h"
#include "../../op_kernel/arch35/sorted_segment_sum_tiling_key.h"

namespace optiling {
namespace {
struct InplaceSortedSegmentSumCompileInfo {};

int64_t CeilDiv(int64_t count, int64_t divisor) { return count == 0 ? 0 : (count - 1) / divisor + 1; }

uint32_t SelectSchedule(SortedSegmentSumTilingData& data, int64_t cores, bool isFp32)
{
    constexpr int64_t dmaColumns = SORTED_SEGMENT_SUM_DMA_COLUMNS;
    constexpr int64_t tileColumns = SORTED_SEGMENT_SUM_TILE_COLUMNS;
    constexpr int64_t maxDmaWidth = std::numeric_limits<uint32_t>::max() / sizeof(float);
    const int64_t width = data.innerSize;
    const int64_t groups = data.varDimNum;

    if (!isFp32) {
        constexpr int64_t wideMin = 64;
        constexpr int64_t narrowMin = 8;
        constexpr int64_t longRowsPerGroup = 128;
        constexpr int64_t skewRowsPerGroup = 32;
        constexpr int64_t maxShortRowsPerGroup = 8;
        constexpr int64_t maxLowPrecisionDmaWidth = std::numeric_limits<uint32_t>::max() / 2;
        const auto simtTasks = CeilDiv(data.outputElements, SORTED_SEGMENT_SUM_THREADS);
        const bool wide = width >= wideMin;
        const bool longSegment = data.indicesCount >= groups * longRowsPerGroup;
        const bool underfilledSimt = simtTasks <= cores / 4 && data.indicesCount >= groups * skewRowsPerGroup;
        // Long input vectors can contain a hot segment even when the mean segment is short.
        const bool substantialInput = data.indicesCount >= 512 && data.indicesCount >= groups * 4 &&
                                      (width >= 16 || data.outputRows <= 256);
        const bool useSimd = wide || substantialInput || (width >= narrowMin && (longSegment || underfilledSimt));
        if (useSimd && data.outputElements != 0 && width <= maxLowPrecisionDmaWidth) {
            constexpr int64_t maxRowsPerCopyElements = 32768;
            const bool shortRows = data.indicesCount >= groups && data.indicesCount <= groups * maxShortRowsPerGroup &&
                                   data.indicesCount % groups == 0;
            const bool useUniformHint = shortRows || (width >= 48 && !wide && data.indicesCount <= groups * 16 &&
                                                      data.indicesCount % groups == 0);
            if (useUniformHint && width >= 48) {
                data.uniformGroupRows = static_cast<int32_t>(data.indicesCount / groups);
            }
            data.lowPrecisionTile = wide ? SORTED_SEGMENT_SUM_TILE_COLUMNS :
                                           SORTED_SEGMENT_SUM_LOW_PRECISION_DMA_COLUMNS;
            if (!wide && width >= 48) {
                // A 16-element tile would fragment most 48–63 column rows into four or five writes.
                data.lowPrecisionTile = SORTED_SEGMENT_SUM_REGISTER_COLUMNS;
            }
            if (wide && width <= 4096 && width % SORTED_SEGMENT_SUM_LOW_PRECISION_DMA_COLUMNS == 0 && shortRows) {
                // Two update buffers must fit alongside the output tile and FP32 state.
                const auto maxGroups = std::min<int64_t>(4, maxRowsPerCopyElements / (data.uniformGroupRows * width));
                const auto groupsPerTile = std::clamp<int64_t>(CeilDiv(data.outputRows, cores), 1, maxGroups);
                data.groupsPerTile = static_cast<int32_t>(groupsPerTile);
                data.taskCount = data.outerCount * CeilDiv(groups, groupsPerTile);
            } else {
                if (width >= 384 && shortRows && data.outputRows >= 2 * cores) {
                    // Larger tiles reduce boundary fragments while keeping at least one tile per core.
                    const auto tilesPerCore = data.outputElements / cores / tileColumns;
                    data.lowPrecisionTile = static_cast<int32_t>(std::clamp<int64_t>(tilesPerCore, 1, 8) * tileColumns);
                } else if (width >= 512 && longSegment && data.outputRows <= cores / 4 &&
                           width % SORTED_SEGMENT_SUM_REGISTER_COLUMNS == 0) {
                    data.lowPrecisionTile = SORTED_SEGMENT_SUM_REGISTER_COLUMNS;
                }
                // An offset destination can require one extra tile to align internal write boundaries.
                data.taskCount = CeilDiv(data.outputElements, data.lowPrecisionTile) + 1;
            }
            return SORTED_SEGMENT_SIMD;
        }
        data.taskCount = simtTasks;
        return SORTED_SEGMENT_SIMT;
    }

    constexpr int64_t shortAlignedWidth = 80;
    constexpr int64_t shortPaddedWidth = 40;
    constexpr int64_t alignedRowsPerGroup = 32;
    constexpr int64_t paddedRowsPerGroup = 128;
    const bool aligned = width % dmaColumns == 0;
    const int64_t wideThreshold = aligned ? shortAlignedWidth : shortPaddedWidth;
    const int64_t longThreshold = aligned ? alignedRowsPerGroup : paddedRowsPerGroup;
    // Tiling has shapes only; the mean N/G is a proxy for amortizing the copy
    // and synchronization cost. Segment boundaries remain device-side.
    const bool useSimd = width >= SORTED_SEGMENT_SUM_MIN_SIMD_WIDTH &&
                         (width >= wideThreshold || data.indicesCount >= groups * longThreshold);
    if (!useSimd || width > maxDmaWidth || data.outputElements == 0) {
        data.taskCount = CeilDiv(data.outputElements, SORTED_SEGMENT_SUM_THREADS);
        return SORTED_SEGMENT_SIMT;
    }
    if (aligned && width >= 2 * tileColumns && data.outputRows < cores) {
        data.columnTiles = CeilDiv(width, tileColumns);
        data.taskCount = data.outputRows * data.columnTiles;
        return SORTED_SEGMENT_SIMD;
    }
    // Favor whole-row copies when several register-aligned rows fit in UB.
    // Batch boundaries are kept intact by tiling groups within each batch.
    if (width >= 512 && width <= 1024 && width % SORTED_SEGMENT_SUM_REGISTER_COLUMNS == 0) {
        const int64_t groupsPerTile = std::clamp<int64_t>(CeilDiv(data.outputRows, cores), 1,
                                                          SORTED_FP32_MAX_GROUPS_PER_TILE);
        data.groupsPerTile = static_cast<int32_t>(groupsPerTile);
        data.uniformGroupRows = data.indicesCount % groups == 0 ? static_cast<int32_t>(data.indicesCount / groups) : 0;
        data.taskCount = data.outerCount * CeilDiv(groups, groupsPerTile);
        return SORTED_SEGMENT_SIMD;
    }
    // A padded task owns enough consecutive rows for its output extent to
    // end on a 32-byte boundary relative to the beginning of the tensor.
    data.rowsPerTask = static_cast<int32_t>(dmaColumns / std::gcd(width, dmaColumns));
    data.taskCount = CeilDiv(data.outputRows, data.rowsPerTask);
    return SORTED_SEGMENT_SIMD;
}

ge::graphStatus TilingInplaceSortedSegmentSum(gert::TilingContext* context)
{
    auto* dst = context->GetInputShape(0);
    auto* src = context->GetInputShape(1);
    auto* indices = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, dst);
    OP_CHECK_NULL_WITH_CONTEXT(context, src);
    OP_CHECK_NULL_WITH_CONTEXT(context, indices);

    const auto& destination = dst->GetStorageShape();
    const auto& source = src->GetStorageShape();
    const auto& segmentIds = indices->GetStorageShape();
    if (!Ops::NN::IsSortedSegmentSumShape(destination, source, segmentIds)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "input shapes",
            "Expected compatible [outer, groups, width], [outer, rows, width], and [rows] inputs");
        return ge::GRAPH_FAILED;
    }

    auto* data = context->GetTilingData<SortedSegmentSumTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);

    *data = {};
    const int64_t outer = source.GetDim(0);
    const int64_t rows = source.GetDim(1);
    const int64_t width = source.GetDim(2);
    const int64_t groups = destination.GetDim(1);
    int64_t cores = 1;
    if (auto* platformInfo = context->GetPlatformInfo()) {
        cores = std::max<int64_t>(1, platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv());
    }
    data->indicesCount = rows;
    data->varDimNum = groups;
    data->innerSize = width;
    data->outerCount = outer;
    data->outputRows = width == 0 ? 0 : outer * groups;
    data->outputElements = data->outputRows * width;
    const auto* varDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    const auto mode = SelectSchedule(*data, cores, varDesc->GetDataType() == ge::DT_FLOAT);
    data->usedCoreNum = static_cast<int32_t>(std::clamp<int64_t>(data->taskCount, 1, cores));
    workspace[0] = 0;
    context->SetBlockDim(data->usedCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForInplaceSortedSegmentSum(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
} // namespace

IMPL_OP_OPTILING(InplaceSortedSegmentSum)
    .Tiling(TilingInplaceSortedSegmentSum)
    .TilingParse<InplaceSortedSegmentSumCompileInfo>(TilingPrepareForInplaceSortedSegmentSum);
} // namespace optiling
