/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "group_norm/op_kernel/group_norm_tiling_data.h"
#include "group_norm/op_kernel/group_norm_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t GAMMA_INDEX = 1;
constexpr uint32_t BETA_INDEX = 2;
constexpr uint32_t ATTR_NUM_GROUPS = 0;
constexpr uint32_t ATTR_EPS = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MIN_TILE_BYTES = 8 * 1024;
constexpr uint32_t GAMMA_BETA_SLICE_MARGIN = 8;
constexpr uint32_t REDUCE_LANES = 4096;
constexpr uint64_t CACHED_PARAM_BYTES_PER_CHANNEL = 2ULL * sizeof(float);
constexpr uint64_t GENERAL_TILE_BYTES_PER_ELEM = 24;
constexpr uint64_t CACHED_PARAM_TILE_BYTES_PER_ELEM = 16;
// The FP32 general kernel's cached-parameter path uses one raw input buffer
// and one raw output buffer.  The queued path needs the larger 16-byte
// estimate, but applying it to the raw path leaves almost half of UB unused.
constexpr uint64_t FP32_RAW_TILE_BYTES_PER_ELEM = 2ULL * sizeof(float);
constexpr uint64_t FP32_RAW_QUEUE_GUARD_BYTES = 0;
constexpr uint32_t FP32_RAW_STREAM_PATH = 1;
constexpr uint32_t FP32_INPLACE_PATH = 2;
constexpr uint32_t FP32_SPLIT_GROUP_PATH = 3;
constexpr uint32_t FP32_PIPELINED_STREAM_PATH = 4;
constexpr uint32_t FP32_SPLIT_GROUP_MAX_FACTOR = 6;
constexpr uint32_t WORKSPACE_SCALAR_STRIDE = 8;
constexpr uint64_t REDUCTION_WORKSPACE_BYTES = 3ULL * REDUCE_LANES * sizeof(float);
constexpr uint64_t TILE_STATIC_RESERVE_BYTES = REDUCTION_WORKSPACE_BYTES + 1024;

struct GroupNormCompileInfo {};

static uint32_t AlignUp(uint32_t value, uint32_t align)
{
    if (align == 0) {
        return value;
    }
    return (value + align - 1) / align * align;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = platform.GetCoreNum();
    OP_CHECK_IF(ubSize == 0 || coreNum <= 0, OP_LOGE(context, "invalid platform info"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadShapeAndAttrs(gert::TilingContext* context, GroupNormTilingData& tiling)
{
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto storageShape = xShape->GetStorageShape();
    OP_CHECK_IF(storageShape.GetDimNum() < 2, OP_LOGE(context, "GroupNorm input rank must be >= 2"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* numGroupsAttr = attrs->GetInt(ATTR_NUM_GROUPS);
    OP_CHECK_NULL_WITH_CONTEXT(context, numGroupsAttr);
    OP_CHECK_IF(*numGroupsAttr <= 0, OP_LOGE(context, "num_groups should be greater than 0"), return ge::GRAPH_FAILED);

    const float* epsAttr = attrs->GetFloat(ATTR_EPS);
    const uint32_t n = static_cast<uint32_t>(storageShape.GetDim(0));
    const uint32_t c = static_cast<uint32_t>(storageShape.GetDim(1));
    uint32_t hxw = 1;
    for (size_t i = 2; i < storageShape.GetDimNum(); ++i) {
        hxw *= static_cast<uint32_t>(storageShape.GetDim(i));
    }

    const uint32_t numGroups = static_cast<uint32_t>(*numGroupsAttr);
    OP_CHECK_IF(c == 0 || n == 0 || hxw == 0, OP_LOGE(context, "GroupNorm does not support zero dim here"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(c % numGroups != 0, OP_LOGE(context, "C should be divisible by num_groups"), return ge::GRAPH_FAILED);

    tiling.n = n;
    tiling.c = c;
    tiling.hxw = hxw;
    tiling.numGroups = numGroups;
    tiling.channelsPerGroup = c / numGroups;
    tiling.elementsPerGroup = tiling.channelsPerGroup * hxw;
    tiling.invElementsPerGroup = 1.0f / static_cast<float>(tiling.elementsPerGroup);
    tiling.groupNum = n * numGroups;
    tiling.hasGamma = context->GetOptionalInputTensor(GAMMA_INDEX) == nullptr ? 0U : 1U;
    tiling.hasBeta = context->GetOptionalInputTensor(BETA_INDEX) == nullptr ? 0U : 1U;
    tiling.eps = epsAttr == nullptr ? 0.0001f : *epsAttr;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillSchedule(gert::TilingContext* context, uint64_t ubSize, int64_t coreNum,
                                    GroupNormTilingData& tiling)
{
    const uint32_t maxCore = static_cast<uint32_t>(coreNum);
    const uint32_t blockNum = tiling.groupNum < maxCore ? tiling.groupNum : maxCore;
    OP_CHECK_IF(blockNum == 0, OP_LOGE(context, "blockNum is 0"), return ge::GRAPH_FAILED);

    tiling.groupPerCore = tiling.groupNum / blockNum;
    tiling.groupTailCore = tiling.groupNum % blockNum;

    const auto* inputDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const uint64_t dtypeSize = inputDesc->GetDataType() == ge::DT_FLOAT ? 4UL : 2UL;

    // Streaming gamma/beta needs 24 bytes per tile element. FP32 can cache one
    // group's parameters in UB, reducing the tile footprint to input/output only.
    const uint64_t streamTileUb = ubSize > TILE_STATIC_RESERVE_BYTES ? ubSize - TILE_STATIC_RESERVE_BYTES : 0;
    const uint64_t cachedParamBytes =
        (static_cast<uint64_t>(tiling.channelsPerGroup) + GAMMA_BETA_SLICE_MARGIN) * CACHED_PARAM_BYTES_PER_CHANNEL;
    const uint64_t cachedTileUb = streamTileUb > cachedParamBytes ? streamTileUb - cachedParamBytes : 0;
    const uint32_t streamMaxTile = static_cast<uint32_t>(streamTileUb / GENERAL_TILE_BYTES_PER_ELEM);
    const uint32_t cachedMaxTile = static_cast<uint32_t>(cachedTileUb / CACHED_PARAM_TILE_BYTES_PER_ELEM);
    const uint64_t rawTileUb = cachedTileUb > FP32_RAW_QUEUE_GUARD_BYTES ?
                                  cachedTileUb - FP32_RAW_QUEUE_GUARD_BYTES : 0;
    const uint32_t rawMaxTile = static_cast<uint32_t>(rawTileUb / FP32_RAW_TILE_BYTES_PER_ELEM);
    uint32_t pipelinedMaxTile = static_cast<uint32_t>(rawTileUb / (4ULL * sizeof(float)));
    const uint32_t minTile = MIN_TILE_BYTES / sizeof(float);
    // FP32 parameter queues are now bounded by channelsPerGroup in the kernel,
    // so their fixed footprint can be removed from the tile-size estimate.
    // Keep the original streaming read order for exact numerical behavior.
    const bool cacheGroupParams = true;
    uint32_t maxTile = dtypeSize == sizeof(float) ? rawMaxTile : streamMaxTile;
    maxTile = maxTile < minTile ? minTile : maxTile;
    maxTile = AlignUp(maxTile, BLOCK_SIZE / sizeof(float));
    pipelinedMaxTile = pipelinedMaxTile < minTile ? minTile : pipelinedMaxTile;
    pipelinedMaxTile = AlignUp(pipelinedMaxTile, BLOCK_SIZE / sizeof(float));

    bool singlePass = false;
    if (tiling.elementsPerGroup > 1) {
        const uint64_t elemBytes = 4UL * dtypeSize + (dtypeSize == 4UL ? 0UL : sizeof(float));
        uint64_t need = static_cast<uint64_t>(tiling.elementsPerGroup) * elemBytes + TILE_STATIC_RESERVE_BYTES;
        // 非float时gamma/beta切片需同时驻留原始buffer与fp32转换buffer
        const uint64_t gammaBetaBytes = (static_cast<uint64_t>(tiling.channelsPerGroup) + GAMMA_BETA_SLICE_MARGIN) *
                                        (dtypeSize + (dtypeSize == 4UL ? 0UL : sizeof(float)));
        if (tiling.hasGamma != 0) {
            need += gammaBetaBytes;
        }
        if (tiling.hasBeta != 0) {
            need += gammaBetaBytes;
        }
        singlePass = need <= ubSize;
    }
    // In-place FP32 normalization retains one full group in VECIN and writes
    // it back after the statistics pass.  It eliminates the second GM read
    // without requiring a second full-size UB buffer.
    // The whole-group in-place affine path aliases vector input/output and
    // changes the rounding order.  Keep the accuracy-stable raw path for
    // FP32 until an alias-safe affine kernel is available.
    // The raw stream path is the accuracy/performance baseline for A2.  The
    // whole-group in-place path saves a GM read but serializes the reduction
    // and affine pass, so it is slower for the tested shapes.  Keep it
    // disabled until a size-aware crossover is validated independently.
    const uint64_t fp32InplaceNeed = static_cast<uint64_t>(tiling.elementsPerGroup) * sizeof(float) +
                                     TILE_STATIC_RESERVE_BYTES + cachedParamBytes + FP32_RAW_QUEUE_GUARD_BYTES;
    const bool fp32Inplace = dtypeSize == sizeof(float) && fp32InplaceNeed <= ubSize;
    // The double-buffer variant preserves correctness but is slower than the
    // larger single-buffer tile on A2; keep it compiled for isolated tuning.
    const bool fp32Pipelined = false;
    uint32_t splitFactor = 1;
    if (maxCore >= tiling.groupNum * FP32_SPLIT_GROUP_MAX_FACTOR &&
        tiling.channelsPerGroup >= FP32_SPLIT_GROUP_MAX_FACTOR) {
        splitFactor = FP32_SPLIT_GROUP_MAX_FACTOR;
    } else if (maxCore >= tiling.groupNum * 4 && tiling.channelsPerGroup >= 4) {
        splitFactor = 4;
    } else if (maxCore >= tiling.groupNum * 2 && tiling.channelsPerGroup >= 2) {
        splitFactor = 2;
    }
    // Cross-core reduction pays two global barriers, so route only groups
    // large enough to amortize them.  The kernel partitions by whole channel
    // rows, allowing an uneven final channel range when needed.
    // For large groups, split statistics across the available cores.  Each
    // worker handles whole channel rows, so the two barriers amortize over a
    // long raw stream and avoid making one core scan the entire group.
    const bool fp32SplitGroup = dtypeSize == sizeof(float) && !singlePass &&
                                tiling.elementsPerGroup >= 64U * 1024U &&
                                splitFactor > 1 &&
                                tiling.channelsPerGroup >= splitFactor;
    // A2 SyncAll is restricted to the 32-core statistics domain.  Keep the
    // output partition in that domain; broader mixed-role launches fault.
    const uint32_t outputSplitFactor = splitFactor;

    uint32_t tilingKey = GROUP_NORM_SCH_GENERAL;
    uint32_t activeBlockNum = blockNum;
    if (tiling.elementsPerGroup == 1) {
        tiling.tileLength = maxTile;
    } else if (singlePass) {
        tiling.tileLength = tiling.elementsPerGroup;
        tilingKey = GROUP_NORM_SCH_SMALL_GROUP;
    } else if (fp32SplitGroup) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_SPLIT_GROUP_PATH;
        tiling.splitFactor = splitFactor;
        tiling.outputSplitFactor = outputSplitFactor;
        activeBlockNum = tiling.groupNum * outputSplitFactor;
    } else if (fp32Inplace) {
        tiling.tileLength = tiling.elementsPerGroup;
        tiling.reserved = FP32_INPLACE_PATH;
    } else if (fp32Pipelined) {
        tiling.tileLength = pipelinedMaxTile < tiling.elementsPerGroup ? pipelinedMaxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_PIPELINED_STREAM_PATH;
    } else {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = cacheGroupParams ? FP32_RAW_STREAM_PATH : 0U;
    }
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(activeBlockNum);
    if (fp32SplitGroup) {
        context->SetScheduleMode(1);
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* workspace = context->GetWorkspaceSizes(1);
    const size_t splitWorkspace = fp32SplitGroup ?
                                      static_cast<size_t>(tiling.groupNum) * (splitFactor + 1) *
                                          WORKSPACE_SCALAR_STRIDE * sizeof(float) :
                                      0;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + splitWorkspace;
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus GroupNormTilingFunc(gert::TilingContext* context)
{
    GroupNormTilingData* tiling = context->GetTilingData<GroupNormTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(GroupNormTilingData), 0, sizeof(GroupNormTilingData)) != EOK,
                OP_LOGE(context, "set tiling data failed"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetPlatformInfo failed");
        return ge::GRAPH_FAILED;
    }
    if (ReadShapeAndAttrs(context, *tiling) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "ReadShapeAndAttrs failed");
        return ge::GRAPH_FAILED;
    }
    if (FillSchedule(context, ubSize, coreNum, *tiling) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "FillSchedule failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGroupNorm([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupNorm).Tiling(GroupNormTilingFunc).TilingParse<GroupNormCompileInfo>(TilingParseForGroupNorm);
} // namespace optiling
