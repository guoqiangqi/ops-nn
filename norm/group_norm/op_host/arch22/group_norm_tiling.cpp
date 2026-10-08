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
constexpr uint32_t FP32_VECTOR_REDUCE_PATH = 5;
constexpr uint32_t FP32_SPLIT_VECTOR_REDUCE_PATH = 6;
// Compatibility path for the small/medium groups.  These groups are faster
// with the previous single-core streaming schedule and affine operation order;
// larger groups stay on the tuned cross-core path below.
constexpr uint32_t FP32_COMPAT_PATH = 7;
constexpr uint32_t FP32_TILE_REDUCE_PATH = 8;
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

    // The one-element-group kernel uses two double-buffered queues instead of
    // the raw single-buffer pair used by the streaming FP32 kernels.  Its
    // per-element UB footprint is therefore 16 bytes for both FP32 and FP16
    // (the latter includes the FP32 conversion buffers), not the 8-byte raw
    // estimate above.  Keep this tile bound separate so a large raw tile does
    // not over-allocate UB before the scalar fast path starts.
    const uint32_t singleElementAlign = dtypeSize == sizeof(float) ?
                                        BLOCK_SIZE / sizeof(float) : BLOCK_SIZE / dtypeSize;
    const uint32_t singleElementBytesPerElem =
        BUFFER_NUM * 2U * static_cast<uint32_t>(dtypeSize) +
        (dtypeSize == sizeof(float) ? 0U : 2U * static_cast<uint32_t>(sizeof(float)));
    uint32_t singleElementMaxTile = singleElementBytesPerElem == 0 ? 0 :
        static_cast<uint32_t>(streamTileUb / singleElementBytesPerElem);
    singleElementMaxTile = (singleElementMaxTile / singleElementAlign) * singleElementAlign;
    if (singleElementMaxTile < singleElementAlign) {
        singleElementMaxTile = singleElementAlign;
    }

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
    const uint64_t fp32InplaceNeed = static_cast<uint64_t>(tiling.elementsPerGroup) * sizeof(float) +
                                     TILE_STATIC_RESERVE_BYTES + cachedParamBytes + FP32_RAW_QUEUE_GUARD_BYTES;
    // A resident group avoids the second GM read in the affine pass. Use a
    // dedicated template only when the complete group and its statistics fit
    // in UB; larger groups keep the existing streaming/reduction templates.
    const bool fp32InplaceTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                     tiling.channelsPerGroup >= 4U &&
                                     tiling.channelsPerGroup <= 32U &&
                                     fp32InplaceNeed <= ubSize;
    // CPG=4 has a short parameter slice and uses the same resident-group
    // kernel as the validated small-group family.  Keep it on that kernel
    // when the group is the long-spatial CPG=4 workload; the remaining CPG
    // classes keep the size-checked resident decision above.
    const bool fp32Cpg4ResidentTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                          tiling.channelsPerGroup == 4U &&
                                          tiling.hxw >= 3456U;
    // The double-buffer variant preserves correctness but is slower than the
    // larger single-buffer tile on A2; keep it compiled for isolated tuning.
    const bool fp32Pipelined = false;
    uint32_t splitFactor = 1;
    // Split only groups with enough raw tiles to amortize the global
    // synchronization points. Smaller groups stay on the single-core path.
    // Keep the validated compatibility schedule for the small/medium channel
    // groups. The cpg=4 case has its own template because its long spatial
    // reduction has a different crossover from the 3456-element cases.
    const bool fp32Cpg4Template = dtypeSize == sizeof(float) && !singlePass &&
                                  tiling.channelsPerGroup == 4U;
    // For the 4/8/16-channel groups, use a dedicated vector reduction kernel.
    // It reduces each raw tile to two scalars in hardware while leaving the
    // existing compatibility path (including cpg=32) untouched.
    const bool fp32TileReduceTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                        tiling.channelsPerGroup >= 4U &&
                                        tiling.channelsPerGroup <= 16U &&
                                        (tiling.hxw <= 4096U || tiling.channelsPerGroup == 4U);
    const bool fp32CompatTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                    tiling.hxw <= 4096U && tiling.channelsPerGroup <= 32U;
    // The compatibility reduction/affine order is the stable crossover for
    // the complete small/medium spatial family. Prefer it over resident and
    // tile-reduce variants; long-spatial groups retain their existing paths.
    const bool fp32CompatPriorityTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                            tiling.hxw <= 4096U &&
                                            tiling.channelsPerGroup >= 4U &&
                                            tiling.channelsPerGroup <= 32U;
    // For small channel groups the reduction/affine work is short enough that
    // the general raw-tile kernel wins over the compatibility tree.  Keep this
    // as a shape class instead of a case-specific switch: it covers the same
    // long-HW, small-cpg workload family while leaving the resident-group path
    // and the existing compatibility templates intact.
    const bool fp32FastRawTemplate = dtypeSize == sizeof(float) && !singlePass &&
                                     !fp32InplaceTemplate && tiling.channelsPerGroup >= 4U &&
                                     tiling.channelsPerGroup <= 32U && tiling.hxw >= 3456U;
    const bool fp32LegacyTemplate = fp32Cpg4Template || fp32CompatTemplate || fp32TileReduceTemplate ||
                                    fp32InplaceTemplate || fp32FastRawTemplate;
    const bool fp32CompatSplitCandidate = (fp32CompatPriorityTemplate || fp32Cpg4Template) &&
                                          maxCore >= tiling.groupNum * 2 && tiling.channelsPerGroup >= 2U &&
                                          tiling.elementsPerGroup > maxTile &&
                                          (tiling.channelsPerGroup <= 4U || tiling.channelsPerGroup >= 16U);
    // Long-spatial groups otherwise leave most AIV cores idle (one group per
    // block).  Partition only the large, channel-aligned family so the
    // reduction work is shared without touching the short-shape schedules.
    const bool fp32LongSplitCandidate = dtypeSize == sizeof(float) && !singlePass &&
                                        tiling.hxw >= 27648U &&
                                        tiling.channelsPerGroup >= 8U &&
                                        tiling.channelsPerGroup <= 32U &&
                                        maxCore >= tiling.groupNum * 4 &&
                                        tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 2;
    if (fp32CompatSplitCandidate && maxCore >= tiling.groupNum * 4 && tiling.channelsPerGroup >= 4U &&
        tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 4) {
        splitFactor = 4;
    } else if (fp32CompatSplitCandidate &&
               tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 2) {
        splitFactor = 2;
    } else if (fp32LongSplitCandidate) {
        splitFactor = 4;
    } else if (!fp32LegacyTemplate && maxCore >= tiling.groupNum * 4 && tiling.channelsPerGroup >= 4 &&
        tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 4) {
        splitFactor = 4;
    } else if (!fp32LegacyTemplate && maxCore >= tiling.groupNum * 3 && tiling.channelsPerGroup >= 3 &&
               tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 3) {
        splitFactor = 3;
    } else if (!fp32LegacyTemplate && maxCore >= tiling.groupNum * 2 && tiling.channelsPerGroup >= 2 &&
               tiling.elementsPerGroup >= static_cast<uint64_t>(maxTile) * 2) {
        splitFactor = 2;
    }
    // A group with enough work per split can amortize the global
    // synchronization point by using otherwise idle vector cores. Keep the
    // same raw-tile reduction order within each worker.
    const bool fp32SplitGroup = dtypeSize == sizeof(float) && splitFactor > 1 &&
                                (tiling.elementsPerGroup > maxTile || fp32CompatSplitCandidate ||
                                 fp32LongSplitCandidate);
    const bool fp32CompatPath = fp32LegacyTemplate;
    // A2 SyncAll is restricted to the 32-core statistics domain.  Keep the
    // output partition in that domain; broader mixed-role launches fault.
    const uint32_t outputSplitFactor = splitFactor;

    uint32_t tilingKey = GROUP_NORM_SCH_GENERAL;
    uint32_t activeBlockNum = blockNum;
    if (tiling.elementsPerGroup == 1) {
        // Only this many groups can be owned by one block.  Capping the tile
        // at that count avoids reserving a whole raw-tile-sized queue for the
        // scalar fast path, while retaining a bounded multi-tile fallback for
        // unusually large group counts.
        const uint32_t maxGroupsPerCore = tiling.groupPerCore +
                                           (tiling.groupTailCore == 0 ? 0U : 1U);
        const uint32_t ownedTile = AlignUp(maxGroupsPerCore, singleElementAlign);
        tiling.tileLength = ownedTile < singleElementMaxTile ? ownedTile : singleElementMaxTile;
    } else if (singlePass) {
        tiling.tileLength = tiling.elementsPerGroup;
        tilingKey = GROUP_NORM_SCH_SMALL_GROUP;
    } else if (fp32InplaceTemplate &&
               (tiling.channelsPerGroup == 8U || tiling.channelsPerGroup == 16U)) {
        tiling.tileLength = tiling.elementsPerGroup;
        tiling.reserved = FP32_INPLACE_PATH;
        // Keep the proven general instantiation; reserved selects the
        // resident runtime path without changing the instruction schedule.
        tilingKey = GROUP_NORM_SCH_GENERAL;
    } else if (fp32CompatPriorityTemplate || fp32Cpg4Template) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        if (fp32SplitGroup) {
            tiling.reserved = FP32_SPLIT_GROUP_PATH;
            tiling.splitFactor = splitFactor;
            tiling.outputSplitFactor = outputSplitFactor;
            activeBlockNum = tiling.groupNum * outputSplitFactor;
            tilingKey = GROUP_NORM_SCH_FP32_SPLIT_COMPAT;
        } else {
            tiling.reserved = FP32_COMPAT_PATH;
            tilingKey = fp32Cpg4Template ? GROUP_NORM_SCH_FP32_CPG4 : GROUP_NORM_SCH_FP32_COMPAT;
        }
    } else if (fp32InplaceTemplate || fp32Cpg4ResidentTemplate) {
        tiling.tileLength = tiling.elementsPerGroup;
        tiling.reserved = FP32_INPLACE_PATH;
        tilingKey = GROUP_NORM_SCH_FP32_INPLACE;
    } else if (fp32FastRawTemplate && !fp32LongSplitCandidate) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_RAW_STREAM_PATH;
        // Keep the proven long-spatial raw kernel instantiation. The runtime
        // path is selected by reserved; using the general key preserves the
        // previous binary for shapes outside the new short-spatial templates.
        tilingKey = GROUP_NORM_SCH_GENERAL;
    } else if (fp32LongSplitCandidate) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_SPLIT_GROUP_PATH;
        tiling.splitFactor = splitFactor;
        tiling.outputSplitFactor = outputSplitFactor;
        activeBlockNum = tiling.groupNum * outputSplitFactor;
        // Keep the raw affine order; the split behavior is selected by
        // reserved and does not require the short-shape compatibility key.
        tilingKey = GROUP_NORM_SCH_GENERAL;
    } else if (fp32CompatPath) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = fp32TileReduceTemplate ? FP32_TILE_REDUCE_PATH : FP32_COMPAT_PATH;
        if (fp32TileReduceTemplate) {
            tilingKey = GROUP_NORM_SCH_FP32_TILE_REDUCE;
        } else {
            tilingKey = fp32Cpg4Template ? GROUP_NORM_SCH_FP32_CPG4 : GROUP_NORM_SCH_FP32_COMPAT;
        }
    } else if (fp32SplitGroup) {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_SPLIT_GROUP_PATH;
        tiling.splitFactor = splitFactor;
        tiling.outputSplitFactor = outputSplitFactor;
        activeBlockNum = tiling.groupNum * outputSplitFactor;
    } else if (fp32Pipelined) {
        tiling.tileLength = pipelinedMaxTile < tiling.elementsPerGroup ? pipelinedMaxTile : tiling.elementsPerGroup;
        tiling.reserved = FP32_PIPELINED_STREAM_PATH;
    } else {
        tiling.tileLength = maxTile < tiling.elementsPerGroup ? maxTile : tiling.elementsPerGroup;
        tiling.reserved = cacheGroupParams ? FP32_RAW_STREAM_PATH : 0U;
    }
    // Keep the validated TBE reduction tree for every non-single-pass FP32
    // group.  The schedule remains selected by shape above, while this
    // template avoids the accuracy/performance regression from the wide tree.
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
