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
 * \file grouped_situ_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation for GroupedSituMxQuant (ascend950 / arch35).
 *
 * Validation and multi-core policy:
 *  - explicit shape guard EPR % 256 == 0 && EPR <= 3072 (x last dim %512 == 0
 *    and <= 6144): outside it the kernel reads/writes UB out of bounds
 *    silently (chunk capped at 3072 while CopyIn copies the whole row);
 *  - blockDim lower-clamped to 1 for empty tensors (SetBlockDim(0) is UB).
 */

#include "grouped_situ_mx_quant_tiling_arch35.h"
#include <algorithm>
#include <cstring>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
// Whole-row chunk: min(EPR, 3072). With EPR=3072 every row is a single chunk,
// and 3072 = 96 * 32 keeps the quant group (32) boundaries aligned to the chunk.
constexpr int64_t MAX_TILE_COLS = 3072;
constexpr int64_t QUANT_BLOCK_SIZE = 32;
// Per activation element (one gate/up column) UB budget, T is 2 bytes:
//   gate+up in-queue (double buf): 2*2*2 = 8
//   activation staging (bf16/fp16): 2
//   y fp8 out-queue (double buf): 1*2 = 2
//   maxExp/recipScale/scale per group amortized: < 1
// -> ~13 B/elem, well under UB. Reserve 16 for headroom.
constexpr int64_t BYTES_PER_ELEMENT = 16;
// Whole-row design requires the quant tail-group VF (256B fixed-length, no
// mask, even group count) to close exactly: EPR % 256 == 0 and EPR <= 3072.
constexpr int64_t EPR_ALIGN = 256;

ge::graphStatus TilingForGroupedSituMxQuant(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const auto& storage = shape->GetStorageShape();
    const int64_t rank = storage.GetDimNum();
    OP_CHECK_IF(rank < 1 || storage.GetDim(rank - 1) <= 0 || storage.GetDim(rank - 1) % 2 != 0,
                OP_LOGE(context->GetNodeName(), "x last dimension must be positive and even."),
                return ge::GRAPH_FAILED);
    const int64_t outputElementsPerRow = storage.GetDim(rank - 1) / 2;
    // Whole-row kernel closure: outside this domain the kernel would read/write
    // UB out of bounds silently; reject explicitly instead.
    OP_CHECK_IF(outputElementsPerRow % EPR_ALIGN != 0 || outputElementsPerRow > MAX_TILE_COLS,
                OP_LOGE(context->GetNodeName(),
                        "x last dim / 2 (=EPR %lld) must be a multiple of 256 and not exceed 3072 "
                        "(i.e. x last dim must be a multiple of 512 and not exceed 6144).",
                        static_cast<long long>(outputElementsPerRow)),
                return ge::GRAPH_FAILED);
    const int64_t totalElements = storage.GetShapeSize() / 2;
    const int64_t totalRows = totalElements / outputElementsPerRow;

    const auto* tokenShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tokenShape);
    const int64_t expertTokenCount = tokenShape->GetStorageShape().GetShapeSize();

    // Prefer the runtime PlatformInfo; fall back to the TilingParse-cached
    // CompileInfo (SuperKernel JIT / tiling-sink can call this with null info).
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC platform(platformInfo);
        coreNum = platform.GetCoreNumAiv();
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    } else {
        const auto* compileInfo = context->GetCompileInfo<GroupedSituMxQuantCompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
        coreNum = compileInfo->coreNum;
        ubSize = compileInfo->ubSize;
    }
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context->GetNodeName(), "AIV core number must be positive."),
                return ge::GRAPH_FAILED);
    // Lower-clamp to 1 so SetBlockDim never sees 0 on empty tensors; the
    // kernel row loop is naturally empty for totalRows == 0.
    const int64_t blockDim = std::max<int64_t>(1, std::min(static_cast<int64_t>(coreNum), totalRows));

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* beta = attrs->GetFloat(0);
    const float* alpha = attrs->GetFloat(1);
    const bool* highPrecision = attrs->GetBool(2);
    OP_CHECK_IF(beta == nullptr || alpha == nullptr || *beta <= 0.0f || *alpha <= 0.0f,
                OP_LOGE(context->GetNodeName(), "beta and alpha must be positive."), return ge::GRAPH_FAILED);

    const int64_t chunkElements = std::min(outputElementsPerRow, MAX_TILE_COLS);

    // e8m0 scales per row: ceil(EPR/32) groups, rounded up to even (interleaved layout).
    const int64_t groupCount = (outputElementsPerRow + QUANT_BLOCK_SIZE - 1) / QUANT_BLOCK_SIZE;
    const int64_t scaleColNum = (groupCount + 1) / 2 * 2;

    OP_CHECK_IF(ubSize > 0 && chunkElements * BYTES_PER_ELEMENT > static_cast<int64_t>(ubSize * 7 / 8),
                OP_LOGE(context->GetNodeName(), "chunk UB budget exceeds available UB."), return ge::GRAPH_FAILED);

    GroupedSituMxQuantTilingData tiling = {};
    tiling.totalElements = totalElements;
    tiling.outputElementsPerRow = outputElementsPerRow;
    tiling.expertTokenCount = expertTokenCount;
    tiling.chunkElements = chunkElements;
    tiling.scaleColNum = scaleColNum;
    tiling.beta = *beta;
    tiling.alpha = *alpha;
    tiling.highPrecision = (highPrecision != nullptr && *highPrecision) ? 1 : 0;
    tiling.blockSize = static_cast<int32_t>(QUANT_BLOCK_SIZE);

    if (memcpy_s(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity(), &tiling,
                 sizeof(tiling)) != EOK) {
        OP_LOGE(context->GetNodeName(), "Failed to copy tiling data.");
        return ge::GRAPH_FAILED;
    }
    context->GetRawTilingData()->SetDataSize(sizeof(tiling));
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = platformInfo != nullptr ?
                                           platform_ascendc::PlatformAscendC(platformInfo).GetLibApiWorkSpaceSize() :
                                           0;
    return ge::GRAPH_SUCCESS;
}

// TilingParse: cache platform info at compile time for the SuperKernel / GE JIT
// path, so TilingFor* has coreNum/ubSize even when PlatformInfo is null at run.
ge::graphStatus TilingPrepareForGroupedSituMxQuant(gert::TilingParseContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto* compileInfo = context->GetCompiledInfo<GroupedSituMxQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    compileInfo->coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    compileInfo->socVersion = platform.GetSocVersion();
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(GroupedSituMxQuant)
    .Tiling(TilingForGroupedSituMxQuant)
    .TilingParse<GroupedSituMxQuantCompileInfo>(TilingPrepareForGroupedSituMxQuant);
} // namespace optiling
