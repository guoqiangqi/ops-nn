/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! \file attention_residuals_phase1_tiling.cpp
 *  \brief Pure-AIV tiling for AttentionResidualsPhase1 on Ascend 950.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/attention_residuals_phase1_tiling_data.h"

namespace optiling {
namespace {
constexpr size_t BLOCK_RESIDUAL_INDEX = 0;
constexpr size_t EFFECTIVE_QUERY_INDEX = 1;
constexpr size_t VALID_BLOCKS_INDEX = 2;
constexpr size_t OUTPUT_M_INDEX = 0;
constexpr size_t OUTPUT_O_INDEX = 1;
constexpr size_t OUTPUT_L_INDEX = 2;
constexpr size_t EPSILON_ATTR_INDEX = 0;
constexpr uint64_t VECTOR_ALIGN_BYTES = 256;
constexpr uint64_t STATS_GM_ALIGN_BYTES = 32;
constexpr uint64_t UB_RESERVE_BYTES = 32U * 1024U;
constexpr uint64_t LOCAL_VECTOR_NUM = 5;
constexpr uint64_t AUXILIARY_BUFFER_BYTES = 32 + 2 * VECTOR_ALIGN_BYTES;
constexpr uint64_t MAX_HISTORY_BLOCKS = 8;
constexpr uint64_t STATS_ALIGN_ELEMS = STATS_GM_ALIGN_BYTES / sizeof(float);
constexpr float DEFAULT_EPSILON = 1.0e-6F;

struct AttentionResidualsPhase1CompileInfo {
    uint32_t aivCoreNum = 0;
    uint64_t ubSize = 0;
};

bool IsPositiveShape(const gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

bool CanMultiply(uint64_t lhs, uint64_t rhs)
{
    return lhs == 0 || rhs <= std::numeric_limits<uint64_t>::max() / lhs;
}

ge::graphStatus ValidateDtypes(gert::TilingContext* context)
{
    const std::set<size_t> floatInputs = {BLOCK_RESIDUAL_INDEX, EFFECTIVE_QUERY_INDEX};
    for (size_t index : floatInputs) {
        const auto* desc = context->GetInputDesc(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE(context, "input %zu must be float32.", index), return ge::GRAPH_FAILED);
    }
    const auto* validBlocksDesc = context->GetInputDesc(VALID_BLOCKS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, validBlocksDesc);
    OP_CHECK_IF(validBlocksDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE(context, "valid_blocks must be int32."), return ge::GRAPH_FAILED);
    for (size_t index : {OUTPUT_M_INDEX, OUTPUT_O_INDEX, OUTPUT_L_INDEX}) {
        const auto* desc = context->GetOutputDesc(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE(context, "output %zu must be float32.", index), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadAndValidateShapes(gert::TilingContext* context, AttentionResidualsPhase1TilingData& tiling)
{
    const auto* blockResidual = context->GetInputShape(BLOCK_RESIDUAL_INDEX);
    const auto* effectiveQuery = context->GetInputShape(EFFECTIVE_QUERY_INDEX);
    const auto* validBlocks = context->GetInputShape(VALID_BLOCKS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockResidual);
    OP_CHECK_NULL_WITH_CONTEXT(context, effectiveQuery);
    OP_CHECK_NULL_WITH_CONTEXT(context, validBlocks);

    const gert::Shape& vShape = blockResidual->GetStorageShape();
    const gert::Shape& qShape = effectiveQuery->GetStorageShape();
    const gert::Shape& validShape = validBlocks->GetStorageShape();
    OP_CHECK_IF(vShape.GetDimNum() != 3 || qShape.GetDimNum() != 2 || validShape.GetDimNum() != 1,
                OP_LOGE(context, "expected V rank 3, Q rank 2, valid_blocks rank 1."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsPositiveShape(vShape) || !IsPositiveShape(qShape) || !IsPositiveShape(validShape),
                OP_LOGE(context, "all input dimensions must be positive."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(validShape.GetDim(0) != 1,
                OP_LOGE(context, "valid_blocks shape must be [1]."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qShape.GetDim(1) != vShape.GetDim(2),
                OP_LOGE(context, "Q hidden dimension must equal V hidden dimension."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(vShape.GetDim(1) > static_cast<int64_t>(MAX_HISTORY_BLOCKS),
                OP_LOGE(context, "history capacity N must be in [1, %lu].", MAX_HISTORY_BLOCKS),
                return ge::GRAPH_FAILED);

    tiling.totalT = static_cast<uint64_t>(vShape.GetDim(0));
    tiling.totalN = static_cast<uint64_t>(vShape.GetDim(1));
    tiling.totalD = static_cast<uint64_t>(vShape.GetDim(2));
    tiling.totalS = static_cast<uint64_t>(qShape.GetDim(0));
    OP_CHECK_IF(!CanMultiply(tiling.totalT, tiling.totalN) || !CanMultiply(tiling.totalS, tiling.totalD) ||
                    !CanMultiply(tiling.totalT * tiling.totalN, tiling.totalD) ||
                    !CanMultiply(tiling.totalT, tiling.totalS) ||
                    !CanMultiply(tiling.totalT * tiling.totalS, tiling.totalD),
                OP_LOGE(context, "input or output element count overflows uint64."), return ge::GRAPH_FAILED);
    return ValidateDtypes(context);
}

ge::graphStatus SelectBaseD(gert::TilingContext* context, uint64_t ubSize,
                            AttentionResidualsPhase1TilingData& tiling)
{
    OP_CHECK_IF(ubSize <= UB_RESERVE_BYTES + AUXILIARY_BUFFER_BYTES,
                OP_LOGE(context, "UB size %lu is insufficient.", ubSize), return ge::GRAPH_FAILED);
    const uint64_t alignElems = VECTOR_ALIGN_BYTES / sizeof(float);
    const uint64_t usableBytes = ubSize - UB_RESERVE_BYTES - AUXILIARY_BUFFER_BYTES;
    uint64_t maxElems = usableBytes / (LOCAL_VECTOR_NUM * sizeof(float));
    maxElems = maxElems / alignElems * alignElems;
    OP_CHECK_IF(maxElems == 0, OP_LOGE(context, "no aligned D tile fits in UB."), return ge::GRAPH_FAILED);
    const uint64_t baseD = std::min(tiling.totalD, maxElems);
    OP_CHECK_IF(baseD > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "baseD exceeds uint32."), return ge::GRAPH_FAILED);
    tiling.baseD = static_cast<uint32_t>(baseD);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AttentionResidualsPhase1Tiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AttentionResidualsPhase1TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
                OP_LOGE(context, "failed to initialize tiling data."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadAndValidateShapes(context, *tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "shape or dtype validation failed."), return ge::GRAPH_FAILED);

    const auto* compileInfo = context->GetCompileInfo<AttentionResidualsPhase1CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_CHECK_IF(compileInfo->aivCoreNum == 0 || compileInfo->ubSize == 0,
                OP_LOGE(context, "invalid platform info: aivCoreNum=%u, ubSize=%lu.", compileInfo->aivCoreNum,
                        compileInfo->ubSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(SelectBaseD(context, compileInfo->ubSize, *tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "failed to select baseD."), return ge::GRAPH_FAILED);

    const uint64_t totalWorkUnits = tiling->totalT * tiling->totalS;
    const uint64_t rawWorkUnitsPerCore =
        Ops::Base::CeilDiv(totalWorkUnits, static_cast<uint64_t>(compileInfo->aivCoreNum));
    OP_CHECK_IF(rawWorkUnitsPerCore > std::numeric_limits<uint64_t>::max() - STATS_ALIGN_ELEMS + 1,
                OP_LOGE(context, "work-unit alignment overflows uint64."), return ge::GRAPH_FAILED);
    const uint64_t alignedWorkUnitsPerCore =
        Ops::Base::CeilDiv(rawWorkUnitsPerCore, STATS_ALIGN_ELEMS) * STATS_ALIGN_ELEMS;
    tiling->workUnitsPerCore = std::min(totalWorkUnits, alignedWorkUnitsPerCore);
    const uint64_t usedCoreNum = Ops::Base::CeilDiv(totalWorkUnits, tiling->workUnitsPerCore);
    OP_CHECK_IF(usedCoreNum == 0 || usedCoreNum > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "invalid used core count %lu.", usedCoreNum), return ge::GRAPH_FAILED);
    tiling->usedCoreNum = static_cast<uint32_t>(usedCoreNum);
    tiling->lastCoreWorkUnits = totalWorkUnits - (usedCoreNum - 1U) * tiling->workUnitsPerCore;

    const auto* attrs = context->GetAttrs();
    const float* epsilon = attrs == nullptr ? nullptr : attrs->GetFloat(EPSILON_ATTR_INDEX);
    tiling->epsilon = epsilon == nullptr ? DEFAULT_EPSILON : *epsilon;
    OP_CHECK_IF(!std::isfinite(tiling->epsilon) || tiling->epsilon <= 0.0F,
                OP_LOGE(context, "epsilon must be finite and greater than 0."), return ge::GRAPH_FAILED);

    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = 0;
    context->SetBlockDim(tiling->usedCoreNum);
    context->SetTilingKey(0);
    OP_LOGD(context,
            "AttentionResidualsPhase1 pure AIV: T=%lu N=%lu S=%lu D=%lu cores=%u baseD=%u epsilon=%f.",
            tiling->totalT, tiling->totalN, tiling->totalS, tiling->totalD, tiling->usedCoreNum, tiling->baseD,
            tiling->epsilon);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Parse(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* compileInfo = context->GetCompiledInfo<AttentionResidualsPhase1CompileInfo>();
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->aivCoreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->aivCoreNum == 0 || compileInfo->ubSize == 0,
                OP_LOGE(context, "invalid platform info: aivCoreNum=%u, ubSize=%lu.", compileInfo->aivCoreNum,
                        compileInfo->ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(AttentionResidualsPhase1)
    .Tiling(AttentionResidualsPhase1Tiling)
    .TilingParse<AttentionResidualsPhase1CompileInfo>(Parse);
} // namespace optiling
