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
 * \file nll_loss_tiling.cpp
 * \brief NLLLoss tiling (ascend910b). Split dimension = N (samples).
 */
#include <algorithm>
#include <cstring>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/nll_loss_tiling_data.h"
#include "../op_kernel/nll_loss_tiling_key.h"

namespace optiling {

// User workspace for the multi-core cross-core reduction: the kernel atomic-adds a single shared
// slot of NLL_SLOT_STRIDE(=16) floats holding [lossSum, twSum] (rest padding), then core 0 reads it.
// One 512B cache line keeps the atomic-add DataCopy + SINGLE_CACHE_LINE dcci cache-line aligned, and
// is reached in the kernel via GetUserWorkspace (past the ~16MB RESERVED_WORKSPACE system region).
// The previous code reserved a fixed 16MB here, of which the vectorised kernel used only 64 bytes.
constexpr size_t WS_REDUCE_SLOT_BYTES = 512U;
constexpr uint32_t REDUCTION_NONE = 0;
constexpr uint32_t REDUCTION_MEAN = 1;
constexpr uint32_t REDUCTION_SUM = 2;
constexpr uint32_t WEIGHT_INDEX = 2;
constexpr uint32_t INPUT_ONE_DIM = 1;
constexpr uint32_t INPUT_TWO_DIM = 2;
constexpr uint64_t UB_RESERVE_BYTES = 16U * 1024U; // margin for staging buffers + alignment padding
constexpr uint32_t TILE_SAMPLE_CAP = 8192U;        // upper bound on samples staged per tile (scalar fallback)
constexpr uint32_t VEC_TILE_SAMPLE_CAP = 4096U;    // upper bound on samples per tile (vectorised path)
constexpr uint32_t VEC_MIN_TILE = 16U;             // need room for at least this many samples to vectorise
// Per-sample UB overhead of the vectorised path, excluding the staged x rows (classNum*sizeof(float)
// plus, for non-float T, classNum*sizeof(T) for the raw load). Covers tgtF/idx/offset/gather/loss/
// wEff/reduce/zeros/base scratch tensors with margin for 32B alignment padding.
constexpr uint32_t VEC_SCRATCH_PER_SAMPLE = 64U;

struct NLLLossCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("NLLLoss", "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NLLLossTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("NLLLoss", "context is nullptr"), return ge::GRAPH_FAILED);
    NLLLossTilingData* tiling = context->GetTilingData<NLLLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(NLLLossTilingData), 0, sizeof(NLLLossTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNumPlat = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNumPlat) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // x shape: [N, C] (2D) or [C] (1D, N=1).
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    auto xDescPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDescPtr);

    uint64_t sampleNum = 0;
    uint64_t classNum = 0;
    size_t xDimNum = xShape.GetDimNum();
    if (xDimNum == INPUT_TWO_DIM) {
        sampleNum = static_cast<uint64_t>(xShape.GetDim(0));
        classNum = static_cast<uint64_t>(xShape.GetDim(1));
    } else if (xDimNum == INPUT_ONE_DIM) {
        sampleNum = 1;
        classNum = static_cast<uint64_t>(xShape.GetDim(0));
    } else {
        OP_LOGE(context, "x only supports 1D or 2D on ascend910b, got dim num %zu", xDimNum);
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(sampleNum == 0 || classNum == 0,
                OP_LOGE(context, "invalid shape: N=%lu C=%lu", (unsigned long)sampleNum, (unsigned long)classNum),
                return ge::GRAPH_FAILED);

    // attrs: reduction (string), ignore_index (int)
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* reductionStr = attrs->GetAttrPointer<char>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, reductionStr);
    uint32_t reduction = REDUCTION_MEAN;
    if (strcmp(reductionStr, "none") == 0) {
        reduction = REDUCTION_NONE;
    } else if (strcmp(reductionStr, "sum") == 0) {
        reduction = REDUCTION_SUM;
    } else if (strcmp(reductionStr, "mean") == 0) {
        reduction = REDUCTION_MEAN;
    } else {
        OP_LOGE(context, "reduction must be none/sum/mean, got %s", reductionStr);
        return ge::GRAPH_FAILED;
    }
    const int64_t* ignoreIndexPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ignoreIndexPtr);

    uint32_t isWeightPresent = (context->GetOptionalInputShape(WEIGHT_INDEX) == nullptr) ? 0U : 1U;

    // Core split along N: first bigCoreNum cores handle one extra sample.
    int64_t coreNum = std::min<int64_t>(coreNumPlat, static_cast<int64_t>(sampleNum));
    coreNum = std::max<int64_t>(coreNum, 1);
    uint64_t smallCoreSampleNum = sampleNum / static_cast<uint64_t>(coreNum);
    uint32_t bigCoreNum = static_cast<uint32_t>(sampleNum % static_cast<uint64_t>(coreNum));
    uint64_t bigCoreSampleNum = smallCoreSampleNum + 1;

    // Element widths for x (self) and target, needed to budget UB tiles.
    uint32_t typeLen = 0;
    ge::TypeUtils::GetDataTypeLength(xDescPtr->GetDataType(), typeLen);
    if (typeLen == 0) {
        typeLen = sizeof(float);
    }
    auto targetDescPtr = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDescPtr);
    uint32_t targetLen = 0;
    ge::TypeUtils::GetDataTypeLength(targetDescPtr->GetDataType(), targetLen);
    if (targetLen == 0) {
        targetLen = sizeof(int64_t);
    }
    uint64_t usableUb = (ubSize > UB_RESERVE_BYTES) ? (ubSize - UB_RESERVE_BYTES) : ubSize;

    // Vectorised path stages the full [tile, C] x rows in UB (classNum*sizeof(float), plus a raw
    // load buffer classNum*sizeof(T) when T is not float) and gathers x[i,target] / weight[target]
    // with the Gather intrinsic. Per-sample UB = xRowsF + (xRowsRaw) + fixed scratch + target.
    uint64_t xRowsBytes = static_cast<uint64_t>(classNum) * sizeof(float);
    if (typeLen != sizeof(float)) {
        xRowsBytes += static_cast<uint64_t>(classNum) * typeLen;
    }
    uint64_t perSampleVec = xRowsBytes + targetLen + VEC_SCRATCH_PER_SAMPLE;
    uint32_t useVectorPath = (perSampleVec <= usableUb / VEC_MIN_TILE) ? 1U : 0U;

    uint64_t tileSampleNum = 0;
    if (useVectorPath != 0) {
        tileSampleNum = usableUb / perSampleVec;
        tileSampleNum = std::min<uint64_t>(tileSampleNum, VEC_TILE_SAMPLE_CAP);
    } else {
        // Scalar fallback (pathological C): only reduction=none stages y tiles (float + cast).
        uint64_t perSampleScalar = sizeof(float) + typeLen;
        tileSampleNum = usableUb / perSampleScalar;
        tileSampleNum = std::min<uint64_t>(tileSampleNum, TILE_SAMPLE_CAP);
    }
    tileSampleNum = std::min<uint64_t>(tileSampleNum, sampleNum);
    tileSampleNum = std::max<uint64_t>(tileSampleNum, 1);

    OP_CHECK_IF(sampleNum > UINT32_MAX || classNum > UINT32_MAX || bigCoreSampleNum > UINT32_MAX,
                OP_LOGE(context, "tiling data overflow: shape too large for uint32_t"), return ge::GRAPH_FAILED);

    tiling->ignoreIndex = *ignoreIndexPtr;
    tiling->sampleNum = static_cast<uint32_t>(sampleNum);
    tiling->classNum = static_cast<uint32_t>(classNum);
    tiling->reduction = reduction;
    tiling->isWeightPresent = isWeightPresent;
    tiling->coreNum = static_cast<uint32_t>(coreNum);
    tiling->bigCoreSampleNum = static_cast<uint32_t>(bigCoreSampleNum);
    tiling->smallCoreSampleNum = static_cast<uint32_t>(smallCoreSampleNum);
    tiling->bigCoreNum = bigCoreNum;
    tiling->tileSampleNum = static_cast<uint32_t>(tileSampleNum);
    tiling->useVectorPath = useVectorPath;

    // workspace: system workspace (required) + right-sized user reserve for the cross-core reduction.
    // Only the multi-core path (coreNum > 1 -> schMode 1) uses the reduction slot; single-core needs none.
    // The system workspace (GetLibApiWorkSpaceSize, ~16MB RESERVED_WORKSPACE on ascend910b) is still
    // required because the multi-core Finalize calls SyncAll and the kernel reaches its slot through
    // GetUserWorkspace (which offsets past that system region).
    size_t usrSize = (coreNum > 1) ? WS_REDUCE_SLOT_BYTES : 0U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    context->SetTilingKey(coreNum == 1 ? NLL_LOSS_TPL_SCH_MODE_0 : NLL_LOSS_TPL_SCH_MODE_1);
    context->SetBlockDim(static_cast<uint32_t>(coreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForNLLLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NLLLoss).Tiling(NLLLossTilingFunc).TilingParse<NLLLossCompileInfo>(TilingParseForNLLLoss);
} // namespace optiling
