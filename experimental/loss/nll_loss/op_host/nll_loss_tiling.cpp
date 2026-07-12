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

// Values derived from the shape/attrs/platform and then written into NLLLossTilingData.
struct NLLLossTilingParams {
    uint64_t sampleNum{0};
    uint64_t classNum{0};
    int64_t ignoreIndex{0};
    uint32_t reduction{REDUCTION_MEAN};
    uint32_t isWeightPresent{0};
    int64_t coreNum{1};
    uint64_t bigCoreSampleNum{0};
    uint64_t smallCoreSampleNum{0};
    uint32_t bigCoreNum{0};
    uint64_t tileSampleNum{1};
    uint32_t useVectorPath{0};
};

// x shape: [N, C] (2D) or [C] (1D, N=1).
static ge::graphStatus ParseXShape(gert::TilingContext* context, NLLLossTilingParams& params)
{
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();

    size_t xDimNum = xShape.GetDimNum();
    if (xDimNum == INPUT_TWO_DIM) {
        params.sampleNum = static_cast<uint64_t>(xShape.GetDim(0));
        params.classNum = static_cast<uint64_t>(xShape.GetDim(1));
    } else if (xDimNum == INPUT_ONE_DIM) {
        params.sampleNum = 1;
        params.classNum = static_cast<uint64_t>(xShape.GetDim(0));
    } else {
        OP_LOGE(context, "x only supports 1D or 2D on ascend910b, got dim num %zu", xDimNum);
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(params.sampleNum == 0 || params.classNum == 0,
                OP_LOGE(context, "invalid shape: N=%lu C=%lu", (unsigned long)params.sampleNum,
                        (unsigned long)params.classNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// attrs: reduction (string), ignore_index (int); weight is an optional input.
static ge::graphStatus ParseAttrs(gert::TilingContext* context, NLLLossTilingParams& params)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* reductionStr = attrs->GetAttrPointer<char>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, reductionStr);
    if (strcmp(reductionStr, "none") == 0) {
        params.reduction = REDUCTION_NONE;
    } else if (strcmp(reductionStr, "sum") == 0) {
        params.reduction = REDUCTION_SUM;
    } else if (strcmp(reductionStr, "mean") == 0) {
        params.reduction = REDUCTION_MEAN;
    } else {
        OP_LOGE(context, "reduction must be none/sum/mean, got %s", reductionStr);
        return ge::GRAPH_FAILED;
    }

    const int64_t* ignoreIndexPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ignoreIndexPtr);
    params.ignoreIndex = *ignoreIndexPtr;
    params.isWeightPresent = (context->GetOptionalInputShape(WEIGHT_INDEX) == nullptr) ? 0U : 1U;
    return ge::GRAPH_SUCCESS;
}

// Core split along N: first bigCoreNum cores handle one extra sample.
static void ComputeCoreSplit(int64_t coreNumPlat, NLLLossTilingParams& params)
{
    int64_t coreNum = std::min<int64_t>(coreNumPlat, static_cast<int64_t>(params.sampleNum));
    params.coreNum = std::max<int64_t>(coreNum, 1);
    params.smallCoreSampleNum = params.sampleNum / static_cast<uint64_t>(params.coreNum);
    params.bigCoreNum = static_cast<uint32_t>(params.sampleNum % static_cast<uint64_t>(params.coreNum));
    params.bigCoreSampleNum = params.smallCoreSampleNum + 1;
}

// Element widths for x (self) and target, needed to budget UB tiles.
static ge::graphStatus GetElemWidths(gert::TilingContext* context, uint32_t& typeLen, uint32_t& targetLen)
{
    auto xDescPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDescPtr);
    ge::TypeUtils::GetDataTypeLength(xDescPtr->GetDataType(), typeLen);
    if (typeLen == 0) {
        typeLen = sizeof(float);
    }
    auto targetDescPtr = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDescPtr);
    ge::TypeUtils::GetDataTypeLength(targetDescPtr->GetDataType(), targetLen);
    if (targetLen == 0) {
        targetLen = sizeof(int64_t);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeTileSize(gert::TilingContext* context, uint64_t ubSize, NLLLossTilingParams& params)
{
    uint32_t typeLen = 0;
    uint32_t targetLen = 0;
    OP_CHECK_IF(GetElemWidths(context, typeLen, targetLen) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetElemWidths error"), return ge::GRAPH_FAILED);
    uint64_t usableUb = (ubSize > UB_RESERVE_BYTES) ? (ubSize - UB_RESERVE_BYTES) : ubSize;

    // Vectorised path stages the full [tile, C] x rows in UB (classNum*sizeof(float), plus a raw
    // load buffer classNum*sizeof(T) when T is not float) and gathers x[i,target] / weight[target]
    // with the Gather intrinsic. Per-sample UB = xRowsF + (xRowsRaw) + fixed scratch + target.
    uint64_t xRowsBytes = static_cast<uint64_t>(params.classNum) * sizeof(float);
    if (typeLen != sizeof(float)) {
        xRowsBytes += static_cast<uint64_t>(params.classNum) * typeLen;
    }
    uint64_t perSampleVec = xRowsBytes + targetLen + VEC_SCRATCH_PER_SAMPLE;
    params.useVectorPath = (perSampleVec <= usableUb / VEC_MIN_TILE) ? 1U : 0U;

    uint64_t tileSampleNum = 0;
    if (params.useVectorPath != 0) {
        tileSampleNum = usableUb / perSampleVec;
        tileSampleNum = std::min<uint64_t>(tileSampleNum, VEC_TILE_SAMPLE_CAP);
    } else {
        // Scalar fallback (pathological C): only reduction=none stages y tiles (float + cast).
        uint64_t perSampleScalar = sizeof(float) + typeLen;
        tileSampleNum = usableUb / perSampleScalar;
        tileSampleNum = std::min<uint64_t>(tileSampleNum, TILE_SAMPLE_CAP);
    }
    tileSampleNum = std::min<uint64_t>(tileSampleNum, params.sampleNum);
    params.tileSampleNum = std::max<uint64_t>(tileSampleNum, 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus WriteTilingData(gert::TilingContext* context, const NLLLossTilingParams& params,
                                       NLLLossTilingData* tiling)
{
    OP_CHECK_IF(params.sampleNum > UINT32_MAX || params.classNum > UINT32_MAX ||
                    params.bigCoreSampleNum > UINT32_MAX,
                OP_LOGE(context, "tiling data overflow: shape too large for uint32_t"), return ge::GRAPH_FAILED);

    tiling->ignoreIndex = params.ignoreIndex;
    tiling->sampleNum = static_cast<uint32_t>(params.sampleNum);
    tiling->classNum = static_cast<uint32_t>(params.classNum);
    tiling->reduction = params.reduction;
    tiling->isWeightPresent = params.isWeightPresent;
    tiling->coreNum = static_cast<uint32_t>(params.coreNum);
    tiling->bigCoreSampleNum = static_cast<uint32_t>(params.bigCoreSampleNum);
    tiling->smallCoreSampleNum = static_cast<uint32_t>(params.smallCoreSampleNum);
    tiling->bigCoreNum = params.bigCoreNum;
    tiling->tileSampleNum = static_cast<uint32_t>(params.tileSampleNum);
    tiling->useVectorPath = params.useVectorPath;
    return ge::GRAPH_SUCCESS;
}

// workspace: system workspace (required) + right-sized user reserve for the cross-core reduction.
// Only the multi-core path (coreNum > 1 -> schMode 1) uses the reduction slot; single-core needs none.
// The system workspace (GetLibApiWorkSpaceSize, ~16MB RESERVED_WORKSPACE on ascend910b) is still
// required because the multi-core Finalize calls SyncAll and the kernel reaches its slot through
// GetUserWorkspace (which offsets past that system region).
static ge::graphStatus SetWorkspaceAndTilingKey(gert::TilingContext* context, const NLLLossTilingParams& params)
{
    size_t usrSize = (params.coreNum > 1) ? WS_REDUCE_SLOT_BYTES : 0U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    context->SetTilingKey(params.coreNum == 1 ? NLL_LOSS_TPL_SCH_MODE_0 : NLL_LOSS_TPL_SCH_MODE_1);
    context->SetBlockDim(static_cast<uint32_t>(params.coreNum));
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

    NLLLossTilingParams params;
    OP_CHECK_IF(ParseXShape(context, params) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ParseXShape error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseAttrs(context, params) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ParseAttrs error"),
                return ge::GRAPH_FAILED);
    ComputeCoreSplit(coreNumPlat, params);
    OP_CHECK_IF(ComputeTileSize(context, ubSize, params) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ComputeTileSize error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(WriteTilingData(context, params, tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "WriteTilingData error"), return ge::GRAPH_FAILED);
    return SetWorkspaceAndTilingKey(context, params);
}

static ge::graphStatus TilingParseForNLLLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NLLLoss).Tiling(NLLLossTilingFunc).TilingParse<NLLLossCompileInfo>(TilingParseForNLLLoss);
} // namespace optiling
