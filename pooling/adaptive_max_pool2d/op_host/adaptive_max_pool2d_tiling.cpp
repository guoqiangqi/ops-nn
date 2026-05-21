/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file adaptive_max_pool2d_tiling.cpp
 * \brief AdaptiveMaxPool2d Host-side Tiling implementation (arch35)
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/arch35/adaptive_max_pool2d_tiling_data.h"
#include "../op_kernel/arch35/adaptive_max_pool2d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t OUT_BATCH_SIZE = 1024;
constexpr uint32_t ALIGN_BYTES = 32;
constexpr size_t WORKSPACE_NUM = 1;
constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AdaptiveMaxPool2dTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Get workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 3. Get input shape info
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto shape = inputShape->GetStorageShape();
    int64_t dimNum = shape.GetDimNum();

    OP_CHECK_IF(dimNum != 3 && dimNum != 4,
        OP_LOGE(context, "Input must be 3D or 4D, got %ld", dimNum),
        return ge::GRAPH_FAILED);

    // Get input dtype
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();

    // Get indices dtype from output desc
    auto indicesDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::DataType indicesDtype = indicesDesc->GetDataType();

    // Parse dimensions: 4D (N,C,H,W) or 3D (C,H,W)
    uint32_t ncDim, hInDim, wInDim;
    if (dimNum == 4) {
        ncDim = static_cast<uint32_t>(shape.GetDim(0) * shape.GetDim(1));
        hInDim = static_cast<uint32_t>(shape.GetDim(2));
        wInDim = static_cast<uint32_t>(shape.GetDim(3));
    } else {
        ncDim = static_cast<uint32_t>(shape.GetDim(0));
        hInDim = static_cast<uint32_t>(shape.GetDim(1));
        wInDim = static_cast<uint32_t>(shape.GetDim(2));
    }

    // Get output shape to extract outH, outW
    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    auto outShape = outputShape->GetStorageShape();
    int64_t outDimNum = outShape.GetDimNum();

    uint32_t hOutDim, wOutDim;
    if (outDimNum == 4) {
        hOutDim = static_cast<uint32_t>(outShape.GetDim(2));
        wOutDim = static_cast<uint32_t>(outShape.GetDim(3));
    } else {
        hOutDim = static_cast<uint32_t>(outShape.GetDim(1));
        wOutDim = static_cast<uint32_t>(outShape.GetDim(2));
    }

    // 4. Compute tiling data
    AdaptiveMaxPool2dTilingData* tiling = context->GetTilingData<AdaptiveMaxPool2dTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(AdaptiveMaxPool2dTilingData), 0, sizeof(AdaptiveMaxPool2dTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t totalOutputIdx = ncDim * hOutDim * wOutDim;

    // Empty output check
    if (totalOutputIdx == 0) {
        context->SetBlockDim(1);
        uint32_t dTypeX = static_cast<uint32_t>(dataType);
        uint32_t idxTypeKey = (indicesDtype == ge::DT_INT64) ? 1u : 0u;
        ASCENDC_TPL_SEL_PARAM(context, dTypeX, idxTypeKey);
        return ge::GRAPH_SUCCESS;
    }

    tiling->ncDim = ncDim;
    tiling->hInDim = hInDim;
    tiling->wInDim = wInDim;
    tiling->hOutDim = hOutDim;
    tiling->wOutDim = wOutDim;
    tiling->totalOutputIdx = totalOutputIdx;
    tiling->outBatchSize = OUT_BATCH_SIZE;

    // Multi-core split
    int64_t usedCoreNum = (totalOutputIdx < static_cast<uint32_t>(coreNum)) ?
                           totalOutputIdx : coreNum;
    tiling->coreNum = static_cast<uint32_t>(usedCoreNum);
    tiling->blockFactor = totalOutputIdx / static_cast<uint32_t>(usedCoreNum);
    tiling->blockTail = totalOutputIdx % static_cast<uint32_t>(usedCoreNum);

    // UB planning: compute maxCount
    uint32_t typeSize = 4;  // default float
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        typeSize = 2;
    }

    // Reserve output buffers
    uint32_t outValBytes = OUT_BATCH_SIZE * typeSize;
    uint32_t outIdxBytes = OUT_BATCH_SIZE * 4;  // int32 for iteration 1
    if (indicesDtype == ge::DT_INT64) {
        outIdxBytes = OUT_BATCH_SIZE * 8;
    }
    uint64_t availableUB = ubSize - outValBytes - outIdxBytes;

    // Double buffer: two input slots
    uint32_t maxCount = static_cast<uint32_t>(availableUB / (2 * typeSize));

    // Alignment: maxCount must be multiple of ALIGN_BYTES/typeSize
    uint32_t alignElems = ALIGN_BYTES / typeSize;
    maxCount = (maxCount / alignElems) * alignElems;

    // fp16 constraint: int16 index range
    if (dataType == ge::DT_FLOAT16 && maxCount > 32640) {
        maxCount = 32640;
    }

    tiling->maxCount = maxCount;

    context->SetBlockDim(usedCoreNum);

    // 5. Set TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    uint32_t idxTypeKey = (indicesDtype == ge::DT_INT64) ? 1u : 0u;
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, idxTypeKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAdaptiveMaxPool2d(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AdaptiveMaxPool2dCompileInfo {};

IMPL_OP_OPTILING(AdaptiveMaxPool2d)
    .Tiling(AdaptiveMaxPool2dTilingFunc)
    .TilingParse<AdaptiveMaxPool2dCompileInfo>(TilingParseForAdaptiveMaxPool2d);

} // namespace optiling
