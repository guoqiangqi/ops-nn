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
 * \file adaptive_max_pool2d_tiling.cpp
 * \brief AdaptiveMaxPool2d Host-side Tiling for arch35 (Ascend950)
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

constexpr uint32_t OUT_BATCH_SIZE = 1024U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t ALIGN_BYTES = 32U;
constexpr uint32_t INPUT_DOUBLE_BUFFER = 2U;

// Get platform info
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
    // 1. Platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 3. Get input shape
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    size_t dimNum = storageShape.GetDimNum();
    OP_CHECK_IF(dimNum != 3 && dimNum != 4,
                OP_LOGE(context, "input must be 3D or 4D, got %zu", dimNum),
                return ge::GRAPH_FAILED);

    // 4. Get dtype info
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType xDtype = inputDesc->GetDataType();

    auto outputIdxDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputIdxDesc);
    ge::DataType idxDtype = outputIdxDesc->GetDataType();

    // 5. Parse dimensions (with overflow validation)
    uint32_t ncDim, hInDim, wInDim;
    if (dimNum == 4) {
        int64_t ncDim64 = storageShape.GetDim(0) * storageShape.GetDim(1);
        OP_CHECK_IF(ncDim64 <= 0 || ncDim64 > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE(context, "N*C out of uint32 range: %ld", ncDim64),
                    return ge::GRAPH_FAILED);
        ncDim = static_cast<uint32_t>(ncDim64);
        int64_t h64 = storageShape.GetDim(2);
        int64_t w64 = storageShape.GetDim(3);
        OP_CHECK_IF(h64 <= 0 || w64 <= 0 || h64 > static_cast<int64_t>(UINT32_MAX) ||
                    w64 > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE(context, "hInDim/wInDim out of range: h=%ld, w=%ld", h64, w64),
                    return ge::GRAPH_FAILED);
        hInDim = static_cast<uint32_t>(h64);
        wInDim = static_cast<uint32_t>(w64);
    } else {
        int64_t nc64 = storageShape.GetDim(0);
        OP_CHECK_IF(nc64 <= 0 || nc64 > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE(context, "C out of uint32 range: %ld", nc64),
                    return ge::GRAPH_FAILED);
        ncDim = static_cast<uint32_t>(nc64);
        int64_t h64 = storageShape.GetDim(1);
        int64_t w64 = storageShape.GetDim(2);
        OP_CHECK_IF(h64 <= 0 || w64 <= 0 || h64 > static_cast<int64_t>(UINT32_MAX) ||
                    w64 > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE(context, "hInDim/wInDim out of range: h=%ld, w=%ld", h64, w64),
                    return ge::GRAPH_FAILED);
        hInDim = static_cast<uint32_t>(h64);
        wInDim = static_cast<uint32_t>(w64);
    }

    // 6. Get output_size attribute (with validation)
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto outputSizeAttr = attrs->GetListInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputSizeAttr);
    const int64_t* outputSizeData = outputSizeAttr->GetData();
    size_t outputSizeLen = outputSizeAttr->GetSize();
    OP_CHECK_IF(outputSizeLen != 1 && outputSizeLen != 2,
                OP_LOGE(context, "output_size must have 1 or 2 elements, got %zu", outputSizeLen),
                return ge::GRAPH_FAILED);

    uint32_t hOutDim, wOutDim;
    if (outputSizeLen == 1) {
        OP_CHECK_IF(outputSizeData[0] <= 0,
                    OP_LOGE(context, "output_size[0] must be positive, got %ld", outputSizeData[0]),
                    return ge::GRAPH_FAILED);
        hOutDim = static_cast<uint32_t>(outputSizeData[0]);
        wOutDim = hOutDim;
    } else {
        OP_CHECK_IF(outputSizeData[0] <= 0 || outputSizeData[1] <= 0,
                    OP_LOGE(context, "output_size values must be positive, got [%ld, %ld]",
                            outputSizeData[0], outputSizeData[1]),
                    return ge::GRAPH_FAILED);
        hOutDim = static_cast<uint32_t>(outputSizeData[0]);
        wOutDim = static_cast<uint32_t>(outputSizeData[1]);
    }

    // 7. Compute total output points and core distribution (overflow-safe)
    uint64_t totalOutputIdx64 = static_cast<uint64_t>(ncDim) * hOutDim * wOutDim;
    OP_CHECK_IF(totalOutputIdx64 > UINT32_MAX,
                OP_LOGE(context, "totalOutputIdx overflows uint32: %lu", totalOutputIdx64),
                return ge::GRAPH_FAILED);
    uint32_t totalOutputIdx = static_cast<uint32_t>(totalOutputIdx64);

    uint32_t usedCoreNum;
    if (totalOutputIdx == 0) {
        usedCoreNum = 1;
    } else {
        usedCoreNum = static_cast<uint32_t>((totalOutputIdx < static_cast<uint32_t>(coreNum))
                                             ? totalOutputIdx : coreNum);
    }
    uint32_t blockFactor = totalOutputIdx / usedCoreNum;
    uint32_t blockTail = totalOutputIdx % usedCoreNum;

    // 8. Compute maxCount based on UB budget
    //    Available UB = ubSize - outputValBuf - outputIdxBuf
    //    Each inputBuf slot: maxCount * sizeof(T)
    //    Double buffer: 2 input slots
    uint32_t valTypeSize = 0;
    switch (xDtype) {
        case ge::DT_FLOAT:   valTypeSize = 4; break;
        case ge::DT_FLOAT16: valTypeSize = 2; break;
        case ge::DT_BF16:    valTypeSize = 2; break;
        default: valTypeSize = 4; break;
    }
    uint32_t idxTypeSize = (idxDtype == ge::DT_INT64) ? 8 : 4;

    uint32_t outValBufSize = CeilAlign(OUT_BATCH_SIZE * valTypeSize, ALIGN_BYTES);
    uint32_t outIdxBufSize = CeilAlign(OUT_BATCH_SIZE * idxTypeSize, ALIGN_BYTES);
    // Reserve 2x32B for temporary scratch buffers used by VF functions
    constexpr uint32_t TMP_BUF_SIZE = 2U * ALIGN_BYTES;
    uint64_t availableUB = ubSize - outValBufSize - outIdxBufSize - TMP_BUF_SIZE;

    uint32_t maxCount = static_cast<uint32_t>(availableUB / (INPUT_DOUBLE_BUFFER * valTypeSize));
    // Align maxCount down to 32B alignment granularity
    uint32_t alignGranularity = ALIGN_BYTES / valTypeSize;
    maxCount = (maxCount / alignGranularity) * alignGranularity;

    // fp16 special constraint: half reduce uses int16 internal index, max range = 32640
    // bf16 does NOT have this limit (bf16 uses int32 internally since it computes in float)
    if (xDtype == ge::DT_FLOAT16 && maxCount > 32640) {
        maxCount = 32640;
    }

    // 9. Fill TilingData
    AdaptiveMaxPool2dTilingData* tiling = context->GetTilingData<AdaptiveMaxPool2dTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(AdaptiveMaxPool2dTilingData), 0, sizeof(AdaptiveMaxPool2dTilingData)) != EOK,
        OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);

    tiling->ncDim = ncDim;
    tiling->hInDim = hInDim;
    tiling->wInDim = wInDim;
    tiling->hOutDim = hOutDim;
    tiling->wOutDim = wOutDim;
    tiling->coreNum = usedCoreNum;
    tiling->totalOutputIdx = totalOutputIdx;
    tiling->blockFactor = blockFactor;
    tiling->blockTail = blockTail;
    tiling->maxCount = maxCount;
    tiling->outBatchSize = OUT_BATCH_SIZE;

    // 10. Set block dim
    context->SetBlockDim(usedCoreNum);

    // 11. Set TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(xDtype);
    uint32_t dTypeIdx = static_cast<uint32_t>(idxDtype);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, dTypeIdx);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAdaptiveMaxPool2d([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AdaptiveMaxPool2dCompileInfo {};

IMPL_OP_OPTILING(AdaptiveMaxPool2d)
    .Tiling(AdaptiveMaxPool2dTilingFunc)
    .TilingParse<AdaptiveMaxPool2dCompileInfo>(TilingParseForAdaptiveMaxPool2d);

} // namespace optiling
