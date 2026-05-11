/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/wts_arq_tiling_data.h"
#include "../op_kernel/wts_arq_tiling_key.h"

namespace optiling {

struct WtsARQCompileInfo {};

constexpr uint32_t DEFAULT_TILE_LENGTH = 2048U;
constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus WtsARQTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* wShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);

    uint64_t totalElems64 = 1U;
    const auto& storageShape = wShape->GetStorageShape();
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        totalElems64 *= static_cast<uint64_t>(storageShape.GetDim(i));
    }
    OP_CHECK_IF(totalElems64 == 0U, OP_LOGE(context, "WtsARQ total elements is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalElems64 > UINT32_MAX, OP_LOGE(context, "WtsARQ total elements exceed uint32 range"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    const uint32_t totalElems = static_cast<uint32_t>(totalElems64);
    const uint32_t usedCoreNum = totalElems < coreNum ? totalElems : coreNum;
    const uint32_t baseElems = totalElems / usedCoreNum;
    const uint32_t pivot = totalElems % usedCoreNum;
    const uint32_t maxElems = baseElems + (pivot > 0U ? 1U : 0U);
    uint32_t innerLoops = (maxElems + DEFAULT_TILE_LENGTH - 1U) / DEFAULT_TILE_LENGTH;
    if (innerLoops == 0U) {
        innerLoops = 1U;
    }

    WtsARQTilingData* tiling = context->GetTilingData<WtsARQTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->baseElems = baseElems;
    tiling->pivot = pivot;
    tiling->tileLength = DEFAULT_TILE_LENGTH;
    tiling->innerLoops = innerLoops;
    tiling->totalElems = totalElems;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* offsetFlagPtr = attrs->GetAttrPointer<bool>(1);
        tiling->offsetFlag = (offsetFlagPtr != nullptr && *offsetFlagPtr) ? 1U : 0U;
    } else {
        tiling->offsetFlag = 0U;
    }
    tiling->qmaxLow = 128.0f;
    tiling->qmaxHigh = 127.0f;
    tiling->qmaxFull = 255.0f;
    tiling->eps = 1.1920929e-07f;

    context->SetBlockDim(usedCoreNum);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), WTS_ARQ_SCH_MODE_DEFAULT);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForWtsARQ([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(WtsARQ).Tiling(WtsARQTilingFunc).TilingParse<WtsARQCompileInfo>(TilingParseForWtsARQ);
} // namespace optiling
