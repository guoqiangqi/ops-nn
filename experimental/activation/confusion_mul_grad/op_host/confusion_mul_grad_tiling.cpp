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
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/confusion_mul_grad_tiling_data.h"
#include "../op_kernel/confusion_mul_grad_tiling_key.h"

namespace optiling {

struct ConfusionMulGradCompileInfo {};

static ge::graphStatus ConfusionMulGradTilingFunc(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<ConfusionMulGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* input0Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input0Shape);

    uint32_t totalElems = 1;
    auto dimNum = input0Shape->GetStorageShape().GetDimNum();
    for (size_t i = 0; i < dimNum; i++) {
        totalElems *= static_cast<uint32_t>(input0Shape->GetStorageShape().GetDim(i));
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) { coreNum = 1; }

    uint32_t usedCoreNum = (coreNum < totalElems) ? coreNum : totalElems;
    if (usedCoreNum == 0) { usedCoreNum = 1; }

    uint32_t baseElems = totalElems / usedCoreNum;
    uint32_t pivot = totalElems % usedCoreNum;

    constexpr uint32_t TILE_SIZE_DEFAULT = 2048;
    uint32_t tileSize = TILE_SIZE_DEFAULT;
    uint32_t maxElems = baseElems + (pivot > 0 ? 1u : 0u);
    uint32_t innerLoops = (maxElems + tileSize - 1) / tileSize;

    uint32_t hasReduction = 0;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const gert::ContinuousVector* axesVec = attrs->GetAttrPointer<gert::ContinuousVector>(0);
        if (axesVec != nullptr && axesVec->GetSize() > 0) {
            hasReduction = 1;
        }
    }

    tiling->size = totalElems;
    tiling->baseElems = baseElems;
    tiling->pivot = pivot;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->hasReduction = hasReduction;

    context->SetBlockDim(usedCoreNum);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(usedCoreNum) * sizeof(float);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionMulGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ConfusionMulGrad)
    .Tiling(ConfusionMulGradTilingFunc)
    .TilingParse<ConfusionMulGradCompileInfo>(TilingParseForConfusionMulGrad);
} // namespace optiling
