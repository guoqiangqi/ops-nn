/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file binary_cross_entropy_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/binary_cross_entropy_custom_tiling_data.h"
#include "../../op_kernel/arch35/binary_cross_entropy_custom_tiling_key.h"

namespace optiling {

struct BinaryCrossEntropyCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;  // Multi-core version

// tiling 分发入口
static ge::graphStatus BinaryCrossEntropyCustomTilingFunc(gert::TilingContext* context)
{
    // Get input shape for self_tensor
    const gert::StorageShape* selfShape = context->GetInputShape(0);
    int32_t totalElems = 1;
    for (size_t i = 0; i < selfShape->GetStorageShape().GetDimNum(); i++) {
        totalElems *= selfShape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);
    
    // Get reduction attribute
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* reduction = attrs->GetAttrPointer<char>(0);
    uint32_t reductionMode = 0; // default mean
    if (reduction != nullptr) {
        if (strcmp(reduction, "sum") == 0) {
            reductionMode = 1;
        }
    }
    
    // Check if weight is provided
    bool hasWeight = (context->GetInputShape(2) != nullptr);

    uint32_t elementsPerCore = totalElems / BLOCK_DIM;
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;
    uint32_t tailSize = elementsPerCore % tileSize;
    uint32_t vecLen = 64; // 256 / sizeof(float32) = 64

    BinaryCrossEntropyCustomTilingData *tiling = context->GetTilingData<BinaryCrossEntropyCustomTilingData>();
    tiling->usedCoreNum = BLOCK_DIM;
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->tailSize = tailSize;
    tiling->totalElements = totalElems;
    tiling->vecLen = vecLen;
    tiling->reductionMode = reductionMode;
    tiling->hasWeight = hasWeight ? 1 : 0;

    // Set TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);

    // Set workspace size: 16MB (default base) + space for partial sums
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    size_t requiredWorkspaceBytes = 16L * 1024L * 1024L + BLOCK_DIM * sizeof(float);
    currentWorkspace[0] = requiredWorkspaceBytes + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBinaryCrossEntropyCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(BinaryCrossEntropyCustom).Tiling(BinaryCrossEntropyCustomTilingFunc).TilingParse<BinaryCrossEntropyCustomCompileInfo>(TilingParseForBinaryCrossEntropyCustom);
} // namespace optiling
