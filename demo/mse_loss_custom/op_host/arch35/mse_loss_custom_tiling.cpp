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
 * \file mse_loss_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include <string.h>
#include "../../op_kernel/arch35/mse_loss_custom_tiling_data.h"
#include "../../op_kernel/arch35/mse_loss_custom_tiling_key.h"

namespace optiling {

struct MseLossCustomCompileInfo {};
const uint32_t BLOCK_DIM = 16;

// tiling 分发入口
static ge::graphStatus MseLossCustomTilingFunc(gert::TilingContext* context)
{
    MseLossCustomTilingData tiling;

    // 获取输入shape
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    int32_t totalElems = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalElems *= inputShape->GetStorageShape().GetDim(i);
    }

    // 获取reduction属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* reduction = attrs->GetAttrPointer<char>(0);
    uint32_t reductionMode = 0; // 默认mean
    if (reduction != nullptr) {
        if (strcmp(reduction, "sum") == 0) {
            reductionMode = 1;
        } else if (strcmp(reduction, "none") == 0) {
            reductionMode = 2;
        }
    }

    context->SetBlockDim(BLOCK_DIM);

    uint32_t elementsPerCore = totalElems / BLOCK_DIM;
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;
    uint32_t tailSize = elementsPerCore % tileSize;

    tiling.usedCoreNum = BLOCK_DIM;
    tiling.elementsPerCore = elementsPerCore;
    tiling.tileSize = tileSize;
    tiling.innerLoops = innerLoops;
    tiling.tailSize = tailSize;
    tiling.totalElements = totalElems;
    tiling.reductionMode = reductionMode;

    // 设置Tiling数据
    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu", sizeof(tiling),
            rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);

    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    // 设置TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    size_t requiredWorkspaceBytes = 16L * 1024L * 1024L + BLOCK_DIM * sizeof(float);
    currentWorkspace[0] = requiredWorkspaceBytes;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMseLossCustom([[maybe_unused]] gert::TilingParseContext* context)
{}

// tiling注册入口.
IMPL_OP_OPTILING(MseLossCustom)
    .Tiling(MseLossCustomTilingFunc)
    .TilingParse<MseLossCustomCompileInfo>(TilingParseForMseLossCustom);
} // namespace optiling
