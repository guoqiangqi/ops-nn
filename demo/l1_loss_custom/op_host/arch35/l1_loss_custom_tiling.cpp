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
 * \file l1_loss_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/l1_loss_custom_tiling_data.h"
#include "../../op_kernel/arch35/l1_loss_custom_tiling_key.h"

namespace optiling {

struct L1LossCustomCompileInfo {};
const uint32_t BLOCK_DIM = 16;  // 多核版本

// tiling 分发入口
static ge::graphStatus L1LossCustomTilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *x_shape = context->GetInputShape(0);
    int32_t total_elems = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        total_elems *= x_shape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);

    uint32_t elementsPerCore = total_elems / BLOCK_DIM;
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;
    uint32_t tailSize = elementsPerCore % tileSize;
    uint32_t vecLen = 64;

    L1LossCustomTilingData *tiling = context->GetTilingData<L1LossCustomTilingData>();
    tiling->usedCoreNum = BLOCK_DIM;
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->tailSize = tailSize;
    tiling->totalElements = total_elems;
    tiling->vecLen = vecLen;

    // 设置 TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);

    // 设置workspace
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    size_t requiredWorkspaceBytes = 16L * 1024L * 1024L + BLOCK_DIM * sizeof(float);
    currentWorkspace[0] = requiredWorkspaceBytes + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForL1LossCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(L1LossCustom).Tiling(L1LossCustomTilingFunc).TilingParse<L1LossCustomCompileInfo>(TilingParseForL1LossCustom);
} // namespace optiling
