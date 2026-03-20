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
 * \file alias_copy_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/alias_copy_custom_tiling_data.h"
#include "../../op_kernel/arch35/alias_copy_custom_tiling_key.h"

namespace optiling {

struct AliasCopyCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;

// tiling 分发入口
static ge::graphStatus AliasCopyCustomTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t totalElems = inputShape->GetStorageShape().GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);

    uint32_t elementsPerCore = totalElems / BLOCK_DIM;

    uint32_t tileSize = 2048;
    // Ensure tileSize doesn't exceed elementsPerCore to avoid innerLoops = 0
    if (tileSize > elementsPerCore) {
        tileSize = elementsPerCore;
    }
    uint32_t innerLoops = elementsPerCore / tileSize;

    AliasCopyCustomTilingData* tiling = context->GetTilingData<AliasCopyCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAliasCopyCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(AliasCopyCustom).Tiling(AliasCopyCustomTilingFunc).TilingParse<AliasCopyCustomCompileInfo>(TilingParseForAliasCopyCustom);
} // namespace optiling
