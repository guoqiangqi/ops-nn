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
 * \file contiguous_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/contiguous_custom_tiling_data.h"
#include "../../op_kernel/arch35/contiguous_custom_tiling_key.h"

namespace optiling {

struct ContiguousCustomCompileInfo {};

// tiling 分发入口
static ge::graphStatus ContiguousCustomTilingFunc(gert::TilingContext* context)
{
    // 1. 从context获取输入形状，计算total_elems
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t totalElems = inputShape->GetStorageShape().GetShapeSize();

    // 2. 设置BlockDim为16核
    const uint32_t BLOCK_DIM = 16;
    context->SetBlockDim(BLOCK_DIM);

    // 3. 计算每个核心处理的元素数
    uint32_t elementsPerCore = totalElems / BLOCK_DIM;

    // 4. 设置tiling参数: tile_size=2048, inner_loops
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;

    // 5. 获取memory_format属性(如果有)
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    int64_t memoryFormat = 0;
    const int64_t* memoryFormatPtr = attrs->GetAttrPointer<int64_t>(0);
    if (memoryFormatPtr != nullptr) {
        memoryFormat = *memoryFormatPtr;
    }

    // 6. 设置tiling data到context
    ContiguousCustomTilingData* tiling = context->GetTilingData<ContiguousCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->memoryFormat = memoryFormat;

    // 7. 设置tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // 8. 设置workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForContiguousCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(ContiguousCustom).Tiling(ContiguousCustomTilingFunc).TilingParse<ContiguousCustomCompileInfo>(TilingParseForContiguousCustom);
} // namespace optiling
