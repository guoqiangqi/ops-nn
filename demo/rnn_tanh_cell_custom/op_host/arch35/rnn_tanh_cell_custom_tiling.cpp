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
 * \file rnn_tanh_cell_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/rnn_tanh_cell_custom_tiling_data.h"
#include "../../op_kernel/arch35/rnn_tanh_cell_custom_tiling_key.h"

namespace optiling {

struct RnnTanhCellCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;
const uint32_t TILE_SIZE = 128;

// tiling 分发入口
static ge::graphStatus RnnTanhCellCustomTilingFunc(gert::TilingContext* context)
{
    // Get input shapes
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    const gert::StorageShape* hxShape = context->GetInputShape(1);
    
    uint32_t totalElems = inputShape->GetStorageShape().GetShapeSize();
    
    // Core partitioning
    uint32_t elementsPerCore = totalElems / BLOCK_DIM;
    
    // Tiling strategy
    uint32_t innerLoops = elementsPerCore / TILE_SIZE;
    
    // Set block dim
    context->SetBlockDim(BLOCK_DIM);
    
    // Set tiling data
    RnnTanhCellCustomTilingData *tiling = context->GetTilingData<RnnTanhCellCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = TILE_SIZE;
    tiling->innerLoops = innerLoops;
    tiling->batchSize = 0;
    tiling->inputSize = 0;
    tiling->hiddenSize = 0;
    
    // Set TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    
    // Set workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRnnTanhCellCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(RnnTanhCellCustom).Tiling(RnnTanhCellCustomTilingFunc).TilingParse<RnnTanhCellCustomCompileInfo>(TilingParseForRnnTanhCellCustom);
} // namespace optiling
