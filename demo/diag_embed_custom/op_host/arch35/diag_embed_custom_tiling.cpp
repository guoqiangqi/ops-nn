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
 * \file diag_embed_custom_tiling.cpp
 * \brief diag_embed_custom tiling implementation
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/diag_embed_custom_tiling_data.h"
#include "../../op_kernel/arch35/diag_embed_custom_tiling_key.h"

namespace optiling {

struct DiagEmbedCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;

// tiling 分发入口
static ge::graphStatus DiagEmbedCustomTilingFunc(gert::TilingContext* context)
{
    // Get input shape
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t n = inputShape->GetStorageShape().GetDim(0);
    
    // Get attributes
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* offsetPtr = attrs->GetAttrPointer<int64_t>(0);
    int32_t offset = (offsetPtr != nullptr) ? static_cast<int32_t>(*offsetPtr) : 0;
    
    // Calculate output size
    uint32_t outputSize = n + (offset >= 0 ? offset : -offset);
    
    // Set block dim
    uint32_t blockDim = (n < BLOCK_DIM) ? n : BLOCK_DIM;
    context->SetBlockDim(blockDim);
    
    // Calculate elements per core
    uint32_t elementsPerCore = n / blockDim;
    
    // Tiling strategy
    uint32_t tileSize = 64;  // Process 64 elements per tile
    uint32_t innerLoops = (elementsPerCore + tileSize - 1) / tileSize;
    
    // Set tiling data
    DiagEmbedCustomTilingData* tiling = context->GetTilingData<DiagEmbedCustomTilingData>();
    tiling->n = n;
    tiling->offset = offset;
    tiling->outputSize = outputSize;
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    
    // Set tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(DIAG_EMBED_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    
    // Set workspace size (no workspace needed)
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDiagEmbedCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(DiagEmbedCustom).Tiling(DiagEmbedCustomTilingFunc).TilingParse<DiagEmbedCustomCompileInfo>(TilingParseForDiagEmbedCustom);

} // namespace optiling
