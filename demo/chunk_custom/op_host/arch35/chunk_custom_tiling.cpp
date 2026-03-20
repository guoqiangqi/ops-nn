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
 * \file chunk_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/chunk_custom_tiling_data.h"
#include "../../op_kernel/arch35/chunk_custom_tiling_key.h"

namespace optiling {

struct ChunkCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;
const uint32_t TILE_SIZE = 2048;

static ge::graphStatus ChunkCustomTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t totalElems = inputShape->GetStorageShape().GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);

    uint32_t elementsPerCore = totalElems / BLOCK_DIM;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* chunksPtr = attrs->GetAttrPointer<int64_t>(0);
    uint32_t chunks = (chunksPtr != nullptr) ? static_cast<uint32_t>(*chunksPtr) : 4;

    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(1);
    uint32_t dim = (dimPtr != nullptr) ? static_cast<uint32_t>(*dimPtr) : 0;

    uint32_t innerLoops = elementsPerCore / TILE_SIZE;

    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    uint32_t dimSize = static_cast<uint32_t>(xShape.GetDim(dim));
    uint32_t chunkSize = (dimSize + chunks - 1) / chunks;

    uint32_t dimStride = 1;
    for (uint32_t i = dim + 1; i < xShape.GetDimNum(); ++i) {
        dimStride *= static_cast<uint32_t>(xShape.GetDim(i));
    }

    ChunkCustomTilingData* tiling = context->GetTilingData<ChunkCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = TILE_SIZE;
    tiling->innerLoops = innerLoops;
    tiling->chunks = chunks;
    tiling->dim = dim;
    tiling->chunkSize = chunkSize;
    tiling->dimStride = dimStride;
    tiling->inputDimSize = dimSize;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForChunkCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkCustom).Tiling(ChunkCustomTilingFunc).TilingParse<ChunkCustomCompileInfo>(TilingParseForChunkCustom);
} // namespace optiling
