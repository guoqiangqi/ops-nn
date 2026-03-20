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
 * \file size_custom_tiling.cpp
 * \brief
 */

#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/size_custom_tiling_data.h"
#include "../../op_kernel/arch35/size_custom_tiling_key.h"

namespace optiling {

struct SizeCustomCompileInfo {};

// tiling 分发入口
static ge::graphStatus SizeCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入shape
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t inputNdim = inputShape->GetStorageShape().GetDimNum();
    uint32_t totalElems = inputShape->GetStorageShape().GetShapeSize();

    // Size算子是元数据操作，使用单核
    const uint32_t BLOCK_DIM = 1;
    context->SetBlockDim(BLOCK_DIM);

    // 计算每个核处理的元素数
    uint32_t elementsPerCore = totalElems;

    // 设置tiling策略
    uint32_t tileSize = (totalElems > 0) ? std::min(256u, totalElems) : 1;
    uint32_t innerLoops = (tileSize > 0) ? elementsPerCore / tileSize : 1;

    // 填充tiling数据
    SizeCustomTilingData* tiling = context->GetTilingData<SizeCustomTilingData>();
    tiling->inputNdim = inputNdim;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->elementsPerCore = elementsPerCore;
    
    // 填充各维度大小
    for (uint32_t i = 0; i < inputNdim && i < 8; ++i) {
        tiling->inputDims[i] = inputShape->GetStorageShape().GetDim(i);
    }

    // 设置tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // 设置workspace大小为0（Size算子不需要workspace）
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSizeCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(SizeCustom).Tiling(SizeCustomTilingFunc).TilingParse<SizeCustomCompileInfo>(TilingParseForSizeCustom);
} // namespace optiling
