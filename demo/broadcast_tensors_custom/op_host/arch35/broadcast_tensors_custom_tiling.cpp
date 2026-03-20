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
 * \file broadcast_tensors_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/broadcast_tensors_custom_tiling_data.h"
#include "../../op_kernel/arch35/broadcast_tensors_custom_tiling_key.h"

namespace optiling {

struct BroadcastTensorsCustomCompileInfo {};

const uint32_t BLOCK_DIM = 16;

// tiling 分发入口
static ge::graphStatus BroadcastTensorsCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输出tensor的shape（broadcast后的结果shape）
    const gert::StorageShape* outputShape = context->GetOutputShape(0);
    uint32_t totalElems = outputShape->GetStorageShape().GetShapeSize();

    // 获取输入tensor数量属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* numTensorsPtr = attrs->GetAttrPointer<int64_t>(0);
    uint32_t numTensors = (numTensorsPtr != nullptr) ? static_cast<uint32_t>(*numTensorsPtr) : 2;

    // 设置Block维度（核数量）
    context->SetBlockDim(BLOCK_DIM);

    // 计算每个核处理的元素数量
    uint32_t elementsPerCore = totalElems / BLOCK_DIM;

    // Tiling策略
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;

    // 填充tiling数据
    BroadcastTensorsCustomTilingData* tiling = context->GetTilingData<BroadcastTensorsCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->numTensors = numTensors;

    // 设置Tiling Key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // 设置Workspace大小
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBroadcastTensorsCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(BroadcastTensorsCustom).Tiling(BroadcastTensorsCustomTilingFunc).TilingParse<BroadcastTensorsCustomCompileInfo>(TilingParseForBroadcastTensorsCustom);
} // namespace optiling
