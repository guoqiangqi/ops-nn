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
 * \file margin_ranking_loss_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/margin_ranking_loss_custom_tiling_data.h"
#include "../../op_kernel/arch35/margin_ranking_loss_custom_tiling_key.h"

namespace optiling {

struct MarginRankingLossCustomCompileInfo {};

static constexpr uint32_t BLOCK_DIM = 16;
static constexpr uint32_t TILE_SIZE = 2048;

// tiling 分发入口
static ge::graphStatus MarginRankingLossCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入shape
    const gert::StorageShape* input1Shape = context->GetInputShape(0);
    const gert::StorageShape* input2Shape = context->GetInputShape(1);
    const gert::StorageShape* targetShape = context->GetInputShape(2);
    
    // 计算总元素数
    uint32_t totalElems = 1;
    for (size_t i = 0; i < input1Shape->GetStorageShape().GetDimNum(); ++i) {
        totalElems *= input1Shape->GetStorageShape().GetDim(i);
    }
    
    // 获取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const float* marginPtr = attrs->GetAttrPointer<float>(0);
    float margin = (marginPtr != nullptr) ? *marginPtr : 0.0f;
    
    const char* reductionStr = attrs->GetAttrPointer<char>(1);
    uint32_t reductionMode = 0; // 0 = mean, 1 = sum
    if (reductionStr != nullptr) {
        std::string reduction(reductionStr);
        if (reduction == "sum") {
            reductionMode = 1;
        }
    }
    
    // 计算每个core处理的元素数
    uint32_t elementsPerCore = totalElems / BLOCK_DIM;
    uint32_t innerLoops = elementsPerCore / TILE_SIZE;
    uint32_t tailSize = elementsPerCore % TILE_SIZE;
    
    // 设置blockDim
    context->SetBlockDim(BLOCK_DIM);
    
    // 填充tiling数据
    MarginRankingLossCustomTilingData* tiling = context->GetTilingData<MarginRankingLossCustomTilingData>();
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = TILE_SIZE;
    tiling->innerLoops = innerLoops;
    tiling->tailSize = tailSize;
    tiling->totalElems = totalElems;
    tiling->margin = margin;
    tiling->reductionMode = reductionMode;
    tiling->blockDim = BLOCK_DIM;
    
    // 设置TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    
    // 设置workspace: 16MB + n_cores * sizeof(float) 用于存储中间结果
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 16 * 1024 * 1024 + BLOCK_DIM * sizeof(float) + sysWorkspaceSize;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMarginRankingLossCustom([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(MarginRankingLossCustom).Tiling(MarginRankingLossCustomTilingFunc).TilingParse<MarginRankingLossCustomCompileInfo>(TilingParseForMarginRankingLossCustom);
} // namespace optiling
