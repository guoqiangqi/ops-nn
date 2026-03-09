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
 * \file mse_loss_one_core_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/mse_loss_one_core_custom_tiling_data.h"
#include "../../op_kernel/arch35/mse_loss_one_core_custom_tiling_key.h"

namespace optiling {

struct MseLossOneCoreCustomCompileInfo {};

// tiling 分发入口
static ge::graphStatus MseLossOneCoreCustomTilingFunc(gert::TilingContext* context)
{
    MseLossOneCoreCustomTilingData tiling;

    // 获取输入shape信息
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    int32_t totalElems = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalElems *= inputShape->GetStorageShape().GetDim(i);
    }

    // 单核计算
    constexpr uint32_t BLOCK_DIM = 1;
    context->SetBlockDim(BLOCK_DIM);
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

    // Tiling参数计算
    constexpr uint32_t tileSize = 2048;                         // 与DSL中一致
    uint32_t numTiles = (totalElems + tileSize - 1) / tileSize; // 向上取整
    uint32_t tailSize = totalElems % tileSize;
    if (tailSize == 0) {
        tailSize = tileSize;
    }
    constexpr uint32_t vecLen = 64; // 256 / sizeof(float32) = 64

    // 填充tiling数据
    tiling.totalElems = static_cast<uint32_t>(totalElems);
    tiling.tileSize = tileSize;
    tiling.numTiles = numTiles;
    tiling.tailSize = tailSize;
    tiling.vecLen = vecLen;
    tiling.reductionMode = reductionMode;

    // 将tiling数据复制到上下文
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

    // 设置workspace大小(不需要workspace)
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMseLossOneCoreCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(MseLossOneCoreCustom)
    .Tiling(MseLossOneCoreCustomTilingFunc)
    .TilingParse<MseLossOneCoreCustomCompileInfo>(TilingParseForMseLossOneCoreCustom);
} // namespace optiling
