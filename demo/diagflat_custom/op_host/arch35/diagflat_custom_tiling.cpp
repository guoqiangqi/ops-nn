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
 * \file diagflat_custom_tiling.cpp
 * \brief diagflat tiling implementation
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/diagflat_custom_tiling_data.h"
#include "../../op_kernel/arch35/diagflat_custom_tiling_key.h"
#include <cmath>

namespace optiling {

struct DiagflatCustomCompileInfo {};

static ge::graphStatus DiagflatCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入shape
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    uint32_t inputSize = static_cast<uint32_t>(inputShape->GetStorageShape().GetShapeSize());

    // 获取offset属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* offsetPtr = attrs->GetAttrPointer<int64_t>(0);
    int32_t offset = (offsetPtr != nullptr) ? static_cast<int32_t>(*offsetPtr) : 0;

    // 计算输出矩阵维度
    uint32_t outputSize = inputSize + std::abs(offset);

    // 设置核数
    const uint32_t BLOCK_DIM = 32;
    context->SetBlockDim(BLOCK_DIM);

    // 计算每个core处理的行数
    uint32_t rowsPerCore = outputSize / BLOCK_DIM;
    if (rowsPerCore == 0) {
        rowsPerCore = 1;
    }

    // 设置tile长度 (用于输入数据加载)
    uint32_t tileLength = 256;
    if (inputSize < tileLength) {
        tileLength = inputSize;
    }

    // 填充tiling数据
    DiagflatCustomTilingData* tiling = context->GetTilingData<DiagflatCustomTilingData>();
    tiling->inputSize = inputSize;
    tiling->outputSize = outputSize;
    tiling->offset = offset;
    tiling->rowsPerCore = rowsPerCore;
    tiling->tileLength = tileLength;
    tiling->blockDim = BLOCK_DIM;

    // 设置tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // 设置workspace (diagflat不需要额外workspace)
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDiagflatCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DiagflatCustom).Tiling(DiagflatCustomTilingFunc).TilingParse<DiagflatCustomCompileInfo>(TilingParseForDiagflatCustom);
} // namespace optiling
