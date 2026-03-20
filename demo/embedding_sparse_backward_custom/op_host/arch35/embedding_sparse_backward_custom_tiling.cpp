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
 * \file embedding_sparse_backward_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/embedding_sparse_backward_custom_tiling_data.h"
#include "../../op_kernel/arch35/embedding_sparse_backward_custom_tiling_key.h"

namespace optiling {

struct EmbeddingSparseBackwardCustomCompileInfo {};

const uint32_t BLOCK_DIM = 32;  // 使用32个核心

// tiling 分发入口
static ge::graphStatus EmbeddingSparseBackwardCustomTilingFunc(gert::TilingContext *context)
{
    // 获取输入形状
    const gert::StorageShape *gradOutputShape = context->GetInputShape(0);
    const gert::StorageShape *indicesShape = context->GetInputShape(1);
    
    // grad_output 形状: [N, embedding_dim]
    int32_t totalIndices = gradOutputShape->GetStorageShape().GetDim(0);
    int32_t embeddingDim = gradOutputShape->GetStorageShape().GetDim(1);
    
    // 获取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* numWeightsPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* paddingIdxPtr = attrs->GetAttrPointer<int64_t>(1);
    const bool* scaleGradByFreqPtr = attrs->GetAttrPointer<bool>(2);
    
    uint32_t numWeights = (numWeightsPtr != nullptr) ? static_cast<uint32_t>(*numWeightsPtr) : 0;
    int32_t paddingIdx = (paddingIdxPtr != nullptr) ? static_cast<int32_t>(*paddingIdxPtr) : -1;
    uint32_t scaleGradByFreq = (scaleGradByFreqPtr != nullptr && *scaleGradByFreqPtr) ? 1 : 0;
    
    // 计算每个核心处理的索引数
    uint32_t indicesPerCore = totalIndices / BLOCK_DIM;
    
    // 向量长度 (256字节 / 4字节 = 64)
    uint32_t vecLen = 64;
    
    // 设置 BlockDim
    context->SetBlockDim(BLOCK_DIM);
    
    // 设置 Tiling 数据
    EmbeddingSparseBackwardCustomTilingData *tiling = context->GetTilingData<EmbeddingSparseBackwardCustomTilingData>();
    tiling->numWeights = numWeights;
    tiling->paddingIdx = paddingIdx;
    tiling->scaleGradByFreq = scaleGradByFreq;
    tiling->indicesPerCore = indicesPerCore;
    tiling->embeddingDim = embeddingDim;
    tiling->vecLen = vecLen;
    tiling->usedCoreNum = BLOCK_DIM;
    tiling->totalIndices = totalIndices;
    
    // 设置 TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForEmbeddingSparseBackwardCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(EmbeddingSparseBackwardCustom).Tiling(EmbeddingSparseBackwardCustomTilingFunc).TilingParse<EmbeddingSparseBackwardCustomCompileInfo>(TilingParseForEmbeddingSparseBackwardCustom);

} // namespace optiling
