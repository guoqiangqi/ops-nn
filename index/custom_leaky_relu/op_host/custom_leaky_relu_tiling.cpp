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
 * \file custom_leaky_relu_tiling.cpp
 * \brief Leaky ReLU算子的Tiling实现
 * \details 计算每个核处理的元素数、tile大小和循环次数，并传递alpha参数
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "custom_leaky_relu/op_kernel/custom_leaky_relu_tiling_data.h"
#include "custom_leaky_relu/op_kernel/custom_leaky_relu_tiling_key.h"

namespace optiling {

struct CustomLeakyReluCompileInfo {};

// 使用16个AI Core进行并行计算
const uint32_t BLOCK_DIM = 16;

/**
 * \brief Leaky ReLU算子的Tiling函数
 * \param context Tiling上下文，包含输入shape、属性等信息
 * \return ge::graphStatus 返回图状态码
 * 
 * Tiling策略：
 * 1. 计算输入张量的总元素数
 * 2. 将元素均匀分配给16个AI Core
 * 3. 每个核内部使用tile策略（tileSize=2048）
 * 4. 从attribute获取negative_slope参数（alpha）
 */
static ge::graphStatus CustomLeakyReluTilingFunc(gert::TilingContext *context)
{
    // 创建tiling数据结构
    CustomLeakyReluTilingData tiling;
    
    // 获取输入张量的shape信息
    const gert::StorageShape *x_shape = context->GetInputShape(0);
    
    // 计算输入张量的总元素数
    int32_t total_elems = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        total_elems *= x_shape->GetStorageShape().GetDim(i);
    }
    
    // 设置使用的AI Core数量
    context->SetBlockDim(BLOCK_DIM);

    // 计算每个核处理的元素数（假设数据均匀分配）
    uint32_t elementsPerCore = total_elems / BLOCK_DIM;

    // Tiling策略：设置tile大小为2048（32字节对齐）
    uint32_t tileSize = 2048;
    
    // 计算完整tile的循环次数
    uint32_t innerLoops = elementsPerCore / tileSize;
    
    // 计算尾部剩余元素数（处理非32字节对齐的情况）
    uint32_t tailSize = elementsPerCore % tileSize;

    // 从attribute获取alpha值（negative_slope）
    // 第一个attribute的索引为0
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *negativeSlope = attrs->GetAttrPointer<float>(0);

    // 填充tiling数据结构
    tiling.elementsPerCore = elementsPerCore;
    tiling.tileSize = tileSize;
    tiling.innerLoops = innerLoops;
    tiling.tailSize = tailSize;
    tiling.alpha = *negativeSlope;

    // 获取原始tiling数据缓冲区
    auto rawTilingData = context->GetRawTilingData();
    
    // 检查tiling数据大小是否超过容量
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
            sizeof(tiling), rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);
    
    // 将tiling数据复制到上下文
    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    // 设置workspace大小为0（不需要额外workspace）
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

/**
 * \brief Tiling解析函数
 * \param context Tiling解析上下文
 * \return ge::graphStatus 返回图状态码
 */
static ge::graphStatus TilingParseForCustomLeakyRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    // 当前不需要特殊解析逻辑
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(CustomLeakyRelu).Tiling(CustomLeakyReluTilingFunc).TilingParse<CustomLeakyReluCompileInfo>(TilingParseForCustomLeakyRelu);

} // namespace optiling
