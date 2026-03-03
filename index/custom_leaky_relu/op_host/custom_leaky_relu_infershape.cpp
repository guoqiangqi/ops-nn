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
 * \file custom_leaky_relu_infershape.cpp
 * \brief Leaky ReLU算子的Shape推导实现
 * \details 根据输入shape推导输出shape，输入输出shape相同
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

/**
 * \brief Shape推导函数
 * \param context 推导上下文，包含输入输出shape信息
 * \return ge::graphStatus 返回图状态码
 * 
 * Leaky ReLU是元素级操作，输入输出shape完全相同
 */
static ge::graphStatus InferShapeCustomLeakyRelu(gert::InferShapeContext* context)
{
    // 获取输入shape
    const gert::Shape* x_shape = context->GetInputShape(0);
    
    // 获取输出shape
    gert::Shape* y_shape = context->GetOutputShape(0);
    
    // 输入输出shape相同
    *y_shape = *x_shape;
    
    return GRAPH_SUCCESS;
}

/**
 * \brief 数据类型推导函数
 * \param context 数据类型推导上下文
 * \return ge::graphStatus 返回图状态码
 * 
 * Leaky ReLU保持输入数据类型不变
 */
static ge::graphStatus InferDataTypeCustomLeakyRelu(gert::InferDataTypeContext* context)
{
    // 获取输入数据类型
    const auto inputDataType = context->GetInputDataType(0);
    
    // 输出数据类型与输入相同
    context->SetOutputDataType(0, inputDataType);
    
    return ge::GRAPH_SUCCESS;
}

// 注册Shape推导和数据类型推导函数
IMPL_OP_INFERSHAPE(CustomLeakyRelu)
    .InferShape(InferShapeCustomLeakyRelu)
    .InferDataType(InferDataTypeCustomLeakyRelu);

} // namespace ops
