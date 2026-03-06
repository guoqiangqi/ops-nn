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
 * \file avg_pool2d_v2_custom_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeAvgPool2dV2Custom(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    
    // Get input dimensions [N, C, H, W]
    int64_t n = x_shape->GetDim(0);
    int64_t c = x_shape->GetDim(1);
    int64_t in_h = x_shape->GetDim(2);
    int64_t in_w = x_shape->GetDim(3);
    
    // Get attributes
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* kernel_size_ptr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* stride_ptr = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* padding_ptr = attrs->GetAttrPointer<int64_t>(2);
    const bool* ceil_mode_ptr = attrs->GetAttrPointer<bool>(3);
    
    int64_t kernel_size = kernel_size_ptr ? *kernel_size_ptr : 3;
    int64_t stride = stride_ptr ? *stride_ptr : 2;
    int64_t padding = padding_ptr ? *padding_ptr : 1;
    bool ceil_mode = ceil_mode_ptr ? *ceil_mode_ptr : false;
    
    // Calculate output dimensions
    int64_t out_h, out_w;
    if (ceil_mode) {
        out_h = (in_h + 2 * padding - kernel_size + stride - 1) / stride + 1;
        out_w = (in_w + 2 * padding - kernel_size + stride - 1) / stride + 1;
    } else {
        out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
        out_w = (in_w + 2 * padding - kernel_size) / stride + 1;
    }
    
    // Set output shape [N, C, H_out, W_out]
    y_shape->SetDimNum(4);
    y_shape->SetDim(0, n);
    y_shape->SetDim(1, c);
    y_shape->SetDim(2, out_h);
    y_shape->SetDim(3, out_w);
    
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAvgPool2dV2Custom(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AvgPool2dV2Custom).InferShape(InferShapeAvgPool2dV2Custom).InferDataType(InferDataTypeAvgPool2dV2Custom);
} // namespace ops
