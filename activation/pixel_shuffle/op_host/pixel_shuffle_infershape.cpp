/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pixel_shuffle_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapePixelShuffle(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapePixelShuffle");

    // ND格式 shape 推理
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    auto xShapeSize = xShape->GetDimNum();
    if (xShapeSize != 4) {
        OP_LOGE(context->GetNodeName(), "Input tensor must be 4-dimensional (ND format), got %zu dimensions", xShapeSize);
        return GRAPH_FAILED;
    }
    int64_t N = xShape->GetDim(0);
    int64_t C_in = xShape->GetDim(1);
    int64_t H = xShape->GetDim(2);
    int64_t W = xShape->GetDim(3);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if(attrs == nullptr){
        OP_LOGW(context->GetNodeName(), "No attributes found");
        return GRAPH_FAILED;
    }

    const int64_t* scale_ptr = attrs->GetInt(0);
    if (scale_ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "r attribute is required but not set");
        return GRAPH_FAILED;
    }
    int64_t r = *scale_ptr;
    if (r < 2) {
        OP_LOGE(context->GetNodeName(), "r must be >= 2, got %ld", r);
        return GRAPH_FAILED;
    }
    
    int64_t r_squared = r * r;
    if (C_in % r_squared != 0) {
        OP_LOGE(context->GetNodeName(), "Input channels C must be divisible by r², got C=%ld and r²=%ld", C_in, r_squared);
        return GRAPH_FAILED;
    }

    // 填充输出shape大小
    yShape->SetDimNum(4);           // output tensor is 4-dimensional [N, C_out, H_out, W_out]
    yShape->SetDim(0, N);           // batch size
    yShape->SetDim(1, C_in / r_squared); // output channels (C / r²)
    yShape->SetDim(2, H * r);      // height
    yShape->SetDim(3, W * r);      // width
    

    OP_LOGD(context->GetNodeName(), "End to do InferShapePixelShuffle");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PixelShuffle).InferShape(InferShapePixelShuffle);
} // namespace ops