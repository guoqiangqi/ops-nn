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
 * \file diag_embed_custom_infer.cpp
 * \brief diag_embed_custom shape inference
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeDiagEmbedCustom(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDiagEmbedCustom");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    // get attributes
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t* offsetPtr = attrs->GetAttrPointer<int64_t>(0);
    int64_t offset = (offsetPtr != nullptr) ? *offsetPtr : 0;

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    
    // Input is 1D vector of size n
    // Output is 2D matrix of size (n + |offset|) x (n + |offset|)
    int64_t n = xShape->GetDim(0);
    int64_t outputSize = n + (offset >= 0 ? offset : -offset);
    
    yShape->SetDimNum(2);
    yShape->SetDim(0, outputSize);
    yShape->SetDim(1, outputSize);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDiagEmbedCustom");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDiagEmbedCustom(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DiagEmbedCustom).InferShape(InferShapeDiagEmbedCustom).InferDataType(InferDataTypeDiagEmbedCustom);

} // namespace ops
