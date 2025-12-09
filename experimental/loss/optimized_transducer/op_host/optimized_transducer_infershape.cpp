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
 * \file optimized_transducer_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeOptimizedTransducer(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeOptimizedTransducer");

    // 获取输入 shape
    const gert::Shape* logitsShape = context->GetInputShape(0); // logits
    const gert::Shape* logitLengthsShape = context->GetInputShape(2); // logit_lengths
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitLengthsShape);

    // 获取输出 shape 指针
    gert::Shape* lossShape = context->GetOutputShape(0); // loss
    gert::Shape* gradShape = context->GetOutputShape(1); // grad
    OP_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    // 1. 推导 loss shape: (B,)
    if (logitLengthsShape->GetDimNum() > 0) {
        lossShape->SetDimNum(1);
        lossShape->SetDim(0, logitLengthsShape->GetDim(0));
    } else {
        lossShape->SetDimNum(1);
        lossShape->SetDim(0, 1);
    }

    // 2. 推导 grad shape: (Σ(t,u), V)
    *gradShape = *logitsShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeOptimizedTransducer");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeOptimizedTransducer(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeOptimizedTransducer");

    ge::DataType logitsDtype = context->GetInputDataType(0);
    
    context->SetOutputDataType(0, logitsDtype);
    
    context->SetOutputDataType(1, logitsDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeOptimizedTransducer");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(OptimizedTransducer)
    .InferShape(InferShapeOptimizedTransducer)
    .InferDataType(InferDataTypeOptimizedTransducer);
} // namespace ops