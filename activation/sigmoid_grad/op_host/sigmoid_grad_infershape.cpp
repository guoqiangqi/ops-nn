/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_infershape.cpp
 * \brief InferShape and InferDataType implementation for SigmoidGrad operator
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;  // grad_output index
static constexpr int64_t IDX_1 = 1;  // output index

/**
 * @brief InferShape for SigmoidGrad
 * 
 * SigmoidGrad computes: grad_input = grad_output * output * (1 - output)
 * The output shape is the same as input shapes (all inputs must have the same shape)
 */
static ge::graphStatus InferShape4SigmoidGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4SigmoidGrad");

    // Get input shapes
    const gert::Shape* gradOutputShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutputShape);
    
    const gert::Shape* outputShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    // Get output shape
    gert::Shape* gradInputShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInputShape);

    // For element-wise operation, output shape is the same as input shape
    // We use gradOutputShape as the reference
    size_t dimNum = gradOutputShape->GetDimNum();
    gradInputShape->SetDimNum(dimNum);
    
    for (size_t i = 0; i < dimNum; i++) {
        int64_t dim = gradOutputShape->GetDim(i);
        gradInputShape->SetDim(i, dim);
    }

    OP_LOGD(context, "End to do InferShape4SigmoidGrad");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4SigmoidGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4SigmoidGrad");

    auto input_dtype = context->GetInputDataType(IDX_0);

    context->SetOutputDataType(IDX_0, input_dtype);

    OP_LOGD(context, "End to do InferDataType4SigmoidGrad");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SigmoidGrad).InferShape(InferShape4SigmoidGrad).InferDataType(InferDataType4SigmoidGrad);

} // namespace ops
