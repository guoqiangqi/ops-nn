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
 * \file softmax_grad_infershape.cpp
 * \brief SoftmaxGrad InferShape implementation
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_SOFTMAX = 0;
static constexpr int64_t IDX_GRAD_SOFTMAX = 1;
static constexpr int64_t IDX_GRAD_X = 0;

static ge::graphStatus InferShapeSoftmaxGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSoftmaxGrad");

    // Get input shapes
    const gert::Shape* softmaxShape = context->GetInputShape(IDX_SOFTMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, softmaxShape);

    const gert::Shape* gradSoftmaxShape = context->GetInputShape(IDX_GRAD_SOFTMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradSoftmaxShape);

    // Verify that softmax and grad_softmax have the same shape
    if (softmaxShape->GetDimNum() != gradSoftmaxShape->GetDimNum()) {
        OP_LOGE(context->GetNodeName(),
                "Shape mismatch: softmax has %ld dims, grad_softmax has %ld dims",
                softmaxShape->GetDimNum(), gradSoftmaxShape->GetDimNum());
        return GRAPH_FAILED;
    }

    for (size_t i = 0; i < softmaxShape->GetDimNum(); i++) {
        if (softmaxShape->GetDim(i) != gradSoftmaxShape->GetDim(i)) {
            OP_LOGE(context->GetNodeName(),
                    "Shape mismatch at dim %zu: softmax=%ld, grad_softmax=%ld",
                    i, softmaxShape->GetDim(i), gradSoftmaxShape->GetDim(i));
            return GRAPH_FAILED;
        }
    }

    // Output shape is same as input shapes
    gert::Shape* gradXShape = context->GetOutputShape(IDX_GRAD_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradXShape);

    *gradXShape = *softmaxShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSoftmaxGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftmaxGrad).InferShape(InferShapeSoftmaxGrad);
} // namespace ops
