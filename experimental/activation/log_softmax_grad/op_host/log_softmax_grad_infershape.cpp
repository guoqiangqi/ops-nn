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
 * \file log_softmax_grad_infershape.cpp
 * \brief LogSoftmaxGrad shape inference implementation
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

/**
 * @brief Infer output shape for LogSoftmaxGrad
 *
 * Output shape equals input shape (grad or x).
 *
 * @param context InferShape context
 * @return ge::GRAPH_SUCCESS on success
 */
static ge::graphStatus LogSoftmaxGradInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* gradShape = context->GetInputShape(0);
    const gert::Shape* xShape = context->GetInputShape(1);
    gert::Shape* outputShape = context->GetOutputShape(0);

    // Validate input shapes
    if (gradShape == nullptr || xShape == nullptr) {
        OP_LOGE("LogSoftmaxGrad", "Input shape is nullptr");
        return ge::GRAPH_FAILED;
    }

    // Verify both inputs have same number of dimensions
    if (gradShape->GetDimNum() != xShape->GetDimNum()) {
        OP_LOGE("LogSoftmaxGrad", "grad and x must have same number of dimensions, got %lu vs %lu",
                gradShape->GetDimNum(), xShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // Verify both inputs have same shape
    for (size_t i = 0; i < gradShape->GetDimNum(); i++) {
        if (gradShape->GetDim(i) != xShape->GetDim(i)) {
            OP_LOGE("LogSoftmaxGrad", "grad and x must have same shape at dim %lu, got %ld vs %ld",
                    i, gradShape->GetDim(i), xShape->GetDim(i));
            return ge::GRAPH_FAILED;
        }
    }

    // Output shape = Input shape
    outputShape->SetDimNum(gradShape->GetDimNum());
    for (size_t i = 0; i < gradShape->GetDimNum(); i++) {
        outputShape->SetDim(i, gradShape->GetDim(i));
    }

    OP_LOGD("LogSoftmaxGrad", "InferShape success, output dims=%lu", outputShape->GetDimNum());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LogSoftmaxGrad)
    .InferShape(LogSoftmaxGradInferShape);

} // namespace ops
