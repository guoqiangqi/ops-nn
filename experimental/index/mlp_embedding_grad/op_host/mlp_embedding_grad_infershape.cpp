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
 * \file mlp_embedding_grad_infershape.cpp
 * \brief MlpEmbeddingGrad shape/dtype 推导：gradOut 形状为 [numWeights, gradIn.dim(1)]，dtype 与 gradIn 一致
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t MLP_EMBEDDING_GRAD_INPUT_GRADIN_INDEX = 2;
static constexpr size_t MLP_EMBEDDING_GRAD_OUTPUT_GRADOUT_INDEX = 0;
static constexpr size_t MLP_EMBEDDING_GRAD_ATTR_NUM_WEIGHTS_INDEX = 0;

static graphStatus InferShape4MlpEmbeddingGrad(gert::InferShapeContext* context)
{
    const gert::Shape* gradInShape = context->GetInputShape(MLP_EMBEDDING_GRAD_INPUT_GRADIN_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInShape);
    gert::Shape* gradOutShape = context->GetOutputShape(MLP_EMBEDDING_GRAD_OUTPUT_GRADOUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutShape);

    int64_t gradInDimNum = gradInShape->GetDimNum();
    if (gradInDimNum != 2) {
        OP_LOGE(context->GetNodeName(), "Dim of gradIn must be 2, but got %ld.", gradInDimNum);
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto numWeightsPtr = attrs->GetAttrPointer<int64_t>(MLP_EMBEDDING_GRAD_ATTR_NUM_WEIGHTS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, numWeightsPtr);

    gradOutShape->SetDimNum(2);
    gradOutShape->SetDim(0, *numWeightsPtr);
    gradOutShape->SetDim(1, gradInShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4MlpEmbeddingGrad(gert::InferDataTypeContext* context)
{
    auto gradInDtype = context->GetInputDataType(MLP_EMBEDDING_GRAD_INPUT_GRADIN_INDEX);
    context->SetOutputDataType(MLP_EMBEDDING_GRAD_OUTPUT_GRADOUT_INDEX, gradInDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpEmbeddingGrad)
    .InferShape(InferShape4MlpEmbeddingGrad)
    .InferDataType(InferDataType4MlpEmbeddingGrad);
} // namespace ops
