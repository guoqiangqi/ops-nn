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
 * \file embedding_dense_grad_infershape.cpp
 * \brief 输出 shape = [numWeights, embedding_dim]，dtype = grad dtype
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4EmbeddingDenseGrad(gert::InferShapeContext* context)
{
    const gert::Shape* gradShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    gert::Shape* outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* numWeights = attrs->GetInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, numWeights);

    const size_t gradRank = gradShape->GetDimNum();
    // grad 最后一维即 embedding_dim；动态 rank 时保留 -1
    int64_t embeddingDim = (gradRank > 0) ? gradShape->GetDim(gradRank - 1) : -1;

    outShape->SetDimNum(2);
    outShape->SetDim(0, *numWeights);
    outShape->SetDim(1, embeddingDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4EmbeddingDenseGrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingDenseGrad)
    .InferShape(InferShape4EmbeddingDenseGrad)
    .InferDataType(InferDataType4EmbeddingDenseGrad);
} // namespace ops
