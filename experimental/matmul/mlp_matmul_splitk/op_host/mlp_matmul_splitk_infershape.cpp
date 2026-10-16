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
 * \file mlp_matmul_splitk_infershape.cpp
 * \brief MlpMatmulSplitk shape/dtype 推导：output = input @ weight，形状 [M, N]，dtype 与输入一致
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

constexpr size_t IDX_INPUT = 0;
constexpr size_t IDX_WEIGHT = 1;
constexpr size_t IDX_OUTPUT = 0;
constexpr size_t ATTR_IS_TRANS_A = 0;
constexpr size_t ATTR_IS_TRANS_B = 1;

static ge::graphStatus InferShape4MlpMatmulSplitk(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(IDX_INPUT);
    const gert::Shape* weightShape = context->GetInputShape(IDX_WEIGHT);
    gert::Shape* outputShape = context->GetOutputShape(IDX_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* isTransAPtr = attrs->GetAttrPointer<bool>(ATTR_IS_TRANS_A);
    const bool* isTransBPtr = attrs->GetAttrPointer<bool>(ATTR_IS_TRANS_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, isTransAPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, isTransBPtr);
    const bool isTransA = *isTransAPtr;
    const bool isTransB = *isTransBPtr;

    const int64_t M = isTransA ? inputShape->GetDim(1) : inputShape->GetDim(0);
    const int64_t N = isTransB ? weightShape->GetDim(0) : weightShape->GetDim(1);

    outputShape->SetDimNum(2);
    outputShape->SetDim(0, M);
    outputShape->SetDim(1, N);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpMatmulSplitk(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(IDX_OUTPUT, context->GetInputDataType(IDX_INPUT));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpMatmulSplitk).InferShape(InferShape4MlpMatmulSplitk).InferDataType(InferDataType4MlpMatmulSplitk);
} // namespace ops
