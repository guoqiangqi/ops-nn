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
 * \file mlp_split_dim1_concat_infershape.cpp
 * \brief MlpSplitDim1Concat shape/dtype 推导：out = [dim0 * splitNum, dim1 / splitNum]，dtype 与 input 一致
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
constexpr size_t IDX_INPUT = 0;
constexpr size_t IDX_OUT = 0;
constexpr size_t ATTR_SPLIT_NUM = 0;

static ge::graphStatus InferShape4MlpSplitDim1Concat(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(IDX_INPUT);
    gert::Shape* outShape = context->GetOutputShape(IDX_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* splitNumPtr = attrs->GetAttrPointer<int64_t>(ATTR_SPLIT_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, splitNumPtr);
    const int64_t splitNum = *splitNumPtr;

    const int64_t inputRows = inputShape->GetDim(0);
    const int64_t inputCols = inputShape->GetDim(1);

    outShape->SetDimNum(2);
    outShape->SetDim(0, inputRows * splitNum);
    outShape->SetDim(1, inputCols / splitNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpSplitDim1Concat(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(IDX_OUT, context->GetInputDataType(IDX_INPUT));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpSplitDim1Concat)
    .InferShape(InferShape4MlpSplitDim1Concat)
    .InferDataType(InferDataType4MlpSplitDim1Concat);
} // namespace ops
