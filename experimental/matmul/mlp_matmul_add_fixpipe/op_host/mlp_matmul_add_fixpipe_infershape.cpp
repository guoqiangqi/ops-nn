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
 * \file mlp_matmul_add_fixpipe_infershape.cpp
 * \brief MlpMatmulAddFixpipe shape/dtype 推导：y = a @ b + c，y 形状 [M, N]，dtype 与输入 c 一致
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

constexpr size_t IDX_A = 0;
constexpr size_t IDX_B = 1;
constexpr size_t IDX_C = 2;
constexpr size_t IDX_Y = 0;
constexpr size_t ATTR_TRANS_A = 0;
constexpr size_t ATTR_TRANS_B = 1;

static ge::graphStatus InferShape4MlpMatmulAddFixpipe(gert::InferShapeContext* context)
{
    const gert::Shape* aShape = context->GetInputShape(IDX_A);
    const gert::Shape* bShape = context->GetInputShape(IDX_B);
    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* transAPtr = attrs->GetAttrPointer<bool>(ATTR_TRANS_A);
    const bool* transBPtr = attrs->GetAttrPointer<bool>(ATTR_TRANS_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, transAPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transBPtr);
    const bool transA = *transAPtr;
    const bool transB = *transBPtr;

    const int64_t M = transA ? aShape->GetDim(1) : aShape->GetDim(0);
    const int64_t N = transB ? bShape->GetDim(0) : bShape->GetDim(1);

    yShape->SetDimNum(2);
    yShape->SetDim(0, M);
    yShape->SetDim(1, N);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpMatmulAddFixpipe(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(IDX_Y, context->GetInputDataType(IDX_C));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpMatmulAddFixpipe)
    .InferShape(InferShape4MlpMatmulAddFixpipe)
    .InferDataType(InferDataType4MlpMatmulAddFixpipe);
} // namespace ops
