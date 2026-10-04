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
 * \file gemv_sigmoid_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "error_util.h"

namespace {
constexpr size_t X_INPUT_INDEX = 0;
constexpr size_t WEIGHT_INPUT_INDEX = 1;
constexpr size_t OUT_OUTPUT_INDEX = 0;
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t VECTOR_DIM_NUM = 1;
constexpr size_t N_DIM_INDEX = 0;
constexpr size_t K_DIM_INDEX = 1;
constexpr int64_t UNKNOWN_DIM_NUM = -2;
const char* NODE_NAME = "GemvSigmoid";

bool CheckIsUnknownDimNum(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_DIM_NUM;
}

static ge::graphStatus InferShapeForGemvSigmoid(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(NODE_NAME, "context is null."), return ge::GRAPH_FAILED);
    const auto* xShape = context->GetInputShape(X_INPUT_INDEX);
    const auto* weightShape = context->GetInputShape(WEIGHT_INPUT_INDEX);
    auto* outShape = context->GetOutputShape(OUT_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, weightShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, outShape);
    if (CheckIsUnknownDimNum(*xShape) || CheckIsUnknownDimNum(*weightShape)) {
        outShape->SetDimNum(1);
        outShape->SetDim(0, UNKNOWN_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(xShape->GetDimNum() != MATRIX_DIM_NUM || weightShape->GetDimNum() != VECTOR_DIM_NUM,
                OP_LOGE(context, "Expected x [N, K] and weight [K]."), return ge::GRAPH_FAILED);

    const int64_t k = xShape->GetDim(K_DIM_INDEX);
    const int64_t weightK = weightShape->GetDim(0);
    OP_CHECK_IF(k >= 0 && weightK >= 0 && k != weightK, OP_LOGE(context, "x dim1 must equal weight dim0."),
                return ge::GRAPH_FAILED);
    outShape->SetDimNum(VECTOR_DIM_NUM);
    outShape->SetDim(0, xShape->GetDim(N_DIM_INDEX));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForGemvSigmoid(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(NODE_NAME, "context is null."), return ge::GRAPH_FAILED);
    context->SetOutputDataType(OUT_OUTPUT_INDEX, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(GemvSigmoid).InferShape(InferShapeForGemvSigmoid).InferDataType(InferDataTypeForGemvSigmoid);
} // namespace Ops::NN::MatMul
