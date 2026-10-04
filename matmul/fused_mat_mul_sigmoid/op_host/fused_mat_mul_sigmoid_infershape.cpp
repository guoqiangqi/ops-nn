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
 * \file fused_mat_mul_sigmoid_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "error_util.h"

namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t BIAS_INDEX = 2;
constexpr int64_t UNKNOWN_DIM_NUM = -2;
const char* NODE_NAME = "FusedMatMulSigmoid";

bool CheckIsUnknownDimNum(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_DIM_NUM;
}

static ge::graphStatus InferShapeForFusedMatMulSigmoid(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(NODE_NAME, "context is null."), return ge::GRAPH_FAILED);
    const auto* x1Shape = context->GetInputShape(0);
    const auto* x2Shape = context->GetInputShape(1);
    auto* yShape = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* transposeX1 = attrs->GetAttrPointer<bool>(0);
    const auto* transposeX2 = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, transposeX1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, transposeX2);
    if (CheckIsUnknownDimNum(*x1Shape) || CheckIsUnknownDimNum(*x2Shape)) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, UNKNOWN_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(x1Shape->GetDimNum() != MATRIX_DIM_NUM || x2Shape->GetDimNum() != MATRIX_DIM_NUM,
                OP_LOGE(context, "x1 and x2 must be two-dimensional."), return ge::GRAPH_FAILED);
    const int64_t m = x1Shape->GetDim(*transposeX1 ? 1 : 0);
    const int64_t k1 = x1Shape->GetDim(*transposeX1 ? 0 : 1);
    const int64_t k2 = x2Shape->GetDim(*transposeX2 ? 1 : 0);
    const int64_t n = x2Shape->GetDim(*transposeX2 ? 0 : 1);
    OP_CHECK_IF(k1 >= 0 && k2 >= 0 && k1 != k2, OP_LOGE(context, "K dimensions must match."), return ge::GRAPH_FAILED);
    const auto* biasShape = context->GetOptionalInputShape(BIAS_INDEX);
    if (biasShape != nullptr && !CheckIsUnknownDimNum(*biasShape)) {
        const auto dims = biasShape->GetDimNum();
        OP_CHECK_IF(dims != 1 && dims != MATRIX_DIM_NUM, OP_LOGE(context, "bias must be [N] or [1, N]."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(dims == MATRIX_DIM_NUM && biasShape->GetDim(0) >= 0 && biasShape->GetDim(0) != 1,
                    OP_LOGE(context, "bias dim0 must be 1 for a two-dimensional bias."), return ge::GRAPH_FAILED);
        const int64_t biasN = biasShape->GetDim(dims - 1);
        OP_CHECK_IF(n >= 0 && biasN >= 0 && biasN != n, OP_LOGE(context, "bias last dimension must be N."),
                    return ge::GRAPH_FAILED);
    }
    yShape->SetDimNum(MATRIX_DIM_NUM);
    yShape->SetDim(0, m);
    yShape->SetDim(1, n);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForFusedMatMulSigmoid(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(NODE_NAME, "context is null."), return ge::GRAPH_FAILED);
    const auto dtype = context->GetInputDataType(0);
    OP_CHECK_IF((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || context->GetInputDataType(1) != dtype,
                OP_LOGE(context, "x1 and x2 must have the same FLOAT16 or BF16 dtype."), return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(FusedMatMulSigmoid)
    .InferShape(InferShapeForFusedMatMulSigmoid)
    .InferDataType(InferDataTypeForFusedMatMulSigmoid);
} // namespace Ops::NN::MatMul
