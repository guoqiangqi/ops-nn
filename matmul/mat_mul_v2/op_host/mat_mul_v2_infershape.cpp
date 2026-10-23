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
 * \file mat_mul_v2_infershape.cpp
 * \brief MatMulV2 infershape：2D矩阵乘 y = x1^T? @ x2^T?
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace gert;

namespace {
constexpr size_t MATMULV2_X1_IDX = 0;
constexpr size_t MATMULV2_X2_IDX = 1;
constexpr size_t MATMULV2_BIAS_IDX = 2;
constexpr size_t MATMULV2_Y_IDX = 0;
constexpr int64_t MATMULV2_UNKNOWN_DIM = -1;
constexpr int64_t MATMULV2_UNKNOWN_DIM_NUM = -2;

bool IsUnknown(const gert::Shape& shape)
{
    return (shape.GetDimNum() == 1 && shape.GetDim(0) == MATMULV2_UNKNOWN_DIM_NUM) ||
           (shape.GetDimNum() == 2 && shape.GetDim(0) == MATMULV2_UNKNOWN_DIM &&
            shape.GetDim(1) == MATMULV2_UNKNOWN_DIM);
}

int64_t GetKDim(const gert::Shape& shape, bool trans) { return trans ? shape.GetDim(0) : shape.GetDim(1); }

ge::graphStatus UpdateOutputShapeByBias(const char* op_name, gert::Shape* shape_out, const gert::Shape* shape_bias)
{
    if (shape_bias != nullptr && shape_bias->GetDimNum() > 0) {
        const int64_t bias_n = shape_bias->GetDim(shape_bias->GetDimNum() - 1);
        if (bias_n != MATMULV2_UNKNOWN_DIM && shape_out->GetDim(1) != MATMULV2_UNKNOWN_DIM) {
            OP_CHECK_IF(bias_n != shape_out->GetDim(1),
                        OP_LOGE(op_name, "The dimension of n [%ld] and bias [%ld] tensors must be the same",
                                shape_out->GetDim(1), bias_n),
                        return ge::GRAPH_FAILED);
        }
        if (bias_n != MATMULV2_UNKNOWN_DIM && shape_out->GetDim(1) == MATMULV2_UNKNOWN_DIM) {
            shape_out->SetDim(1, bias_n);
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShapeForMatMulV2(InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForMatMulV2");

    auto shape_x1 = context->GetInputShape(MATMULV2_X1_IDX);
    auto shape_x2 = context->GetInputShape(MATMULV2_X2_IDX);
    auto shape_bias = context->GetOptionalInputShape(MATMULV2_BIAS_IDX);
    auto shape_out = context->GetOutputShape(MATMULV2_Y_IDX);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(shape_x1 == nullptr || shape_x2 == nullptr || shape_out == nullptr || attrs == nullptr,
                OP_LOGE(context->GetNodeName(), "shape or attrs is null"), return ge::GRAPH_FAILED);

    const bool* trans_a = attrs->GetAttrPointer<bool>(0);
    const bool* trans_b = attrs->GetAttrPointer<bool>(1);
    OP_CHECK_IF(trans_a == nullptr || trans_b == nullptr, OP_LOGE(context->GetNodeName(), "attribute is null"),
                return ge::GRAPH_FAILED);

    if (IsUnknown(*shape_x1) && IsUnknown(*shape_x2)) {
        shape_out->SetDimNum(2);
        shape_out->SetDim(0, MATMULV2_UNKNOWN_DIM);
        shape_out->SetDim(1, MATMULV2_UNKNOWN_DIM);
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(shape_x1->GetDimNum() != 2 || shape_x2->GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "inputs of matmul must be 2D"), return ge::GRAPH_FAILED);

    const int64_t m = *trans_a ? shape_x1->GetDim(1) : shape_x1->GetDim(0);
    const int64_t k1 = GetKDim(*shape_x1, *trans_a);
    const int64_t k2 = *trans_b ? shape_x2->GetDim(1) : shape_x2->GetDim(0);
    const int64_t n = *trans_b ? shape_x2->GetDim(0) : shape_x2->GetDim(1);
    if (k1 != MATMULV2_UNKNOWN_DIM && k2 != MATMULV2_UNKNOWN_DIM) {
        OP_CHECK_IF(k1 != k2, OP_LOGE(context->GetNodeName(), "k dims of matmul do not match: k1=%ld, k2=%ld", k1, k2),
                    return ge::GRAPH_FAILED);
    }

    shape_out->SetDimNum(2);
    shape_out->SetDim(0, m);
    shape_out->SetDim(1, n);
    if (UpdateOutputShapeByBias(context->GetNodeName(), shape_out, shape_bias) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForMatMulV2");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MatMulV2).InferShape(InferShapeForMatMulV2);
} // namespace ops
