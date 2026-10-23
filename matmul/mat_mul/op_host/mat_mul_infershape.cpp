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
 * \file mat_mul_infershape.cpp
 * \brief MatMul infershape：2D矩阵乘 y = x1^T? @ x2^T?
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace gert;

namespace {
constexpr size_t MATMUL_X1_IDX = 0;
constexpr size_t MATMUL_X2_IDX = 1;
constexpr size_t MATMUL_Y_IDX = 0;
constexpr int64_t MATMUL_UNKNOWN_DIM = -1;
constexpr int64_t MATMUL_UNKNOWN_DIM_NUM = -2;

bool IsUnknown(const gert::Shape& shape)
{
    return (shape.GetDimNum() == 1 && shape.GetDim(0) == MATMUL_UNKNOWN_DIM_NUM) ||
           (shape.GetDimNum() == 2 && shape.GetDim(0) == MATMUL_UNKNOWN_DIM && shape.GetDim(1) == MATMUL_UNKNOWN_DIM);
}

int64_t GetKDim(const gert::Shape& shape, bool trans) { return trans ? shape.GetDim(0) : shape.GetDim(1); }
} // namespace

static ge::graphStatus InferShapeForMatMul(InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForMatMul");

    auto shape_x1 = context->GetInputShape(MATMUL_X1_IDX);
    auto shape_x2 = context->GetInputShape(MATMUL_X2_IDX);
    auto shape_out = context->GetOutputShape(MATMUL_Y_IDX);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(shape_x1 == nullptr || shape_x2 == nullptr || shape_out == nullptr || attrs == nullptr,
                OP_LOGE(context->GetNodeName(), "shape or attrs is null"), return ge::GRAPH_FAILED);

    const bool* trans_a = attrs->GetAttrPointer<bool>(0);
    const bool* trans_b = attrs->GetAttrPointer<bool>(1);
    OP_CHECK_IF(trans_a == nullptr || trans_b == nullptr, OP_LOGE(context->GetNodeName(), "attribute is null"),
                return ge::GRAPH_FAILED);

    // 全unknown（-2）输入：输出退化为unknown rank的2D矩阵
    if (IsUnknown(*shape_x1) && IsUnknown(*shape_x2)) {
        shape_out->SetDimNum(2);
        shape_out->SetDim(0, MATMUL_UNKNOWN_DIM);
        shape_out->SetDim(1, MATMUL_UNKNOWN_DIM);
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(shape_x1->GetDimNum() != 2 || shape_x2->GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "inputs of matmul must be 2D"), return ge::GRAPH_FAILED);

    const int64_t m = *trans_a ? shape_x1->GetDim(1) : shape_x1->GetDim(0);
    const int64_t k1 = GetKDim(*shape_x1, *trans_a);
    const int64_t k2 = *trans_b ? shape_x2->GetDim(1) : shape_x2->GetDim(0);
    const int64_t n = *trans_b ? shape_x2->GetDim(0) : shape_x2->GetDim(1);
    if (k1 != MATMUL_UNKNOWN_DIM && k2 != MATMUL_UNKNOWN_DIM) {
        OP_CHECK_IF(k1 != k2, OP_LOGE(context->GetNodeName(), "k dims of matmul do not match: k1=%ld, k2=%ld", k1, k2),
                    return ge::GRAPH_FAILED);
    }

    shape_out->SetDimNum(2);
    shape_out->SetDim(0, m);
    shape_out->SetDim(1, n);
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForMatMul");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MatMul).InferShape(InferShapeForMatMul);
} // namespace ops
