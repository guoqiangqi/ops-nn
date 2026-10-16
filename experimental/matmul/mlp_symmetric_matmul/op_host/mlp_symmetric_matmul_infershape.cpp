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
 * \file mlp_symmetric_matmul_infershape.cpp
 * \brief MlpSymmetricMatmul shape/dtype 推导：y = a @ a^T，最后一维由 K 变为 M，dtype 与输入一致
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

constexpr size_t IDX_A = 0;
constexpr size_t IDX_Y = 0;

static ge::graphStatus InferShape4MlpSymmetricMatmul(gert::InferShapeContext* context)
{
    const gert::Shape* aShape = context->GetInputShape(IDX_A);
    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const size_t dimNum = aShape->GetDimNum();
    OP_CHECK_IF(dimNum < 2, OP_LOGE(context->GetNodeName(), "input a must have at least two dimensions."),
                return ge::GRAPH_FAILED);

    // y 的形状与 a 一致，仅最后一维（K）替换为倒第二维（M）。
    yShape->SetDimNum(dimNum);
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        yShape->SetDim(i, aShape->GetDim(i));
    }
    yShape->SetDim(dimNum - 1, aShape->GetDim(dimNum - 2));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpSymmetricMatmul(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(IDX_Y, context->GetInputDataType(IDX_A));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpSymmetricMatmul)
    .InferShape(InferShape4MlpSymmetricMatmul)
    .InferDataType(InferDataType4MlpSymmetricMatmul);
} // namespace ops
