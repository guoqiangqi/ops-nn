/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
using namespace ge;

namespace {
constexpr size_t Y_GRAD_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t X_GRAD_INDEX = 0;
constexpr size_t X_DIMS = 5;

} // namespace

namespace ops {
static ge::graphStatus InferShape4AdaptiveAvgPool3dGrad(gert::InferShapeContext* context)
{
    // input 1, y_grad shape
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: enter infershape");
    const gert::Shape* y_grad_shape = context->GetInputShape(Y_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_grad_shape);
    // input 2, x shape
    const gert::Shape* x_shape = context->GetInputShape(X_INDEX);  // 1
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    // output shape
    gert::Shape* x_grad_shape = context->GetOutputShape(X_GRAD_INDEX);  // 1
    OP_CHECK_NULL_WITH_CONTEXT(context, x_grad_shape);
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: about to IsUnknownRank");
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        Ops::Base::SetUnknownRank(*x_grad_shape);
        return ge::GRAPH_SUCCESS;
    }

    size_t input_dim_num = x_shape->GetDimNum();
    OP_CHECK_IF(
        input_dim_num != X_DIMS,
        OP_LOGE(context, "The dims of x not equal 5."), return GRAPH_FAILED);
    x_grad_shape->SetDimNum(input_dim_num);

    for (size_t i = 0; i < input_dim_num; ++i) {
        x_grad_shape->SetDim(i, x_shape->GetDim(i));
    }
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: about to success");
    return GRAPH_SUCCESS;
}

static graphStatus InferDtype4AdaptiveAvgPool3dGrad(gert::InferDataTypeContext* context)
{
    auto x_dtype = context->GetInputDataType(X_INDEX);
    context->SetOutputDataType(X_GRAD_INDEX, x_dtype);
    OP_LOGI("InferDtype4AdaptiveAvgPool3dGrad", "wyh-debug: about to success");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaptiveAvgPool3dGrad)
    .InferShape(InferShape4AdaptiveAvgPool3dGrad)
    .InferDataType(InferDtype4AdaptiveAvgPool3dGrad);
} // namespace ops