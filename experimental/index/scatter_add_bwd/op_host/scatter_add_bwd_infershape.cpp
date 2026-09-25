/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_add_bwd_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
// 输入索引：0:y_grad 1:x 2:s 3:indices；输出索引：0:x_grad 1:s_grad
static constexpr size_t X_GRAD_OUT_IDX = 0;
static constexpr size_t S_GRAD_OUT_IDX = 1;
static constexpr size_t X_IN_IDX = 1;
static constexpr size_t S_IN_IDX = 2;

static graphStatus InferDataType4ScatterAddBwd(gert::InferDataTypeContext* context)
{
    auto input_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(X_GRAD_OUT_IDX, input_dtype);
    context->SetOutputDataType(S_GRAD_OUT_IDX, input_dtype);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ScatterAddBwd(gert::InferShapeContext* context)
{
    const gert::Shape* x_in_shape = context->GetInputShape(X_IN_IDX);
    gert::Shape* x_grad_out_shape = context->GetOutputShape(X_GRAD_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_in_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_grad_out_shape);
    *x_grad_out_shape = *x_in_shape;

    const gert::Shape* s_in_shape = context->GetInputShape(S_IN_IDX);
    gert::Shape* s_grad_out_shape = context->GetOutputShape(S_GRAD_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, s_in_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, s_grad_out_shape);
    *s_grad_out_shape = *s_in_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterAddBwd).InferShape(InferShape4ScatterAddBwd).InferDataType(InferDataType4ScatterAddBwd);
} // namespace ops
