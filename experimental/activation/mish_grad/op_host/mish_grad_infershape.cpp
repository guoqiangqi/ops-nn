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
 * \file mish_grad_infershape.cpp
 * \brief
*/
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShapeMishGrad(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMishGrad");

    // get input shapes
    const gert::Shape* gradShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    const gert::Shape* xShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(*gradShape != *xShape, OP_LOGE(context->GetNodeName(), "grad and x shape should be same"),
        return ge::GRAPH_FAILED);

    const gert::Shape* tanhxShape = context->GetInputShape(IDX_2);
    if (tanhxShape != nullptr && tanhxShape->GetDimNum() > 0) {
        OP_CHECK_IF(*gradShape != *tanhxShape,
            OP_LOGE(context->GetNodeName(), "tanhx and grad shape should be same when tanhx is provided"),
            return ge::GRAPH_FAILED);
    }

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *gradShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeMishGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MishGrad).InferShape(InferShapeMishGrad);
} // namespace ops
