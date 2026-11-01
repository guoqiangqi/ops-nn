/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hinge_embedding_loss_v2_infershape.cpp
 * \brief infershape for hinge_embedding_loss_v2 operator
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShape4hinge_embedding_loss_v2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4hinge_embedding_loss_v2");

    auto xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    auto outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    *outShape = *xShape;
    auto yShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_IF((*xShape != *yShape), OP_LOGE(context->GetNodeName(), "x and y must have the same shape."),
                return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End to do InferShape4hinge_embedding_loss_v2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4hinge_embedding_loss_v2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4hinge_embedding_loss_v2");

    auto inputType = context->GetInputDataType(IDX_0);

    context->SetOutputDataType(IDX_0, inputType);

    OP_LOGD(context->GetNodeName(), "End to do InferDataType4hinge_embedding_loss_v2");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HingeEmbeddingLossV2)
    .InferShape(InferShape4hinge_embedding_loss_v2)
    .InferDataType(InferDataType4hinge_embedding_loss_v2);
} // namespace ops
