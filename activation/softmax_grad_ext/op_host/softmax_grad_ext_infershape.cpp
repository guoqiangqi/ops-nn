/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_grad_ext_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/util/shape_util.h"

using namespace ge;
namespace ops {
static constexpr size_t SOFTMAX_GRAD_EXT_IN_X1_IDX = 1;
static constexpr size_t SOFTMAX_GRAD_EXT_OUT_Y_IDX = 0;

static ge::graphStatus InferShape4SoftmaxGradExt(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape of SoftmaxGradExt.");
    const gert::Shape* x1Shape = context->GetInputShape(SOFTMAX_GRAD_EXT_IN_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    gert::Shape* yShape = context->GetOutputShape(SOFTMAX_GRAD_EXT_OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    if (Ops::Base::IsUnknownRank(*x1Shape)) {
        OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to (-2, )");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    *yShape = *x1Shape;
    OP_LOGD(context->GetNodeName(), "output_shape = %s.", Ops::Base::ToString(*yShape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShape of SoftmaxGradExt.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4SoftmaxGradExt(gert::InferDataTypeContext* context)
{
    const ge::DataType dtype = context->GetInputDataType(SOFTMAX_GRAD_EXT_IN_X1_IDX);
    return context->SetOutputDataType(SOFTMAX_GRAD_EXT_OUT_Y_IDX, dtype);
}

IMPL_OP_INFERSHAPE(SoftmaxGradExt).InferShape(InferShape4SoftmaxGradExt).InferDataType(InferDataType4SoftmaxGradExt);
} // namespace ops
