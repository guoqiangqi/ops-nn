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
 * \file fake_mx_quant.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
constexpr size_t INPUT_DIM_TWO = 2;
constexpr size_t INPUT_DIM_THREE = 3;

graphStatus InferShapeForFakeMxQuant(gert::InferShapeContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE("FakeMxQuant", "InferShapeContext is nullptr."),
        return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForFakeMxQuant");
    
    const gert::Shape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    OP_CHECK_IF(
        inputShape->GetDimNum() != INPUT_DIM_TWO && inputShape->GetDimNum() != INPUT_DIM_THREE,
        OP_LOGE(context->GetNodeName(), "Input x rank[%lu] only support 2 or 3.", inputShape->GetDimNum()),
        return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*inputShape)) {
        OP_LOGD(context->GetNodeName(), "Input x shape is UnknownRank, set y shape to (-2, )");
        Ops::Base::SetUnknownRank(*outputShape);
        return ge::GRAPH_SUCCESS;
    }

    *outputShape = *inputShape;
    OP_LOGD(context->GetNodeName(), "Output y shape:%s", Ops::Base::ToString(*outputShape).c_str());

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForFakeMxQuant");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForFakeMxQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForFakeMxQuant");

    auto inputDtype = context->GetInputDataType(0);
    OP_CHECK_IF(
        inputDtype != DT_FLOAT16 && inputDtype != DT_BF16,
        OP_LOGE("FakeMxQuant", "Input x dtype only support float16 and bfloat16 currently."),
        return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context->GetNodeName(), "Output y dtype:%s", Ops::Base::ToString(context->GetOutputDataType(0)).c_str());

    OP_LOGD(context, "End to do InferDataTypeForFakeMxQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FakeMxQuant)
    .InferShape(InferShapeForFakeMxQuant)
    .InferDataType(InferDataTypeForFakeMxQuant);
} // namespace ops