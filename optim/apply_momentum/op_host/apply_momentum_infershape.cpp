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
 * \file apply_momentum_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_commom/op_host/infershape_elewise_util.h"

using namespace ge;
static constexpr size_t VAR_INDEX = 0;

namespace ops {
static ge::graphStatus InferShapeForApplyMomentum(gert::InferShapeContext* context)
{
    // input shape
    OP_LOGD(context, "Begin to do InferShapeForApplyMomentum.");
    // const gert::Shape* varShape = context->GetInputShape(VAR_INDEX);
    // OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    // // output shape
    // gert::Shape* varRefShape = context->GetOutputShape(VAR_INDEX);
    // OP_CHECK_NULL_WITH_CONTEXT(context, varRefShape);

    // *varRefShape = *varShape;
    ge::graphStatus ret = ge::GRAPH_FAILED;
    ret = Ops::Base::InferShape4Elewise(context);

    OP_LOGD(context, "End to do InferShapeForApplyMomentum.");
    return ret;
}

static graphStatus InferDataTypeForApplyMomentum(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(VAR_INDEX, context->GetInputDataType(VAR_INDEX));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyMomentum)
    .InferShape(InferShapeForApplyMomentum)
    .InferDataType(InferDataTypeForApplyMomentum);
} // namespace ops