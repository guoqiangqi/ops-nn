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
 * \file renorm_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {

static ge::graphStatus InferShape4Renorm(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4Renorm");

    // get input shapes
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    // get output shapes
    gert::Shape* y_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);

    *y_shape = *x_shape;

    OP_LOGD(context, "End to do InferShape4Renorm");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4Renorm(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4Renorm");
    context->SetOutputDataType(0, context->GetInputDataType(0));
    OP_LOGD(context, "End to do InferDataType4Renorm");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Renorm).InferShape(InferShape4Renorm).InferDataType(InferDataType4Renorm);
} // namespace ops
