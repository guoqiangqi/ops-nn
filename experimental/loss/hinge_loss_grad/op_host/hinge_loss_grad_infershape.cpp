/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hinge_loss_grad_infershape.cpp
 * \brief HingeLossGrad算子的shape推理和数据类型推理实现
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeHingeLossGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeHingeLossGrad");

    const gert::Shape* predictShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, predictShape);

    gert::Shape* gradInputShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInputShape);

    auto predictShapeSize = predictShape->GetDimNum();
    gradInputShape->SetDimNum(predictShapeSize);

    for (size_t i = 0; i < predictShapeSize; i++) {
        int64_t dim = predictShape->GetDim(i);
        gradInputShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeHingeLossGrad");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeHingeLossGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeHingeLossGrad");

    ge::DataType dtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, dtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeHingeLossGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HingeLossGrad).InferShape(InferShapeHingeLossGrad).InferDataType(InferDataTypeHingeLossGrad);
} // namespace ops
