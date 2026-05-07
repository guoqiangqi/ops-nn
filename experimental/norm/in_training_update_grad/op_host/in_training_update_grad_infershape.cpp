/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_update_grad_infershape.cpp
 * \brief INTrainingUpdateGrad shape and dtype inference.
 *
 * Output shape: copies the leading dims of dy and sets the trailing two dims to 1
 * (keep-dim reduce over (H, W)). Output dtype is always fp32 regardless of dy/x dtype.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4INTrainingUpdateGrad(gert::InferShapeContext* context)
{
    const gert::Shape* dyShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);
    gert::Shape* rgShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, rgShape);
    gert::Shape* rbShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rbShape);

    auto dimNum = dyShape->GetDimNum();
    if (dimNum >= 2U) {
        rgShape->SetDimNum(dimNum);
        for (size_t i = 0; i + 2U < dimNum; ++i) {
            rgShape->SetDim(i, dyShape->GetDim(i));
        }
        rgShape->SetDim(dimNum - 2U, 1);
        rgShape->SetDim(dimNum - 1U, 1);
    } else {
        *rgShape = *dyShape;
    }
    *rbShape = *rgShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4INTrainingUpdateGrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(INTrainingUpdateGrad)
    .InferShape(InferShape4INTrainingUpdateGrad)
    .InferDataType(InferDataType4INTrainingUpdateGrad);

} // namespace ops
