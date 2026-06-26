/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_GRAD_Y = 0;
static constexpr int64_t IDX_X = 1;
static constexpr int64_t IDX_WEIGHT = 2;
static constexpr int64_t IDX_GRAD_X = 0;
static constexpr int64_t IDX_GRAD_WEIGHT = 1;

static ge::graphStatus InferShapeSwigluGroupGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeSwigluGroupGrad");

    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* gradXShape = context->GetOutputShape(IDX_GRAD_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradXShape);

    auto xDimNum = xShape->GetDimNum();
    gradXShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; i++) {
        gradXShape->SetDim(i, xShape->GetDim(i));
    }

    const gert::Shape* weightShape = context->GetInputShape(IDX_WEIGHT);
    gert::Shape* gradWeightShape = context->GetOutputShape(IDX_GRAD_WEIGHT);
    if (weightShape != nullptr && gradWeightShape != nullptr) {
        auto wDimNum = weightShape->GetDimNum();
        gradWeightShape->SetDimNum(wDimNum);
        for (size_t i = 0; i < wDimNum; i++) {
            gradWeightShape->SetDim(i, weightShape->GetDim(i));
        }
    }

    OP_LOGD(context->GetNodeName(), "End InferShapeSwigluGroupGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluGroupGrad).InferShape(InferShapeSwigluGroupGrad);

} // namespace ops
