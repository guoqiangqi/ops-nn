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
 * \file swiglu_group_grad_infershape.cpp
 * \brief SwigluGroupGrad InferShape implementation
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ge;

namespace {

constexpr size_t GRAD_Y_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t WEIGHT_INDEX = 2;

constexpr size_t GRAD_X_INDEX = 0;
constexpr size_t GRAD_WEIGHT_INDEX = 1;

} // namespace

namespace ops {

static ge::graphStatus InferShapeForSwigluGroupGrad(gert::InferShapeContext* context)
{
    OPS_CHECK_NULL_WITH_CONTEXT(context, context);

    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    gert::Shape* gradXShape = context->GetOutputShape(GRAD_X_INDEX);
    gert::Shape* gradWeightShape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, gradXShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context, gradWeightShape);

    *gradXShape = *xShape;
    const gert::Shape* weightShape = context->GetOptionalInputShape(WEIGHT_INDEX);
    if (weightShape != nullptr) {
        *gradWeightShape = *weightShape;
    } else {
        gradWeightShape->SetDimNum(1);
        gradWeightShape->SetDim(0, 0);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwigluGroupGrad(gert::InferDataTypeContext* context)
{
    OPS_CHECK_NULL_WITH_CONTEXT(context, context);

    const ge::DataType gradYDtype = context->GetInputDataType(GRAD_Y_INDEX);
    ge::graphStatus ret = context->SetOutputDataType(GRAD_X_INDEX, gradYDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set grad_x output dtype, ret=%d.", static_cast<int>(ret));
        return ret;
    }

    ret = context->SetOutputDataType(GRAD_WEIGHT_INDEX, ge::DT_FLOAT);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set grad_weight output dtype, ret=%d.", static_cast<int>(ret));
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluGroupGrad)
    .InferShape(InferShapeForSwigluGroupGrad)
    .InferDataType(InferDataTypeForSwigluGroupGrad);

} // namespace ops
