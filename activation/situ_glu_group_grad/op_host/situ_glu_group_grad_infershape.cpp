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
 * \file situ_glu_group_grad_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"
using namespace ge;

namespace {
constexpr size_t GRADY_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t WEIGHT_INDEX = 2;
constexpr size_t GROUP_INDEX_INDEX = 3;
constexpr size_t GRADX_INDEX = 0;
constexpr size_t GRAD_WEIGHT_INDEX = 1;
const size_t SPLIT_NUM = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForSituGluGroupGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForSituGluGroupGrad");
    auto xShape = context->GetInputShape(X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto gradXShape = context->GetOutputShape(GRADX_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, gradXShape);

    // grad_x shape is the same as x shape
    *gradXShape = *xShape;

    // grad_weight is a required output: same shape as weight when weight is provided, empty ([0])
    // otherwise (no weight in forward means no weight gradient chain).
    auto gradWeightShape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, gradWeightShape);
    auto weightShape = context->GetOptionalInputShape(WEIGHT_INDEX);
    if (weightShape != nullptr) {
        *gradWeightShape = *weightShape;
    } else {
        gradWeightShape->SetDimNum(1);
        gradWeightShape->SetDim(0, 0);
    }
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForSituGluGroupGrad");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSituGluGroupGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForSituGluGroupGrad");
    const ge::DataType dtype = context->GetInputDataType(X_INDEX);
    ge::graphStatus ret = context->SetOutputDataType(GRADX_INDEX, dtype);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "grad_x", "set dtype failed",
                                                      "set grad_x dtype failed"),
                return ge::GRAPH_FAILED);
    // grad_weight is always float32 regardless of whether weight is present.
    ret = context->SetOutputDataType(GRAD_WEIGHT_INDEX, ge::DT_FLOAT);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "grad_weight", "set dtype failed",
                                                      "set grad_weight dtype failed"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForSituGluGroupGrad");
    return ret;
}

IMPL_OP_INFERSHAPE(SituGluGroupGrad)
    .InferShape(InferShapeForSituGluGroupGrad)
    .InferDataType(InferDataTypeForSituGluGroupGrad);
} // namespace ops
