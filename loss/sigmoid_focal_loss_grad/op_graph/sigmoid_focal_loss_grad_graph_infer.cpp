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
#include "graph/operator_reg.h"

namespace {
constexpr size_t kPredIndex = 0;
constexpr size_t kTargetIndex = 1;
constexpr size_t kDoutIndex = 2;
constexpr size_t kWeightIndex = 3;
constexpr size_t kOutputIndex = 0;
constexpr size_t kSupportedRank = 2;

bool IsFloatingType(const ge::DataType dataType) { return dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT; }

bool IsValidInputShape(const gert::Shape* shape, const gert::Shape* predShape)
{
    return shape != nullptr && shape->GetDimNum() == kSupportedRank && *shape == *predShape;
}
} // namespace

namespace ge {

graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    const gert::Shape* predShape = context->GetInputShape(kPredIndex);
    const gert::Shape* targetShape = context->GetInputShape(kTargetIndex);
    const gert::Shape* doutShape = context->GetInputShape(kDoutIndex);
    gert::Shape* outputShape = context->GetOutputShape(kOutputIndex);
    if (predShape == nullptr || predShape->GetDimNum() != kSupportedRank || outputShape == nullptr ||
        !IsValidInputShape(targetShape, predShape) || !IsValidInputShape(doutShape, predShape)) {
        return GRAPH_FAILED;
    }

    const gert::Shape* weightShape = context->GetOptionalInputShape(kWeightIndex);
    if (weightShape == nullptr) {
        weightShape = context->GetInputShape(kWeightIndex);
    }
    if (weightShape != nullptr && !IsValidInputShape(weightShape, predShape)) {
        return GRAPH_FAILED;
    }

    *outputShape = *predShape;
    return GRAPH_SUCCESS;
}

graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    const DataType predType = context->GetInputDataType(kPredIndex);
    const DataType targetType = context->GetInputDataType(kTargetIndex);
    const DataType doutType = context->GetInputDataType(kDoutIndex);
    if (!IsFloatingType(predType) || targetType != DT_INT32 || !IsFloatingType(doutType)) {
        return GRAPH_FAILED;
    }

    DataType weightType = context->GetOptionalInputDataType(kWeightIndex);
    if (weightType == DT_UNDEFINED) {
        weightType = context->GetInputDataType(kWeightIndex);
    }
    if (weightType != DT_UNDEFINED && !IsFloatingType(weightType)) {
        return GRAPH_FAILED;
    }

    return context->SetOutputDataType(kOutputIndex, predType);
}

IMPLEMT_COMMON_INFERFUNC(InferShapeV1ForSigmoidFocalLossGrad)
{
    const TensorDesc predDesc = op.GetInputDesc(kPredIndex);
    const std::vector<int64_t> predDims = predDesc.GetShape().GetDims();
    const std::vector<int64_t> targetDims = op.GetInputDesc(kTargetIndex).GetShape().GetDims();
    const std::vector<int64_t> doutDims = op.GetInputDesc(kDoutIndex).GetShape().GetDims();
    if (predDims.size() != kSupportedRank || targetDims != predDims || doutDims != predDims) {
        return GRAPH_FAILED;
    }

    TensorDesc weightDesc;
    if (op.TryGetInputDesc("weight", weightDesc) == GRAPH_SUCCESS && weightDesc.GetShape().GetDims() != predDims) {
        return GRAPH_FAILED;
    }

    TensorDesc outputDesc = op.GetOutputDesc(kOutputIndex);
    outputDesc.SetShape(predDesc.GetShape());
    outputDesc.SetDataType(predDesc.GetDataType());
    return op.UpdateOutputDesc(kOutputIndex, outputDesc);
}

COMMON_INFER_FUNC_REG(SigmoidFocalLossGrad, InferShapeV1ForSigmoidFocalLossGrad);
} // namespace ge

namespace ops {
IMPL_OP_INFERSHAPE(SigmoidFocalLossGrad).InferShape(ge::InferShape);
IMPL_OP(SigmoidFocalLossGrad).InferDataType(ge::InferDataType);
} // namespace ops
