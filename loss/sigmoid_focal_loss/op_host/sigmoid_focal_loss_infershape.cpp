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

#include <cmath>
#include <cstring>

namespace ops {
static ge::graphStatus InferShape4SigmoidFocalLoss(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* pred = context->GetInputShape(0);
    const gert::Shape* target = context->GetInputShape(1);
    const gert::Shape* weight = context->GetOptionalInputShape(2);
    gert::Shape* output = context->GetOutputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (pred == nullptr || target == nullptr || output == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto unknownRank = [](const gert::Shape& shape) {
        return shape.GetDimNum() == 1 && shape.GetDim(0) == ge::UNKNOWN_DIM_NUM;
    };
    const bool predUnknown = unknownRank(*pred);
    const bool targetUnknown = unknownRank(*target);
    const bool weightUnknown = weight != nullptr && unknownRank(*weight);
    if ((!predUnknown && pred->GetDimNum() != 2) || (!targetUnknown && target->GetDimNum() != 2) ||
        (weight != nullptr && !weightUnknown && weight->GetDimNum() != 2)) {
        return ge::GRAPH_FAILED;
    }
    if (!predUnknown && !targetUnknown && *pred != *target) {
        return ge::GRAPH_FAILED;
    }
    if (weight != nullptr && !predUnknown && !weightUnknown && *pred != *weight) {
        return ge::GRAPH_FAILED;
    }

    const auto* targetDesc = context->GetInputDesc(1);
    if (targetDesc == nullptr || targetDesc->GetDataType() != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
    }
    const gert::Tensor* targetTensor = context->GetInputTensor(1);
    if (targetTensor != nullptr && targetTensor->GetAddr() != nullptr) {
        if (targetTensor->GetShapeSize() < 0) {
            return ge::GRAPH_FAILED;
        }
        const int32_t* values = targetTensor->GetData<int32_t>();
        for (int64_t i = 0; i < targetTensor->GetShapeSize(); ++i) {
            if (values[i] != 0 && values[i] != 1) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    const float* gamma = attrs->GetFloat(0);
    const float* alpha = attrs->GetFloat(1);
    const char* reduction = attrs->GetStr(2);
    const float gammaValue = gamma == nullptr ? 2.0F : *gamma;
    const float alphaValue = alpha == nullptr ? 0.25F : *alpha;
    const char* reductionValue = reduction == nullptr ? "mean" : reduction;
    if (!std::isfinite(gammaValue) || gammaValue < 0.0F || gammaValue > 5.0F || !std::isfinite(alphaValue) ||
        alphaValue < 0.0F || alphaValue > 1.0F) {
        return ge::GRAPH_FAILED;
    }
    if (std::strcmp(reductionValue, "none") == 0) {
        *output = *pred;
    } else if (std::strcmp(reductionValue, "sum") == 0 || std::strcmp(reductionValue, "mean") == 0) {
        output->SetScalar();
    } else {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SigmoidFocalLoss).InferShape(InferShape4SigmoidFocalLoss).InputsDataDependency({1});
} // namespace ops
