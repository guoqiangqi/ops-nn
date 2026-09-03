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
 * \file in_training_update_grad_gamma_beta_infershape.cpp
 * \brief InferShape for INTrainingUpdateGradGammaBeta.
 */

#include <vector>
#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t INPUT_RES_GAMMA_INDEX = 0;
constexpr size_t INPUT_RES_BETA_INDEX = 1;
constexpr size_t OUTPUT_PD_GAMMA_INDEX = 0;
constexpr size_t OUTPUT_PD_BETA_INDEX = 1;
constexpr size_t REDUCE_AXIS = 0;
constexpr size_t PUBLIC_DIM_NUM = 4;
constexpr size_t INTERNAL_DIM_NUM = 6;

bool IsSupportedKnownShape(const gert::Shape& shape)
{
    if (shape.GetDimNum() != PUBLIC_DIM_NUM && shape.GetDimNum() != INTERNAL_DIM_NUM) {
        return false;
    }
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        // -1 is a legal compile-time dynamic dimension. Runtime concrete dimensions are checked by tiling.
        if (shape.GetDim(index) == 0 || shape.GetDim(index) < -1) {
            return false;
        }
    }
    return true;
}

bool AreKnownDimensionsCompatible(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t index = 0; index < lhs.GetDimNum(); ++index) {
        const int64_t lhsDim = lhs.GetDim(index);
        const int64_t rhsDim = rhs.GetDim(index);
        if (lhsDim >= 0 && rhsDim >= 0 && lhsDim != rhsDim) {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShape4INTrainingUpdateGradGammaBeta(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* resGammaShape = context->GetInputShape(INPUT_RES_GAMMA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaShape);
    const gert::Shape* resBetaShape = context->GetInputShape(INPUT_RES_BETA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resBetaShape);
    gert::Shape* pdGammaShape = context->GetOutputShape(OUTPUT_PD_GAMMA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdGammaShape);
    gert::Shape* pdBetaShape = context->GetOutputShape(OUTPUT_PD_BETA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdBetaShape);

    const bool gammaUnknownRank = Ops::Base::IsUnknownRank(*resGammaShape);
    const bool betaUnknownRank = Ops::Base::IsUnknownRank(*resBetaShape);
    OP_CHECK_IF(!gammaUnknownRank && !IsSupportedKnownShape(*resGammaShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "res_gamma", Ops::Base::ToString(*resGammaShape).c_str(),
                    "The compile-time shape must have rank 4 or 6 and must not contain zero dimensions"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!betaUnknownRank && !IsSupportedKnownShape(*resBetaShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "res_beta", Ops::Base::ToString(*resBetaShape).c_str(),
                    "The compile-time shape must have rank 4 or 6 and must not contain zero dimensions"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!gammaUnknownRank && !betaUnknownRank && !AreKnownDimensionsCompatible(*resGammaShape, *resBetaShape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "res_gamma and res_beta",
                    Ops::Base::ToString(std::vector<const gert::Shape*>{resGammaShape, resBetaShape}).c_str(),
                    "The two input shapes must have compatible known dimensions"),
                return ge::GRAPH_FAILED);

    if (gammaUnknownRank && betaUnknownRank) {
        *pdGammaShape = *resGammaShape;
    } else {
        *pdGammaShape = gammaUnknownRank ? *resBetaShape : *resGammaShape;
        pdGammaShape->SetDim(REDUCE_AXIS, 1);
    }
    *pdBetaShape = *pdGammaShape;
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta).InferShape(InferShape4INTrainingUpdateGradGammaBeta);
} // namespace ops
