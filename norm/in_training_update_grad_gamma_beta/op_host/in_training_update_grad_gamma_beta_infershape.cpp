/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_infershape.cpp
 * \brief InferShape / InferDataType for INTrainingUpdateGradGammaBeta, aligned token-by-token with canndev
 * reduce_ops.cc (rank-unlimited, dims[0]=1, res_gamma as the derivation base, no extra validation).
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
constexpr size_t INPUT_RES_GAMMA_IDX = 0;
constexpr size_t OUTPUT_PD_GAMMA_IDX = 0;
constexpr size_t OUTPUT_PD_BETA_IDX = 1;

// Strictly aligned with canndev INTrainingUpdateGradGammaBetaInferShape (reduce_ops.cc):
// both outputs copy the shape of input #0 (res_gamma) with dims[0] set to 1 when rank >= 1;
// rank-0 scalars pass through unchanged. No extra validation here (rank / dual-input shape
// consistency is enforced at the tiling entry) so the graph behaviour matches canndev exactly.
static ge::graphStatus InferShape4INTrainingUpdateGradGammaBeta(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4INTrainingUpdateGradGammaBeta");

    const gert::Shape* resGammaShape = context->GetInputShape(INPUT_RES_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, resGammaShape);
    gert::Shape* pdGammaShape = context->GetOutputShape(OUTPUT_PD_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdGammaShape);
    gert::Shape* pdBetaShape = context->GetOutputShape(OUTPUT_PD_BETA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdBetaShape);

    *pdGammaShape = *resGammaShape;
    *pdBetaShape = *resGammaShape;
    if (resGammaShape->GetDimNum() >= 1) {
        pdGammaShape->SetDim(0, 1);
        pdBetaShape->SetDim(0, 1);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4INTrainingUpdateGradGammaBeta");
    return GRAPH_SUCCESS;
}

// Both outputs inherit the dtype of res_gamma (fp32 by the REG_OP contract).
static graphStatus InferDataType4INTrainingUpdateGradGammaBeta(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4INTrainingUpdateGradGammaBeta");
    const ge::DataType inputDataType = context->GetInputDataType(INPUT_RES_GAMMA_IDX);
    context->SetOutputDataType(OUTPUT_PD_GAMMA_IDX, inputDataType);
    context->SetOutputDataType(OUTPUT_PD_BETA_IDX, inputDataType);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4INTrainingUpdateGradGammaBeta");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(INTrainingUpdateGradGammaBeta)
    .InferShape(InferShape4INTrainingUpdateGradGammaBeta)
    .InferDataType(InferDataType4INTrainingUpdateGradGammaBeta);
} // namespace ops
