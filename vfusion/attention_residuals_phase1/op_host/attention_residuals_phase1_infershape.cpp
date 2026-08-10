/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! \file attention_residuals_phase1_infershape.cpp
 *  \brief Shape and dtype inference for AttentionResidualsPhase1.
 */

#include "error_util.h"
#include "register/op_impl_registry.h"
#include "runtime/infer_shape_context.h"

namespace ops {
namespace {
constexpr size_t BLOCK_RESIDUAL_INDEX = 0;
constexpr size_t EFFECTIVE_QUERY_INDEX = 1;
constexpr size_t OUTPUT_M_INDEX = 0;
constexpr size_t OUTPUT_O_INDEX = 1;
constexpr size_t OUTPUT_L_INDEX = 2;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* blockResidualShape = context->GetInputShape(BLOCK_RESIDUAL_INDEX);
    const gert::Shape* effectiveQueryShape = context->GetInputShape(EFFECTIVE_QUERY_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockResidualShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, effectiveQueryShape);
    gert::Shape* mShape = context->GetOutputShape(OUTPUT_M_INDEX);
    gert::Shape* oShape = context->GetOutputShape(OUTPUT_O_INDEX);
    gert::Shape* lShape = context->GetOutputShape(OUTPUT_L_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, oShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, lShape);

    // V:[T,N,D], Q:[S,D] -> m/L:[S,T], O:[S,T,D].
    const int64_t totalT = blockResidualShape->GetDimNum() > 0 ? blockResidualShape->GetDim(0) : -1;
    const int64_t totalD = blockResidualShape->GetDimNum() > 2 ? blockResidualShape->GetDim(2) : -1;
    const int64_t totalS = effectiveQueryShape->GetDimNum() > 0 ? effectiveQueryShape->GetDim(0) : -1;
    mShape->SetDimNum(0);
    mShape->AppendDim(totalS);
    mShape->AppendDim(totalT);
    *lShape = *mShape;
    oShape->SetDimNum(0);
    oShape->AppendDim(totalS);
    oShape->AppendDim(totalT);
    oShape->AppendDim(totalD);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_M_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_O_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_L_INDEX, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(AttentionResidualsPhase1).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
