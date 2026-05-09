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
 * \file in_training_reduce_v2_infershape.cpp
 * \brief Output shape inference for InTrainingReduceV2.
 *
 * Both outputs (sum, square_sum) have shape (N, C, 1, 1) when input is 4D NCHW.
 * For other ranks, last 2 dims are reduced and replaced with 1s. This matches
 * keepdim=True semantics for axes (-2, -1).
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;

static ge::graphStatus InferShapeInTrainingReduceV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeInTrainingReduceV2");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* sumShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);
    gert::Shape* sqsumShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, sqsumShape);

    auto dimNum = xShape->GetDimNum();
    sumShape->SetDimNum(dimNum);
    if (dimNum >= 2) {
        for (size_t i = 0; i < dimNum - 2; i++) {
            sumShape->SetDim(i, xShape->GetDim(i));
        }
        sumShape->SetDim(dimNum - 2, 1);
        sumShape->SetDim(dimNum - 1, 1);
    } else {
        for (size_t i = 0; i < dimNum; i++) {
            sumShape->SetDim(i, 1);
        }
    }
    *sqsumShape = *sumShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeInTrainingReduceV2");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeInTrainingReduceV2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(IDX_0, ge::DT_FLOAT);
    context->SetOutputDataType(IDX_1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InTrainingReduceV2)
    .InferShape(InferShapeInTrainingReduceV2)
    .InferDataType(InferDataTypeInTrainingReduceV2);
}  // namespace ops
