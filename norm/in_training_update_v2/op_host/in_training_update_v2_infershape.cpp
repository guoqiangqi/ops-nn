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
 * \file in_training_update_v2_infershape.cpp
 * \brief INTrainingUpdateV2 InferShape：y.shape = x.shape；
 *        batch_mean.shape = batch_variance.shape = sum.shape（keepdims 统计 shape）。
 *        dtype 推导仅图场景使用，位于 op_graph/in_training_update_v2_graph_infer.cpp。
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {

static ge::graphStatus InferShape4INTrainingUpdateV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4INTrainingUpdateV2");

    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* sumShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* batchMeanShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchMeanShape);
    gert::Shape* batchVarianceShape = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchVarianceShape);

    // y 与 x 完全一致（含动态 -1 维原样透传）
    const size_t xDimNum = xShape->GetDimNum();
    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    // 两个统计输出与 sum 完全一致
    const size_t sumDimNum = sumShape->GetDimNum();
    batchMeanShape->SetDimNum(sumDimNum);
    batchVarianceShape->SetDimNum(sumDimNum);
    for (size_t i = 0; i < sumDimNum; i++) {
        batchMeanShape->SetDim(i, sumShape->GetDim(i));
        batchVarianceShape->SetDim(i, sumShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4INTrainingUpdateV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(INTrainingUpdateV2).InferShape(InferShape4INTrainingUpdateV2);
} // namespace ops
