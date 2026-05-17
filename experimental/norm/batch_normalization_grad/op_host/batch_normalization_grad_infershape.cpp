/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_normalization_grad_infershape.cpp
 * \brief BatchNormalizationGrad算子的shape推理和数据类型推理实现
 *
 * 本文件提供输出张量shape和数据类型推理逻辑。
 * grad_input shape与input相同。
 * grad_weight shape与weight相同。
 * grad_bias shape与weight相同。
 * 所有输出数据类型与输入一致。
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;
static constexpr int64_t IDX_OUT_0 = 0;
static constexpr int64_t IDX_OUT_1 = 1;
static constexpr int64_t IDX_OUT_2 = 2;

static ge::graphStatus InferShapeBatchNormalizationGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeBatchNormalizationGrad");

    const gert::Shape* inputShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    const gert::Shape* weightShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShape);

    gert::Shape* gradInputShape = context->GetOutputShape(IDX_OUT_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInputShape);
    *gradInputShape = *inputShape;

    gert::Shape* gradWeightShape = context->GetOutputShape(IDX_OUT_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradWeightShape);
    *gradWeightShape = *weightShape;

    gert::Shape* gradBiasShape = context->GetOutputShape(IDX_OUT_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradBiasShape);
    *gradBiasShape = *weightShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeBatchNormalizationGrad");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeBatchNormalizationGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeBatchNormalizationGrad");

    ge::DataType inputDataType = context->GetInputDataType(IDX_1);
    context->SetOutputDataType(IDX_OUT_0, inputDataType);
    context->SetOutputDataType(IDX_OUT_1, inputDataType);
    context->SetOutputDataType(IDX_OUT_2, inputDataType);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeBatchNormalizationGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BatchNormalizationGrad).InferShape(InferShapeBatchNormalizationGrad).InferDataType(InferDataTypeBatchNormalizationGrad);
} // namespace ops
