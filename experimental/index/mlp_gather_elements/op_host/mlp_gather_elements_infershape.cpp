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
 * \file mlp_gather_elements_infershape.cpp
 * \brief MlpGatherElements shape/dtype 推导：y 的形状与 index 一致，dtype 与 x 一致
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t MLP_GATHER_ELEMENTS_INPUT_X_INDEX = 0;
static constexpr size_t MLP_GATHER_ELEMENTS_INPUT_INDEX_INDEX = 1;
static constexpr size_t MLP_GATHER_ELEMENTS_OUTPUT_Y_INDEX = 0;

static graphStatus InferShape4MlpGatherElements(gert::InferShapeContext* context)
{
    const gert::Shape* indexShape = context->GetInputShape(MLP_GATHER_ELEMENTS_INPUT_INDEX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexShape);
    gert::Shape* yShape = context->GetOutputShape(MLP_GATHER_ELEMENTS_OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *indexShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4MlpGatherElements(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetInputDataType(MLP_GATHER_ELEMENTS_INPUT_X_INDEX);
    context->SetOutputDataType(MLP_GATHER_ELEMENTS_OUTPUT_Y_INDEX, xDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpGatherElements)
    .InferShape(InferShape4MlpGatherElements)
    .InferDataType(InferDataType4MlpGatherElements);
} // namespace ops
