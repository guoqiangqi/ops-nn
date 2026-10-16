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
 * \file mlp_index_put_infershape.cpp
 * \brief MlpIndexPut shape/dtype 推导：output 末维与 value 一致，dtype 与 value 一致
 *
 * 说明：output 的第 0 维（目标行数 dst_length）无法由 value/indices 推导，由调用方在运行时
 * 决定，因此标记为动态维 -1；末维（hidden）与 value 保持一致，dtype 与 value 相同。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t MLP_INDEX_PUT_INPUT_VALUE_INDEX = 0;
static constexpr size_t MLP_INDEX_PUT_INPUT_INDICES_INDEX = 1;
static constexpr size_t MLP_INDEX_PUT_OUTPUT_OUTPUT_INDEX = 0;

static graphStatus InferShape4MlpIndexPut(gert::InferShapeContext* context)
{
    const gert::Shape* valueShape = context->GetInputShape(MLP_INDEX_PUT_INPUT_VALUE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueShape);
    const gert::Shape* indicesShape = context->GetInputShape(MLP_INDEX_PUT_INPUT_INDICES_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    gert::Shape* outputShape = context->GetOutputShape(MLP_INDEX_PUT_OUTPUT_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    size_t valueDimNum = valueShape->GetDimNum();
    size_t indicesDimNum = indicesShape->GetDimNum();
    if (valueDimNum != 1 && valueDimNum != 2) {
        OP_LOGE(context->GetNodeName(), "Dim of value must be 1 or 2, but got %zu.", valueDimNum);
        return ge::GRAPH_FAILED;
    }
    if (indicesDimNum != 1 && indicesDimNum != 2) {
        OP_LOGE(context->GetNodeName(), "Dim of indices must be 1 or 2, but got %zu.", indicesDimNum);
        return ge::GRAPH_FAILED;
    }
    if (valueShape->GetDim(0) != indicesShape->GetDim(0)) {
        OP_LOGE(context->GetNodeName(), "Dim0 of value must equal dim0 of indices.");
        return ge::GRAPH_FAILED;
    }

    // output 第 0 维（目标行数）由调用方在运行时决定，无法由输入推导，标记为动态维 -1；
    // 末维（hidden）与 value 保持一致
    if (valueDimNum == 2) {
        outputShape->SetDimNum(2);
        outputShape->SetDim(0, -1);
        outputShape->SetDim(1, valueShape->GetDim(1));
    } else {
        outputShape->SetDimNum(1);
        outputShape->SetDim(0, -1);
    }
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4MlpIndexPut(gert::InferDataTypeContext* context)
{
    auto valueDtype = context->GetInputDataType(MLP_INDEX_PUT_INPUT_VALUE_INDEX);
    context->SetOutputDataType(MLP_INDEX_PUT_OUTPUT_OUTPUT_INDEX, valueDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpIndexPut).InferShape(InferShape4MlpIndexPut).InferDataType(InferDataType4MlpIndexPut);
} // namespace ops
