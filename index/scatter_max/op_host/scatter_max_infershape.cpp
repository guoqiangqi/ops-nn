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
 * \file scatter_max_infershape.cpp
 * \brief ScatterMax shape inference
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShapeScatterMax(gert::InferShapeContext* context)
{
    // 输出 shape 推导：output_shape = var_shape（inplace 操作，shape 不变）
    const gert::Shape* varShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    gert::Shape* outVarShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outVarShape);

    auto varDimNum = varShape->GetDimNum();
    outVarShape->SetDimNum(varDimNum);
    for (size_t i = 0; i < varDimNum; i++) {
        outVarShape->SetDim(i, varShape->GetDim(i));
    }

    // shape 约束校验：updates_shape = indices_shape + var_shape[1:]
    // 支持标量 indices 特殊处理：当 indices 为 (1,) 时视为标量
    const gert::Shape* indicesShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    const gert::Shape* updatesShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesShape);

    auto indicesDimNum = indicesShape->GetDimNum();
    auto updatesDimNum = updatesShape->GetDimNum();

    // 标量 indices 特殊处理：indices 为 (1,) 且 var 和 updates 维度差为 1 时，视为标量
    bool isScalarIndices = (indicesDimNum == 1 && indicesShape->GetDim(0) == 1 &&
                            varDimNum - updatesDimNum == 1);
    int64_t effectiveIndicesDimNum = isScalarIndices ? 0 : indicesDimNum;

    OP_CHECK_IF(updatesDimNum != effectiveIndicesDimNum + varDimNum - 1,
        OP_LOGE(context, "ScatterMax: updates dimNum(%zu) must equal indices dimNum(%zu) + var dimNum(%zu) - 1"
                 " (effectiveIndicesDimNum=%zu, isScalarIndices=%d)",
                 updatesDimNum, indicesDimNum, varDimNum, effectiveIndicesDimNum, isScalarIndices),
        return ge::GRAPH_FAILED);

    // updates 前 effectiveIndicesDimNum 维必须与 indices shape 一致
    for (size_t i = 0; i < effectiveIndicesDimNum; i++) {
        OP_CHECK_IF(updatesShape->GetDim(i) != indicesShape->GetDim(i),
            OP_LOGE(context, "ScatterMax: updates dim[%zu](%ld) must equal indices dim[%zu](%ld)",
                     i, updatesShape->GetDim(i), i, indicesShape->GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    // updates 后 varDimNum-1 维必须与 var_shape[1:] 一致
    for (size_t i = effectiveIndicesDimNum; i < updatesDimNum; i++) {
        OP_CHECK_IF(updatesShape->GetDim(i) != varShape->GetDim(i - effectiveIndicesDimNum + 1),
            OP_LOGE(context, "ScatterMax: updates dim[%zu](%ld) must equal var dim[%zu](%ld)",
                     i, updatesShape->GetDim(i), i - effectiveIndicesDimNum + 1,
                     varShape->GetDim(i - effectiveIndicesDimNum + 1)),
            return ge::GRAPH_FAILED);
    }

    // dtype 约束校验：var.dtype == updates.dtype
    auto varDesc = context->GetInputDesc(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    auto updatesDesc = context->GetInputDesc(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesDesc);
    ge::DataType varDtype = varDesc->GetDataType();
    ge::DataType updatesDtype = updatesDesc->GetDataType();
    OP_CHECK_IF(varDtype != updatesDtype,
        OP_LOGE(context, "ScatterMax: var and updates dtype must be same"),
        return ge::GRAPH_FAILED);

    // indices dtype 约束：indices.dtype 必须为 int32 或 int64
    auto indicesDesc = context->GetInputDesc(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::DataType indicesDtype = indicesDesc->GetDataType();
    OP_CHECK_IF(indicesDtype != ge::DT_INT32 && indicesDtype != ge::DT_INT64,
        OP_LOGE(context, "ScatterMax: indices dtype must be int32 or int64"),
        return ge::GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeScatterMax(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeScatterMax");
    ge::DataType varDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, varDtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeScatterMax");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterMax).InferShape(InferShapeScatterMax).InferDataType(InferDataTypeScatterMax);
} // namespace ops