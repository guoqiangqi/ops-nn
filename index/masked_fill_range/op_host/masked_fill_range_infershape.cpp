/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_fill_range_infershape.cpp
 * \brief MaskedFillRange 算子的 shape/dtype 推导
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
namespace {
constexpr size_t IDX_X = 0;
constexpr size_t IDX_Y = 0;
} // namespace

/*!
 * \brief 推理 MaskedFillRange 的输出 shape，输出 shape 与输入 x 相同
 */
static ge::graphStatus InferShapeMaskedFillRange(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMaskedFillRange");

    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const auto xShapeSize = xShape->GetDimNum();
    yShape->SetDimNum(xShapeSize);
    for (size_t i = 0; i < xShapeSize; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeMaskedFillRange");
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 推理 MaskedFillRange 的输出数据类型，输出 dtype 与输入 x 相同
 */
static ge::graphStatus InferDataTypeMaskedFillRange(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeMaskedFillRange");

    ge::DataType xDtype = context->GetInputDataType(IDX_X);
    context->SetOutputDataType(IDX_Y, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeMaskedFillRange");
    return ge::GRAPH_SUCCESS;
}

// infershape 注册入口
IMPL_OP_INFERSHAPE(MaskedFillRange)
    .InferShape(InferShapeMaskedFillRange)
    .InferDataType(InferDataTypeMaskedFillRange);
} // namespace ops
