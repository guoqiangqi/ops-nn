/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_scatter_add_graph_infer.cpp
 * \brief inplace_scatter_add operater graph infer resource
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputIndexVar = 0U;
constexpr size_t kOutputIndexVar = 0U;
} // namespace

static ge::graphStatus InferShapeForInplaceScatterAdd(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("InplaceScatterAdd", "InferShapeContext is nullptr, check failed.");
        return GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "Begin to do InferShapeForInplaceScatterAdd");
    const gert::Shape* varShape = context->GetInputShape(kInputIndexVar);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    gert::Shape* varOutShape = context->GetOutputShape(kOutputIndexVar);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    *varOutShape = *varShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForInplaceScatterAdd(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("InplaceScatterAdd", "InferDataTypeContext is nullptr, check failed.");
        return GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "Begin to do InferDataTypeForInplaceScatterAdd");
    const ge::DataType varDataType = context->GetInputDataType(kInputIndexVar);
    return context->SetOutputDataType(kOutputIndexVar, varDataType);
}

IMPL_OP_INFERSHAPE(InplaceScatterAdd)
    .InferShape(InferShapeForInplaceScatterAdd)
    .InferDataType(InferDataTypeForInplaceScatterAdd);
} // namespace ops
