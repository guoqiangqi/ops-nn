/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file size_custom_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeSizeCustom(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSizeCustom");

    // 获取输入shape
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // 获取输出shape
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // Size算子输出是一个1D tensor，包含输入tensor的维度信息
    // 输出shape是 [input_ndim]，即输入tensor的维度数
    auto inputDimNum = xShape->GetDimNum();
    yShape->SetDimNum(1);  // 输出是1维
    yShape->SetDim(0, static_cast<int64_t>(inputDimNum));  // 输出大小等于输入维度数

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSizeCustom, output shape: [%ld]", inputDimNum);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSizeCustom(gert::InferDataTypeContext* context)
{
    // Size算子输出类型固定为int64
    context->SetOutputDataType(0, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SizeCustom).InferShape(InferShapeSizeCustom).InferDataType(InferDataTypeSizeCustom);
} // namespace ops
