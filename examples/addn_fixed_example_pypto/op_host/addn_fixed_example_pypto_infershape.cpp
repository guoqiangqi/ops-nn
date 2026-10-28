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
 * \file addn_fixed_example_pypto_infershape.cpp
 * \brief AddnFixedExamplePypto算子的shape推理和数据类型推理实现
 *
 * 输入 x=[N, cols]，输出 y=[1, cols]（逐元素求和）。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr size_t OUT_DIMS = 2;

/*!
 * \brief 推理输出shape：y=[1, cols]
 */
static ge::graphStatus InferShapeAddnFixedExamplePypto(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeAddnFixedExamplePypto");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // x 为 [N, cols]，y 取 [1, cols]
    yShape->SetDimNum(OUT_DIMS);
    yShape->SetDim(0, 1);
    yShape->SetDim(1, xShape->GetDim(1));

    OP_LOGD(context->GetNodeName(), "End to do InferShapeAddnFixedExamplePypto");
    return GRAPH_SUCCESS;
}

/*!
 * \brief 推理输出数据类型：y 与 x 同 dtype
 */
static ge::graphStatus InferDataTypeAddnFixedExamplePypto(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeAddnFixedExamplePypto");

    ge::DataType xDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeAddnFixedExamplePypto");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddnFixedExamplePypto)
    .InferShape(InferShapeAddnFixedExamplePypto)
    .InferDataType(InferDataTypeAddnFixedExamplePypto);
} // namespace ops
