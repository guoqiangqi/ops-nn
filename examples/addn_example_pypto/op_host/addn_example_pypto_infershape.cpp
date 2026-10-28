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
 * \file addn_example_pypto_infershape.cpp
 * \brief AddnExamplePypto算子的shape推理和数据类型推理实现
 *
 * 输入 x=[N, cols]，输出 y=[1, cols]（逐元素求和）。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// 常量索引定义
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr size_t OUT_DIMS = 2;

/*!
 * \brief 推理输出shape：y=[1, cols]
 */
static ge::graphStatus InferShapeAddnExamplePyto(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeAddnExamplePypto");

    // x 为 DYNAMIC 输入（N 个 [1, cols] 张量），取第 0 个张量推导 y=[1, cols]
    const gert::Shape* xShape = context->GetDynamicInputShape(IDX_0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    yShape->SetDimNum(OUT_DIMS);
    yShape->SetDim(0, 1);
    yShape->SetDim(1, xShape->GetDim(xShape->GetDimNum() - 1));

    // shapeOut = [1, rank]，rank 为动态输入张量的维数（本例每个张量为 [1, cols]，rank=2）
    gert::Shape* shapeOutShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeOutShape);
    shapeOutShape->SetDimNum(OUT_DIMS);
    shapeOutShape->SetDim(0, 1);
    shapeOutShape->SetDim(1, xShape->GetDimNum());

    OP_LOGD(context->GetNodeName(), "End to do InferShapeAddnExamplePypto");
    return GRAPH_SUCCESS;
}

/*!
 * \brief 推理输出数据类型：y 与 x 同 dtype
 */
static ge::graphStatus InferDataTypeAddnExamplePypto(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeAddnExamplePypto");

    ge::DataType xDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, xDtype);
    context->SetOutputDataType(IDX_1, ge::DT_INT64);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeAddnExamplePypto");
    return GRAPH_SUCCESS;
}

// infershape注册入口
IMPL_OP_INFERSHAPE(AddnExamplePypto).InferShape(InferShapeAddnExamplePyto).InferDataType(InferDataTypeAddnExamplePypto);
} // namespace ops
