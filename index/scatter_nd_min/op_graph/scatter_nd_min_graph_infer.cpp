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
 * \file scatter_nd_min_graph_infer.cpp
 * \brief scatter_nd_min operator graph infer resource
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr uint32_t INPUT_VAR_IDX = 0;
static constexpr uint32_t OUTPUT_VAR_IDX = 0;
static constexpr uint32_t INPUT_NODE_NUM = 3;
static constexpr uint32_t OUTPUT_NODE_NUM = 1;

static ge::graphStatus InferShape4ScatterNdMin(gert::InferShapeContext *context)
{
    OP_LOGD("InferShape4ScatterNdMin", "Begin to do InferShape4ScatterNdMin");

    if (context == nullptr) {
        OP_LOGE("InferShape4ScatterNdMin", "Context is nullptr, check failed.");
        return GRAPH_FAILED;
    }
    if (context->GetComputeNodeInputNum() != INPUT_NODE_NUM ||
        context->GetComputeNodeOutputNum() != OUTPUT_NODE_NUM) {
        return GRAPH_FAILED;
    }

    const gert::Shape *var_shape = context->GetInputShape(INPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);
    gert::Shape *output_shape = context->GetOutputShape(OUTPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    *output_shape = *var_shape;
    OP_LOGD("InferShape4ScatterNdMin", "End to do InferShape4ScatterNdMin");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ScatterNdMin(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4ScatterNdMin");

    const ge::DataType input_dtype = context->GetInputDataType(INPUT_VAR_IDX);
    context->SetOutputDataType(OUTPUT_VAR_IDX, input_dtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataType4ScatterNdMin");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeRange4ScatterNdMin(gert::InferShapeRangeContext *context)
{
    OP_LOGD("InferShapeRange4ScatterNdMin", "Begin to do InferShapeRange4ScatterNdMin");

    if (context == nullptr) {
        OP_LOGE("InferShapeRange4ScatterNdMin", "Context is nullptr, check failed.");
        return GRAPH_FAILED;
    }

    auto input_shape_range = context->GetInputShapeRange(INPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape_range);
    auto output_shape_range = context->GetOutputShapeRange(OUTPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_range);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape_range->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape_range->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_range->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_range->GetMax());

    *(output_shape_range->GetMin()) = *(input_shape_range->GetMin());
    *(output_shape_range->GetMax()) = *(input_shape_range->GetMax());

    OP_LOGD("InferShapeRange4ScatterNdMin", "End to do InferShapeRange4ScatterNdMin");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterNdMin)
    .InferShape(InferShape4ScatterNdMin)
    .InferDataType(InferDataType4ScatterNdMin)
    .InferShapeRange(InferShapeRange4ScatterNdMin);

}  // namespace ops
