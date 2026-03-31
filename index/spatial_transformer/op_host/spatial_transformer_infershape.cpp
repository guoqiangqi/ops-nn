/**
 * Copyright (c) Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

/*!
 * \file spatial_transformer_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"

namespace ops {

const int64_t kMaxDimSize = 8;

static ge::graphStatus InferShapeRangeSpatialTransformer(gert::InferShapeRangeContext* context) {
    OP_LOGI(context->GetNodeName(), "InferShapeRangeSpatialTransformer running begin");
    auto x_shape_range = context->GetInputShapeRange(0U);
    auto theta_shape_range = context->GetInputShapeRange(1U);
    auto output_shape_range = context->GetOutputShapeRange(0U);
    
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape_range);
    OP_CHECK_NULL_WITH_CONTEXT(context, theta_shape_range);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape_range);
    
    auto x_max_shape = x_shape_range->GetMax();
    auto x_shape_dimnum = x_max_shape->GetDimNum();
    
    int64_t output_shape_max = 1;
    size_t output_shape_dim_num = 2;
    
    for (size_t i = 0U; i < x_shape_dimnum; i++) {
        if (x_max_shape->GetDim(i) < 0) {
            output_shape_max = -1;
            break;
        }
        output_shape_max *= x_max_shape->GetDim(i);
    }
    
    output_shape_range->GetMax()->SetDimNum(output_shape_dim_num);
    output_shape_range->GetMax()->SetDim(0, output_shape_max);
    output_shape_range->GetMax()->SetDim(1, x_shape_dimnum);
    output_shape_range->GetMin()->SetDimNum(output_shape_dim_num);
    output_shape_range->GetMin()->SetDim(0, 0);
    output_shape_range->GetMin()->SetDim(1, x_shape_dimnum);
    
    OP_LOGI(context->GetNodeName(), "InferShapeRangeSpatialTransformer running success");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4SpatialTransformer(gert::InferDataTypeContext* context) {
    OP_LOGI(context->GetNodeName(), "Begin InferDataType4SpatialTransformer.");
    
    auto input_dtype = context->GetInputDataType(0U);
    context->SetOutputDataType(0, input_dtype);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4SpatialTransformer(gert::InferShapeContext* context) {
    OP_LOGI(context->GetNodeName(), "InferShape4SpatialTransformer running begin");
    
    auto inShape = context->GetInputShape(0U);
    auto outShape = context->GetOutputShape(0U);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    
    auto dims_num = inShape->GetDimNum();
    OP_CHECK_IF(
        dims_num < 1, OP_LOGE(context->GetNodeName(), "input x must be at least 1D, actual is %zu", dims_num),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dims_num > kMaxDimSize, OP_LOGE(context->GetNodeName(), "input x must be at most 8D, actual is %zu", dims_num),
        return ge::GRAPH_FAILED);
    
    if (Ops::Base::IsUnknownRank(*inShape)) {
        OP_LOGW("InferShape4SpatialTransformer", "the input shape is [-2], set output shape is [-1, -1]!");
        outShape->SetDim(0, ge::UNKNOWN_DIM);
        outShape->SetDim(1, ge::UNKNOWN_DIM);
    } else {
        outShape->SetDim(0, ge::UNKNOWN_DIM);
        outShape->SetDim(1, dims_num);
    }
    
    OP_LOGI(context->GetNodeName(), "InferShape4SpatialTransformer running success");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SpatialTransformer)
    .InferShape(InferShape4SpatialTransformer)
    .InferShapeRange(InferShapeRangeSpatialTransformer)
    .InferDataType(InferDataType4SpatialTransformer);

} // namespace ops