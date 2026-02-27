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
 * \file sorted_sparse_segment_mean_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

constexpr size_t kInputIndex0 = 0U;
constexpr size_t kInputIndex1 = 1U;
constexpr size_t kInputIndex2 = 2U;
constexpr size_t kInputIndex3 = 3U;
constexpr size_t kInputIndex4 = 4U;
constexpr size_t kOutputIndex0 = 0U;

static graphStatus InferDtypeForSortedSparseSegmentMeanGrad(gert::InferDataTypeContext* context) {
    OP_LOGI(context->GetNodeName(), "Begin to do InferDtypeForSortedSparseSegmentMeanGrad");
    DataType x_data_type = context->GetInputDataType(kInputIndex0);
    context->SetOutputDataType(kOutputIndex0, x_data_type);
    return GRAPH_SUCCESS;
}

static ge::graphStatus CheckInputAndOutputNum(gert::InferShapeContext *context) {
    OP_LOGI(context->GetNodeName(), "Begin to do CheckInputAndOutputNum");
    constexpr size_t INPUT_NUM = 5;
    constexpr size_t OUTPUT_NUM = 1;
    OP_LOGE_IF(INPUT_NUM != context->GetComputeNodeInputNum(),
               ge::GRAPH_FAILED, context->GetNodeName(),
               "input size should be 5, got[%zu]", context->GetComputeNodeInputNum());
    OP_LOGE_IF(OUTPUT_NUM != context->GetComputeNodeOutputNum(),
               ge::GRAPH_FAILED, context->GetNodeName(),
               "output size should be 1, got[%zu]", context->GetComputeNodeOutputNum());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SortedSparseSegmentMeanGradCheck(gert::InferShapeContext *context) {
    OP_LOGI(context->GetNodeName(), "Begin to do InferShapeForSortedSparseSegmentMeanGrad check");
    const gert::Shape *x_shape = context->GetInputShape(kInputIndex0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape unused_shape;
    OP_LOGE_IF(WithRankAtLeast(x_shape, kRank1, &unused_shape, context->GetNodeName()) != GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(),
               "failed to call WithRankAtLeast function");
    const gert::Shape *indices_shape = context->GetInputShape(kInputIndex1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, indices_shape);
    OP_LOGE_IF(WithRank(indices_shape, kRank1, &unused_shape, context->GetNodeName()) != GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(),
               "failed to call WithRank function");
    const gert::Shape *location_shape = context->GetInputShape(kInputIndex2);
    OPS_CHECK_NULL_WITH_CONTEXT(context, location_shape);
    OP_LOGE_IF(WithRank(location_shape, kRank1, &unused_shape, context->GetNodeName()) != GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(),
               "failed to call WithRank function");
    const gert::Shape *segment_ids_shape = context->GetInputShape(kInputIndex3);
    OPS_CHECK_NULL_WITH_CONTEXT(context, segment_ids_shape);
    gert::Shape unused_out;
    OP_LOGE_IF(Merge(segment_ids_shape, indices_shape, &unused_out, context->GetNodeName()) != GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(),
               "call merge function failed.");
    const gert::Shape *out_dim_0_shape = context->GetInputShape(kInputIndex4);
    OPS_CHECK_NULL_WITH_CONTEXT(context, out_dim_0_shape);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForSortedSparseSegmentMeanGrad(gert::InferShapeContext *context) {
    OP_LOGI(context->GetNodeName(), "Begin to do InferShapeForSortedSparseSegmentMeanGrad");
    OP_LOGE_IF(CheckInputAndOutputNum(context) != GRAPH_SUCCESS, ge::GRAPH_FAILED, 
               context->GetNodeName(), "num check failed.");
    const gert::Shape *x_shape = context->GetInputShape(kInputIndex0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape *y_shape = context->GetOutputShape(kOutputIndex0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    gert::Shape const_shape;
    bool can_get_output_dim0 = GetConstIntToShape<gert::InferShapeContext>(context, kInputIndex4, const_shape);
    if (IsUnknownRank(x_shape)) {
        OP_LOGD(context->GetNodeName(), "Input shape is -2, set output shape to (-2, )");
        return SetUnknownRank(y_shape);
    } else if (IsUnknownShape(x_shape) || !can_get_output_dim0) {
        y_shape->SetDimNum(x_shape->GetDimNum());
        for (uint32_t i = 0; i < x_shape->GetDimNum(); i++) {
            y_shape->SetDim(i, -1);
        }
        return ge::GRAPH_SUCCESS;
    } else {
        OP_LOGE_IF(SortedSparseSegmentMeanGradCheck(context) != GRAPH_SUCCESS, ge::GRAPH_FAILED, 
                   context->GetNodeName(), "check failed.");
        int64_t start = 1;
        int64_t stride = 1;
        gert::Shape sub_shape_out;
        struct SubShapePara para(start, static_cast<int64_t>(x_shape->GetDimNum()), stride);
        OP_LOGE_IF(SubShape(x_shape, para, &sub_shape_out, context->GetNodeName()) != GRAPH_SUCCESS,
                   ge::GRAPH_FAILED, context->GetNodeName(), "call SubShape function failed.");
        gert::Shape dim0_shape;
        const gert::Tensor *out_dim_0_tensor = context->GetInputTensor(kInputIndex4);
        OPS_CHECK_NULL_WITH_CONTEXT(context, out_dim_0_tensor);
        int32_t dims0_data = *(out_dim_0_tensor->GetData<int32_t>());
        dim0_shape = gert::Shape({dims0_data});
        gert::Shape out;
        OP_LOGE_IF(Concatenate(&dim0_shape, &sub_shape_out, &out) != GRAPH_SUCCESS,
                   ge::GRAPH_FAILED, context->GetNodeName(),
                   "call Concatenate function failed.");
        *y_shape = out;
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForSortedSparseSegmentMeanGrad");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ScatterElementsV2(gert::InferShapeContext* context)
{
    const gert::Shape* var_in_shape = context->GetInputShape(0);
    gert::Shape* var_out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_in_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_out_shape);

    *var_out_shape = *var_in_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SortedSparseSegmentMeanGrad)
    .InputsDataDependency({kInputIndex4})
    .InferShape(InferShapeForSortedSparseSegmentMeanGrad)
    .InferDataType(InferDtypeForSortedSparseSegmentMeanGrad);
} // namespace ops