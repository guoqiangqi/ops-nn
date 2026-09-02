/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2_infershape.cpp
 * \brief RnnGenMaskV2 shape/DataType推导：seq_mask shape = [x.dim0, x.dim1, hidden_size]
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;
static constexpr size_t MIN_DIM_X = 2; // x取前两维作T/B，与canndev标杆一致（允许>3维）

static ge::graphStatus InferShapeRnnGenMaskV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeRnnGenMaskV2");

    const gert::Shape* seqLenShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, seqLenShape);
    const gert::Shape* xShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // seq_length允许标量（BlockLSTM兼容，B按1处理）或1维
    OP_CHECK_IF(
        !seqLenShape->IsScalar() && seqLenShape->GetDimNum() != 1,
        OP_LOGE(context, "The dim num of seq_length should be 1, but %zu was obtained.", seqLenShape->GetDimNum()),
        return GRAPH_FAILED);
    // x允许不低于2维（仅取前两维作T/B，多余维度不参与），与canndev标杆一致
    OP_CHECK_IF(
        xShape->GetDimNum() < MIN_DIM_X,
        OP_LOGE(context, "The dim num of x should not be less than 2, but %zu was obtained.", xShape->GetDimNum()),
        return GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* hiddenSizePtr = attrs->GetAttrPointer<int64_t>(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, hiddenSizePtr);
    int64_t hiddenSize = *hiddenSizePtr;
    OP_CHECK_IF(hiddenSize < 0,
                OP_LOGE(context, "hidden_size should not be negative, but %lld was obtained.", hiddenSize),
                return GRAPH_FAILED);

    gert::Shape* outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    outShape->SetDimNum(3);
    outShape->SetDim(IDX_0, xShape->GetDim(IDX_0));
    outShape->SetDim(IDX_1, xShape->GetDim(IDX_1));
    outShape->SetDim(IDX_2, hiddenSize);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeRnnGenMaskV2");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeRnnGenMaskV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeRnnGenMaskV2");
    // 输出类型与x保持一致
    context->SetOutputDataType(IDX_0, context->GetInputDataType(IDX_1));
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeRnnGenMaskV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RnnGenMaskV2).InferShape(InferShapeRnnGenMaskV2).InferDataType(InferDataTypeRnnGenMaskV2);
} // namespace ops
