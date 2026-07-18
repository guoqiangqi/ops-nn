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
 * \file fused_patch_mlp_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr size_t IDX_X = 0;
static constexpr size_t IDX_BIASES = 2;
static constexpr size_t IDX_Y = 0;
static constexpr size_t ATTR_NUM_LAYERS = 0;

// y 与 x 的前置维度一致，最后一维由 patch_size 替换为 hidden_size；
// hidden_size = biases_length / num_layers。
static ge::graphStatus InferShape4FusedPatchMlp(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4FusedPatchMlp");

    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* biasesShape = context->GetInputShape(IDX_BIASES);
    OP_CHECK_NULL_WITH_CONTEXT(context, biasesShape);
    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* numLayersPtr = attrs->GetInt(ATTR_NUM_LAYERS);
    OP_CHECK_NULL_WITH_CONTEXT(context, numLayersPtr);
    const int64_t numLayers = *numLayersPtr;
    OP_CHECK_IF(numLayers <= 0,
                OP_LOGE(context->GetNodeName(), "num_layers must be greater than 0, got %ld.", numLayers),
                return ge::GRAPH_FAILED);

    const size_t xDimNum = xShape->GetDimNum();
    OP_CHECK_IF(xDimNum < 2, OP_LOGE(context->GetNodeName(), "x dim num must be no less than 2, got %zu.", xDimNum),
                return ge::GRAPH_FAILED);

    // biases 一维，长度为 num_layers * hidden_size
    const int64_t biasesLen = biasesShape->GetShapeSize();
    // 校验 biasesLen 是否能被 numLayers 整除
    if (biasesLen % numLayers != 0) {
        OP_LOGE(context->GetNodeName(), "biases_len(%ld) must be divisible by num_layers(%ld), but got remainder %ld.",
                biasesLen, numLayers, biasesLen % numLayers);
        return ge::GRAPH_FAILED;
    }
    const int64_t hiddenSize = biasesLen / numLayers;
    OP_CHECK_IF(
        hiddenSize <= 0,
        OP_LOGE(context->GetNodeName(),
                "hidden_size(=biases_length/num_layers) must be greater than 0, biases_length=%ld num_layers=%ld.",
                biasesLen, numLayers),
        return ge::GRAPH_FAILED);

    // 前置维度与 x 保持一致，最后一维替换为 hidden_size
    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i + 1 < xDimNum; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    yShape->SetDim(xDimNum - 1, hiddenSize);

    OP_LOGD(context->GetNodeName(), "End to do InferShape4FusedPatchMlp");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4FusedPatchMlp(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4FusedPatchMlp");
    context->SetOutputDataType(IDX_Y, context->GetInputDataType(IDX_X));
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4FusedPatchMlp");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedPatchMlp).InferShape(InferShape4FusedPatchMlp).InferDataType(InferDataType4FusedPatchMlp);
} // namespace ops
