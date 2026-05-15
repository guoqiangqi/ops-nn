/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file average_pooling_grad_infershape.cpp
 * \brief AveragePoolingGrad算子的shape推理
 *
 * dx shape [N, C, H, W] 从 dy shape [N, C, H_out, W_out] + pool 属性推导:
 *   H = (H_out - 1) * sH + kH - 2 * pH
 *   W = (W_out - 1) * sW + kW - 2 * pW
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t DIM_NUM = 4;

static constexpr size_t KSIZE_ATTR_IDX = 0;
static constexpr size_t STRIDES_ATTR_IDX = 1;
static constexpr size_t PADS_ATTR_IDX = 2;

static ge::graphStatus InferShapeAveragePoolingGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeAveragePoolingGrad");

    const gert::Shape* dyShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);

    if (dyShape->GetDimNum() != DIM_NUM) {
        OP_LOGE(context->GetNodeName(), "dy must be 4D, got %zu dims", dyShape->GetDimNum());
        return GRAPH_FAILED;
    }

    int64_t N = dyShape->GetDim(0);
    int64_t C = dyShape->GetDim(1);
    int64_t H_out = dyShape->GetDim(2);
    int64_t W_out = dyShape->GetDim(3);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* kernelSizeList = attrs->GetListInt(KSIZE_ATTR_IDX);
    const auto* stridesList = attrs->GetListInt(STRIDES_ATTR_IDX);
    const auto* padsList = attrs->GetListInt(PADS_ATTR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizeList);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesList);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsList);

    const int64_t* ksData = kernelSizeList->GetData();
    const int64_t* stData = stridesList->GetData();
    const int64_t* pdData = padsList->GetData();

    int64_t kH = (kernelSizeList->GetSize() >= 2) ? ksData[0] : 1;
    int64_t kW = (kernelSizeList->GetSize() >= 2) ? ksData[1] : kH;
    int64_t sH = (stridesList->GetSize() >= 2) ? stData[0] : 1;
    int64_t sW = (stridesList->GetSize() >= 2) ? stData[1] : sH;
    int64_t pH = (padsList->GetSize() >= 2) ? pdData[0] : 0;
    int64_t pW = (padsList->GetSize() >= 2) ? pdData[1] : pH;

    int64_t H = (H_out - 1) * sH + kH - 2 * pH;
    int64_t W = (W_out - 1) * sW + kW - 2 * pW;

    gert::Shape* dxShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);

    dxShape->SetDimNum(DIM_NUM);
    dxShape->SetDim(0, N);
    dxShape->SetDim(1, C);
    dxShape->SetDim(2, H);
    dxShape->SetDim(3, W);

    OP_LOGD(context->GetNodeName(), "End InferShapeAveragePoolingGrad: dx=[%ld,%ld,%ld,%ld]", N, C, H, W);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAveragePoolingGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferDataTypeAveragePoolingGrad");

    ge::DataType dtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, dtype);

    OP_LOGD(context->GetNodeName(), "End InferDataTypeAveragePoolingGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AveragePoolingGrad).InferShape(InferShapeAveragePoolingGrad).InferDataType(InferDataTypeAveragePoolingGrad);
} // namespace ops
