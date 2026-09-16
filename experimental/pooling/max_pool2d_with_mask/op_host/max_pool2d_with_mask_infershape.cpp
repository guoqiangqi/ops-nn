/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "max_pool2d_with_mask_util.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4MaxPool2dWithMask(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    int64_t rank = inputShape->GetDimNum();
    if (rank != 3 && rank != 4) {
        OP_LOGE(context, "MaxPool2dWithMask only supports 3D or 4D input, got %ld", rank);
        return ge::GRAPH_FAILED;
    }

    int64_t n = 1;
    int64_t c = inputShape->GetDim(0);
    int64_t h = inputShape->GetDim(1);
    int64_t w = inputShape->GetDim(2);
    if (rank == 4) {
        n = inputShape->GetDim(0);
        c = inputShape->GetDim(1);
        h = inputShape->GetDim(2);
        w = inputShape->GetDim(3);
    }

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* kernelSizeList = attrs->GetListInt(ATTR_KERNEL_SIZE);
    const auto* strideList = attrs->GetListInt(ATTR_STRIDE);
    const auto* paddingList = attrs->GetListInt(ATTR_PADDING);
    const auto* dilationList = attrs->GetListInt(ATTR_DILATION);
    const bool* ceilModePtr = attrs->GetBool(ATTR_CEIL_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizeList);
    OP_CHECK_NULL_WITH_CONTEXT(context, strideList);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingList);
    OP_CHECK_NULL_WITH_CONTEXT(context, dilationList);

    int64_t kH = 0;
    int64_t kW = 0;
    MakePair(kernelSizeList->GetData(), kernelSizeList->GetSize(), 1, kH, kW);
    int64_t sH = 0;
    int64_t sW = 0;
    MakePair(strideList->GetData(), strideList->GetSize(), kH, sH, sW);
    int64_t pH = 0;
    int64_t pW = 0;
    MakePair(paddingList->GetData(), paddingList->GetSize(), 0, pH, pW);
    int64_t dH = 1;
    int64_t dW = 1;
    MakePair(dilationList->GetData(), dilationList->GetSize(), 1, dH, dW);

    if (kH <= 0 || kW <= 0 || sH <= 0 || sW <= 0) {
        OP_LOGE(context, "MaxPool2dWithMask kernelSize and stride must be positive");
        return ge::GRAPH_FAILED;
    }
    if (dH != 1 || dW != 1) {
        OP_LOGE(context, "MaxPool2dWithMask dilation only supports 1");
        return ge::GRAPH_FAILED;
    }

    bool ceilMode = (ceilModePtr != nullptr) ? *ceilModePtr : false;
    int64_t ho = PoolOutDim(h, kH, sH, pH, ceilMode);
    int64_t wo = PoolOutDim(w, kW, sW, pW, ceilMode);

    gert::Shape* outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    if (rank == 4) {
        outShape->SetDimNum(4);
        outShape->SetDim(0, n);
        outShape->SetDim(1, c);
        outShape->SetDim(2, ho);
        outShape->SetDim(3, wo);
    } else {
        outShape->SetDimNum(3);
        outShape->SetDim(0, c);
        outShape->SetDim(1, ho);
        outShape->SetDim(2, wo);
    }

    int64_t j = kH * kW;
    int64_t maskW = ((ho * wo + 15) / 16 + 1) * 32;
    gert::Shape* indicesShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    if (rank == 4) {
        indicesShape->SetDimNum(4);
        indicesShape->SetDim(0, n);
        indicesShape->SetDim(1, c);
        indicesShape->SetDim(2, j);
        indicesShape->SetDim(3, maskW);
    } else {
        indicesShape->SetDimNum(3);
        indicesShape->SetDim(0, c);
        indicesShape->SetDim(1, j);
        indicesShape->SetDim(2, maskW);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtypeMaxPool2dWithMask(gert::InferDataTypeContext* context)
{
    ge::DataType inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    context->SetOutputDataType(1, ge::DT_INT8);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPool2dWithMask)
    .InferShape(InferShape4MaxPool2dWithMask)
    .InferDataType(InferDtypeMaxPool2dWithMask);

} // namespace ops
