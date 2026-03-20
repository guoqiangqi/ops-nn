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
 * \file relu_v3_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t LAST_DIM_ALIGN = 8;
static constexpr int64_t MAX_ELEMENT_COUNT = 2147483648LL;

/**
 * @brief check shape constraint
 * @param[in] context: infer shape context
 * @param[in] xShape: input shape
 * @return: graph status
 */
static ge::graphStatus CheckShapeConstraint(const gert::InferShapeContext* context, const gert::Shape* xShape)
{
    const size_t dimNum = xShape->GetDimNum();
    if (dimNum == 0) {
        OP_LOGE(context->GetNodeName(), "Input x must have at least 1 dimension.");
        return GRAPH_FAILED;
    }

    const int64_t lastDim = xShape->GetDim(dimNum - 1);
    if (lastDim >= 0) {
        if (lastDim % LAST_DIM_ALIGN != 0) {
            OP_LOGE(context->GetNodeName(), "The last dimension of input x must be divisible by 8.");
            return GRAPH_FAILED;
        }
    }

    int64_t elementCount = 1;
    for (size_t i = 0; i < dimNum; ++i) {
        const int64_t dim = xShape->GetDim(i);
        if (dim < 0) {
            // Dynamic dimension: skip static element-count check.
            return GRAPH_SUCCESS;
        }
        if (dim == 0) {
            elementCount = 0;
            break;
        }
        if (elementCount > MAX_ELEMENT_COUNT / dim) {
            OP_LOGE(context->GetNodeName(), "Input element count exceeds max constraint 2147483648.");
            return GRAPH_FAILED;
        }
        elementCount *= dim;
    }
    if (elementCount > MAX_ELEMENT_COUNT) {
        OP_LOGE(context->GetNodeName(), "Input element count exceeds max constraint 2147483648.");
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

/**
 * @brief infer output shape
 * @param[in] context: infer shape context
 * @return: graph status
 */
static ge::graphStatus InferShapeReluV3(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeReluV3");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* maskShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskShape);

    // check shape constraint
    if (CheckShapeConstraint(context, xShape) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Check input shape constraint failed.");
        return GRAPH_FAILED;
    }

    // fill output shape size
    auto xShapeSize = xShape->GetDimNum();
    yShape->SetDimNum(xShapeSize);
    maskShape->SetDimNum(xShapeSize);
    for (size_t i = 0; i < xShapeSize; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
        maskShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeReluV3");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReluV3).InferShape(InferShapeReluV3);
} // namespace ops