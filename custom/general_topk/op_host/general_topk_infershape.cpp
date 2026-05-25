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
 * \file general_topk_infershape.cpp
 * \brief infer shape for general_topk
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

constexpr int32_t INDEX_INPUT_X = 0;
constexpr int32_t INDEX_OUTPUT_VALUES = 0;
constexpr int32_t INDEX_OUTPUT_INDICES = 1;
constexpr int32_t INDEX_ATTR_K = 0;
constexpr int32_t INDEX_ATTR_DIM = 1;

static ge::graphStatus InferShapeGeneralTopk(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeGeneralTopk");

    const gert::Shape* xShape = context->GetInputShape(INDEX_INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* valuesShape = context->GetOutputShape(INDEX_OUTPUT_VALUES);
    OP_CHECK_NULL_WITH_CONTEXT(context, valuesShape);
    gert::Shape* indicesShape = context->GetOutputShape(INDEX_OUTPUT_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // Get k attribute (required)
    const auto* kPtr = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_K);
    OP_CHECK_NULL_WITH_CONTEXT(context, kPtr);
    int64_t k = *kPtr;

    // Get dim attribute (optional, default -1)
    int64_t dim = -1;
    const auto* dimPtr = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DIM);
    if (dimPtr != nullptr) {
        dim = *dimPtr;
    }

    int64_t ndim = static_cast<int64_t>(xShape->GetDimNum());

    // Handle scalar input (ndim == 0)
    if (ndim == 0) {
        // Scalar: k must be 0 or 1
        if (k == 0) {
            // Output is also empty
        } else {
            // k=1: output is scalar
        }
        valuesShape->SetDimNum(0);
        indicesShape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }

    // Normalize dim
    if (dim < 0) {
        dim += ndim;
    }
    OP_CHECK_IF(dim < 0 || dim >= ndim,
        OP_LOGE(context, "dim %ld out of range for ndim %ld", dim, ndim),
        return ge::GRAPH_FAILED);

    // Validate k
    OP_CHECK_IF(
        k < 0 || k > static_cast<int64_t>(xShape->GetDim(static_cast<size_t>(dim))),
        OP_LOGE(context, "k %ld not in range for dimension %ld (size %ld)",
            k, dim, xShape->GetDim(static_cast<size_t>(dim))),
        return ge::GRAPH_FAILED);

    // Set output shapes: copy input shape, replace dim with k
    valuesShape->SetDimNum(static_cast<size_t>(ndim));
    indicesShape->SetDimNum(static_cast<size_t>(ndim));

    for (int64_t i = 0; i < ndim; i++) {
        if (i == dim) {
            valuesShape->SetDim(static_cast<size_t>(i), k);
            indicesShape->SetDim(static_cast<size_t>(i), k);
        } else {
            valuesShape->SetDim(static_cast<size_t>(i), xShape->GetDim(static_cast<size_t>(i)));
            indicesShape->SetDim(static_cast<size_t>(i), xShape->GetDim(static_cast<size_t>(i)));
        }
    }

    // Output dtype:
    //   values dtype = input x dtype (handled by framework via _def.cpp DataType mapping)
    //   indices dtype = int64 (handled by framework)

    OP_LOGD(context->GetNodeName(), "End to do InferShapeGeneralTopk");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GeneralTopk).InferShape(InferShapeGeneralTopk);
}  // namespace ops
