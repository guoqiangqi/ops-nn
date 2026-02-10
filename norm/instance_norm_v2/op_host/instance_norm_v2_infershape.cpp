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
 * \file instance_norm_v2_infershape.cpp
 * \brief InstanceNorm V2 infer shape implementation
 */

#include "register/infer_shape_interpreter_context.h"
#include "graph/utils/type_utils.h"
#include "utils/common_shape_fns.h"
#include "utils/op_common_utils.h"

namespace ge {
IMPL_OP(InstanceNormV2).InferShape([](InferShapeContext* context) -> Status {
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape, return GRAPH_FAILED);

    auto xDataType = context->GetInputDataType(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDataType, return GRAPH_FAILED);

    // Output y has the same shape and dtype as input x
    auto yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape, return GRAPH_FAILED);

    *yShape = *xShape;

    auto yDataType = context->GetOutputDataType(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDataType, return GRAPH_FAILED);
    *yDataType = *xDataType;

    // Output mean and variance: same shape as x but with [N, C, 1, 1] for NCHW or [N, 1, 1, C] for NHWC
    // Actually mean and variance should be [N, C] without spatial dimensions
    // Let's get data format
    std::string formatStr = "NCHW";
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* dataFormat = attrs->GetString(0);
        if (dataFormat != nullptr) {
            formatStr = std::string(dataFormat);
        }
    }

    Shape meanShape(4);
    Shape varShape(4);

    if (formatStr == "NHWC") {
        // For NHWC: [N, H, W, C] -> [N, 1, 1, C]
        meanShape.SetDim(0, xShape->GetDim(0));
        meanShape.SetDim(1, 1);
        meanShape.SetDim(2, 1);
        meanShape.SetDim(3, xShape->GetDim(3));
        varShape = meanShape;
    } else {
        // For NCHW: [N, C, H, W] -> [N, C, 1, 1]
        meanShape.SetDim(0, xShape->GetDim(0));
        meanShape.SetDim(1, xShape->GetDim(1));
        meanShape.SetDim(2, 1);
        meanShape.SetDim(3, 1);
        varShape = meanShape;
    }

    auto outMeanShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outMeanShape, return GRAPH_FAILED);
    *outMeanShape = meanShape;

    auto outMeanType = context->GetOutputDataType(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outMeanType, return GRAPH_FAILED);
    *outMeanType = DT_FLOAT;

    auto outVarShape = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, outVarShape, return GRAPH_FAILED);
    *outVarShape = varShape;

    auto outVarType = context->GetOutputDataType(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, outVarType, return GRAPH_FAILED);
    *outVarType = DT_FLOAT;

    return GRAPH_SUCCESS;
});
}  // namespace ge