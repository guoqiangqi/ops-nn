/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

namespace ge {
graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(0);
    gert::Shape* sumShape = context->GetOutputShape(0);
    gert::Shape* squareSumShape = context->GetOutputShape(1);
    if (xShape == nullptr || xDesc == nullptr || sumShape == nullptr || squareSumShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce requires input x and two outputs.");
        return GRAPH_FAILED;
    }

    const bool isUnknownRank = xShape->GetDimNum() == 1 && xShape->GetDim(0) == UNKNOWN_DIM_NUM;
    if (isUnknownRank) {
        *sumShape = *xShape;
        *squareSumShape = *xShape;
        return GRAPH_SUCCESS;
    }
    if (xShape->GetDimNum() != 4) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x rank must be 4, but got %zu.", xShape->GetDimNum());
        return GRAPH_FAILED;
    }
    if (xDesc->GetOriginFormat() != FORMAT_NCHW) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x format must be NCHW, but got %d.",
                static_cast<int32_t>(xDesc->GetOriginFormat()));
        return GRAPH_FAILED;
    }

    const int64_t channel = xShape->GetDim(1);
    sumShape->SetDimNum(1);
    sumShape->SetDim(0, channel);
    squareSumShape->SetDimNum(1);
    squareSumShape->SetDim(0, channel);
    return GRAPH_SUCCESS;
}

graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const DataType xDataType = context->GetInputDataType(0);
    if (xDataType != DT_FLOAT16 && xDataType != DT_BF16 && xDataType != DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "BNTrainingReduce input x dtype is not supported: %d.",
                static_cast<int32_t>(xDataType));
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set BNTrainingReduce sum output dtype.");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(1, DT_FLOAT) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set BNTrainingReduce square_sum output dtype.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
IMPL_OP_INFERSHAPE(BNTrainingReduce).InferShape(ge::InferShape);
IMPL_OP(BNTrainingReduce).InferDataType(ge::InferDataType);
} // namespace ops
