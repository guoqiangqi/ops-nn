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

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4BnTrainingReduce(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t dimNum = xShape->GetDimNum();
    int64_t channel = 0;

    if (dimNum == 4) {
        channel = xShape->GetDim(1);
    } else if (dimNum == 5) {
        // NC1HWC0: C = C1 * C0
        channel = xShape->GetDim(1) * xShape->GetDim(4);
    } else if (dimNum == 6) {
        // NDC1HWC0: C = C1 * C0
        channel = xShape->GetDim(2) * xShape->GetDim(5);
    } else {
        channel = (dimNum >= 1) ? xShape->GetDim(0) : 1;
    }

    if (channel <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 两个输出都是 [channel]，与 FORMAT_ND 输出格式一致
    gert::Shape *outSum = context->GetOutputShape(0);
    if (outSum == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outSum = gert::Shape({channel});

    gert::Shape *outSqSum = context->GetOutputShape(1);
    if (outSqSum == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outSqSum = gert::Shape({channel});

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4BnTrainingReduce(gert::InferDataTypeContext *context)
{
    // 输出统一 fp32
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BnTrainingReduce)
    .InferShape(InferShape4BnTrainingReduce)
    .InferDataType(InferDataType4BnTrainingReduce);

} // namespace ops
