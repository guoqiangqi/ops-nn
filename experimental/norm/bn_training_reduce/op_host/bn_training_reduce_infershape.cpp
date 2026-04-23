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
namespace {

static ge::graphStatus BuildOutputShapeSameRank(
    const gert::Shape *xShape,
    ge::Format format,
    gert::Shape *outShape)
{
    if (xShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t dimNum = xShape->GetDimNum();

    switch (format) {
        case ge::FORMAT_NCHW:
            if (dimNum != 4) {
                return ge::GRAPH_FAILED;
            }
            *outShape = gert::Shape({1, xShape->GetDim(1), 1, 1});
            return ge::GRAPH_SUCCESS;

        case ge::FORMAT_NHWC:
            if (dimNum != 4) {
                return ge::GRAPH_FAILED;
            }
            *outShape = gert::Shape({1, 1, 1, xShape->GetDim(3)});
            return ge::GRAPH_SUCCESS;

        case ge::FORMAT_NCDHW:
            if (dimNum != 5) {
                return ge::GRAPH_FAILED;
            }
            *outShape = gert::Shape({1, xShape->GetDim(1), 1, 1, 1});
            return ge::GRAPH_SUCCESS;

        case ge::FORMAT_NC1HWC0:
            if (dimNum != 5) {
                return ge::GRAPH_FAILED;
            }
            *outShape = gert::Shape({1, xShape->GetDim(1), 1, 1, xShape->GetDim(4)});
            return ge::GRAPH_SUCCESS;

        case ge::FORMAT_NDC1HWC0:
            if (dimNum != 6) {
                return ge::GRAPH_FAILED;
            }
            *outShape = gert::Shape({1, 1, xShape->GetDim(2), 1, 1, xShape->GetDim(5)});
            return ge::GRAPH_SUCCESS;

        case ge::FORMAT_ND:
        default:
            // ND 兜底：保留 dim0，其余维度置 1
            if (dimNum == 0) {
                *outShape = gert::Shape({});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 1) {
                *outShape = gert::Shape({xShape->GetDim(0)});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 2) {
                *outShape = gert::Shape({xShape->GetDim(0), 1});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 3) {
                *outShape = gert::Shape({xShape->GetDim(0), 1, 1});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 4) {
                *outShape = gert::Shape({xShape->GetDim(0), 1, 1, 1});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 5) {
                *outShape = gert::Shape({xShape->GetDim(0), 1, 1, 1, 1});
                return ge::GRAPH_SUCCESS;
            }
            if (dimNum == 6) {
                *outShape = gert::Shape({xShape->GetDim(0), 1, 1, 1, 1, 1});
                return ge::GRAPH_SUCCESS;
            }
            return ge::GRAPH_FAILED;
    }
}

}  // namespace

static ge::graphStatus InferShape4BnTrainingReduce(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto *inputTensor = context->GetInputTensor(0);
    if (inputTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::Format format = inputTensor->GetOriginFormat();

    gert::Shape *outSum = context->GetOutputShape(0);
    if (outSum == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape *outSqSum = context->GetOutputShape(1);
    if (outSqSum == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (BuildOutputShapeSameRank(xShape, format, outSum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (BuildOutputShapeSameRank(xShape, format, outSqSum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4BnTrainingReduce(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BnTrainingReduce)
    .InferShape(InferShape4BnTrainingReduce)
    .InferDataType(InferDataType4BnTrainingReduce);

}  // namespace ops