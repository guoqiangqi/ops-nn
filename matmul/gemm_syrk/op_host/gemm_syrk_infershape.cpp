/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemm_syrk_infershape.cpp
 * \brief GemmSyrk infer shape: output mirrors the in-place c input.
 */
#include <string>

#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "runtime/infer_datatype_context.h"

namespace {
constexpr uint32_t A_INDEX = 0;
constexpr uint32_t C_INDEX = 1;
constexpr size_t GEMM_SYRK_MIN_SHAPE_SIZE = 2;
constexpr size_t GEMM_SYRK_MAX_SHAPE_SIZE = 3;
constexpr const char* OP_NAME = "GemmSyrk";

const char* GetValidOpName(const gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char* nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

static ge::graphStatus IsInputTensorNull(const gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(A_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(C_INDEX));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4GemmSyrk(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const char* opName = GetValidOpName(context);
    OP_CHECK_IF(IsInputTensorNull(context) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "a, c", "null", "a and c can not be null"),
                return ge::GRAPH_FAILED);

    auto shapeA = context->GetInputShape(A_INDEX);
    auto shapeC = context->GetInputShape(C_INDEX);
    const size_t dimA = shapeA->GetDimNum();
    const size_t dimC = shapeC->GetDimNum();
    const bool anyUnknownRank = Ops::NN::CheckIsUnknownDimNum(*shapeA) || Ops::NN::CheckIsUnknownDimNum(*shapeC);
    if (!anyUnknownRank) {
        if (dimA != dimC || dimA < GEMM_SYRK_MIN_SHAPE_SIZE || dimA > GEMM_SYRK_MAX_SHAPE_SIZE) {
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                opName, "a, c", Ops::NN::FormatString("%zuD, %zuD", dimA, dimC).c_str(),
                "the shape dims of a and c must be the same and within the range [2, 3]");
            return ge::GRAPH_FAILED;
        }
        // c must be square on the last two dims and consistent with a: a is [..., m, k], c is [..., m, m].
        const int64_t mFromA = shapeA->GetDim(dimA - 2);
        const int64_t mFromC = shapeC->GetDim(dimC - 2);
        const int64_t nFromC = shapeC->GetDim(dimC - 1);
        if (mFromC != mFromA || nFromC != mFromA) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "a, c",
                Ops::NN::FormatString("%s, %s", Ops::Base::ToString(*shapeA).c_str(),
                                      Ops::Base::ToString(*shapeC).c_str())
                    .c_str(),
                "a must be [..., m, k] and c must be the square matrix [..., m, m]");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i + 2 < dimA; ++i) {
            if (shapeA->GetDim(i) != shapeC->GetDim(i)) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "a, c",
                    Ops::NN::FormatString("%s, %s", Ops::Base::ToString(*shapeA).c_str(),
                                          Ops::Base::ToString(*shapeC).c_str())
                        .c_str(),
                    "the batch-axis of a and c must be the same, in-place update does not support broadcast");
                return ge::GRAPH_FAILED;
            }
        }
    }

    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *shapeC;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GemmSyrk(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    context->SetOutputDataType(0, context->GetInputDataType(C_INDEX));
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(GemmSyrk)
    .InferShape(InferShape4GemmSyrk)
    .InferDataType(InferDataType4GemmSyrk);
}
