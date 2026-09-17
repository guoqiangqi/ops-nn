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
#include <cstring>
#include <string>

#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "runtime/infer_datatype_context.h"

namespace {
constexpr uint32_t A_INDEX = 0;
constexpr uint32_t C_INDEX = 1;
constexpr uint32_t TRANSPOSE_X_ATTR_INDEX = 2;
constexpr uint32_t FILL_MODE_ATTR_INDEX = 3;
constexpr size_t GEMM_SYRK_MIN_SHAPE_SIZE = 2;
constexpr size_t GEMM_SYRK_MAX_SHAPE_SIZE = 6;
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

    // fill_mode is declared as "full"/"up"/"low" in the prototype; only the
    // complete-symmetric-matrix "full" mode is implemented (the output shape
    // is the full [..., m, m] regardless, so the shape logic itself is
    // mode-independent).
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* fillMode = attrs->GetAttrPointer<char>(FILL_MODE_ATTR_INDEX);
    if (fillMode != nullptr && strcmp(fillMode, "full") != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "fill_mode", fillMode,
                                               "fill_mode only supports \"full\" currently, \"up\"/\"low\" are "
                                               "not implemented");
        return ge::GRAPH_FAILED;
    }

    auto shapeA = context->GetInputShape(A_INDEX);
    auto shapeC = context->GetInputShape(C_INDEX);
    const size_t dimA = shapeA->GetDimNum();
    const size_t dimC = shapeC->GetDimNum();
    const bool anyUnknownRank = Ops::NN::CheckIsUnknownDimNum(*shapeA) || Ops::NN::CheckIsUnknownDimNum(*shapeC);
    if (!anyUnknownRank) {
        if (dimA != dimC || dimA < GEMM_SYRK_MIN_SHAPE_SIZE || dimA > GEMM_SYRK_MAX_SHAPE_SIZE) {
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                opName, "a, c", Ops::NN::FormatString("%zuD, %zuD", dimA, dimC).c_str(),
                "the shape dims of a and c must be the same and within the range [2, 6]");
            return ge::GRAPH_FAILED;
        }
        // transpose_x selects a's storage: false keeps [..., m, k] (m is the
        // second-to-last axis); true binds the transposed [..., k, m] (m is
        // the last axis). Validate the attr-selected axis precisely -- the
        // tiling facade re-validates, but the infer-shape stage must not
        // accept the wrong interpretation.
        const auto* transposeX = attrs->GetAttrPointer<bool>(TRANSPOSE_X_ATTR_INDEX);
        const bool isTrans = (transposeX != nullptr) && *transposeX;
        const int64_t mFromC = shapeC->GetDim(dimC - GEMM_SYRK_MIN_SHAPE_SIZE);
        const int64_t nFromC = shapeC->GetDim(dimC - 1);
        const int64_t aDimM = isTrans ? shapeA->GetDim(dimA - 1) : shapeA->GetDim(dimA - GEMM_SYRK_MIN_SHAPE_SIZE);
        if (mFromC != nFromC || aDimM != mFromC) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "a, c",
                Ops::NN::FormatString("%s, %s", Ops::Base::ToString(*shapeA).c_str(),
                                      Ops::Base::ToString(*shapeC).c_str())
                    .c_str(),
                isTrans ? "c must be the square matrix [..., m, m] and a must be the transposed [..., k, m] "
                          "storage (transpose_x=true, m is a's last axis) with a matching m"
                        : "c must be the square matrix [..., m, m] and a must be [..., m, k] (transpose_x=false, "
                          "m is a's second-to-last axis) with a matching m");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i + GEMM_SYRK_MIN_SHAPE_SIZE < dimA; ++i) {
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
IMPL_OP_INFERSHAPE(GemmSyrk).InferShape(InferShape4GemmSyrk).InferDataType(InferDataType4GemmSyrk);
}
