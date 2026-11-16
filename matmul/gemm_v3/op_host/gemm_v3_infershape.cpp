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
 * \file gemm_v3_infershape.cpp
 * \brief
 */
#include <string>

#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

#include "error_util.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
using namespace gert;
namespace {
constexpr size_t INPUT_A_IDX = 0;
constexpr size_t INPUT_B_IDX = 1;
constexpr size_t INPUT_C_IDX = 2;
constexpr size_t OUTPUT_IDX = 0;
constexpr size_t MIN_RANK = 2;
constexpr size_t MAX_RANK = 3;

ge::graphStatus InferShapeForGemmV3(InferShapeContext* context)
{
    auto opName = context->GetNodeName();
    auto shapeA = context->GetInputShape(INPUT_A_IDX);
    auto shapeB = context->GetInputShape(INPUT_B_IDX);
    auto shapeC = context->GetOptionalInputShape(INPUT_C_IDX);
    auto shapeOut = context->GetOutputShape(OUTPUT_IDX);
    auto attrs = context->GetAttrs();
    // Only the accumulate scenario is supported; shape_c must not be empty.
    OP_CHECK_IF(shapeA == nullptr || shapeB == nullptr || shapeC == nullptr || shapeOut == nullptr || attrs == nullptr,
                CUBE_INNER_ERR_REPORT(opName, "input or output or attrs is null"), return ge::GRAPH_FAILED);

    const float* alpha = attrs->GetAttrPointer<float>(0);
    const float* beta = attrs->GetAttrPointer<float>(1);
    OP_CHECK_IF(alpha == nullptr || beta == nullptr, CUBE_INNER_ERR_REPORT(opName, "attribute is null"),
                return ge::GRAPH_FAILED);
    const bool* transA = attrs->GetAttrPointer<bool>(2);
    const bool* transB = attrs->GetAttrPointer<bool>(3);
    const bool* enableHf32 = attrs->GetAttrPointer<bool>(4);
    OP_CHECK_IF(transA == nullptr || transB == nullptr || enableHf32 == nullptr,
                CUBE_INNER_ERR_REPORT(opName, "attribute is null"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(),
            "a_shape: %s, b_shape: %s, c_shape: %s, transpose_a: %d, transpose_b: %d, enable_hf32: %d",
            Shape2String(*shapeA).c_str(), Shape2String(*shapeB).c_str(), Shape2String(*shapeC).c_str(), *transA,
            *transB, *enableHf32);
    const size_t rankA = shapeA->GetDimNum();
    const size_t rankB = shapeB->GetDimNum();
    const size_t rankC = shapeC->GetDimNum();
    OP_CHECK_IF(rankA != MIN_RANK && rankA != MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName, "a", std::to_string(rankA).c_str(),
                    Ops::NN::FormatString("The shape dim of %s must be %s", "a", "2 or 3").c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rankB != rankA,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    opName, "a, b", Ops::NN::FormatString("[%zu, %zu]", rankA, rankB).c_str(),
                    Ops::NN::FormatString("The shape dims of %s must be equal", "a, b").c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rankC == 0 || rankC > rankA,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName, "c", std::to_string(rankC).c_str(),
                    Ops::NN::FormatString("The shape dim of %s must be within (0, output rank]", "c").c_str()),
                return ge::GRAPH_FAILED);

    size_t idxM = static_cast<size_t>(*transA);
    size_t idxKA = idxM == 0UL ? 1UL : 0UL;
    size_t idxKB = static_cast<size_t>(*transB);
    size_t idxN = idxKB == 0UL ? 1UL : 0UL;
    if (shapeA->GetDimNum() == MAX_RANK) { // baddbmm
        idxM++;
        idxKA++;
        idxKB++;
        idxN++;
    }
    // Check that the K axes of a and b are equal.
    OP_CHECK_IF(
        shapeA->GetDim(idxKA) != shapeB->GetDim(idxKB),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "a, b",
            Ops::NN::FormatString("%s, %s", Shape2String(*shapeA).c_str(), Shape2String(*shapeB).c_str()).c_str(),
            Ops::NN::FormatString("The K-axis of %s must be equal", "a, b").c_str()),
        return ge::GRAPH_FAILED);
    uint32_t outputDimNum = rankA;
    shapeOut->SetDimNum(outputDimNum);
    if (outputDimNum == MIN_RANK) { // gemmv3 or addmm
        shapeOut->SetDim(0, shapeA->GetDim(idxM));
        shapeOut->SetDim(1, shapeB->GetDim(idxN));
    } else if (outputDimNum == MAX_RANK) { // baddbmm
        const int64_t batchA = shapeA->GetDim(0);
        const int64_t batchB = shapeB->GetDim(0);
        // Broadcast check on the batch dim; both non-1 and unequal is invalid,
        // otherwise the kernel would read out of bounds when numBatch == 1.
        OP_CHECK_IF(
            batchA != batchB && batchA != 1 && batchB != 1,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "a, b",
                Ops::NN::FormatString("%s, %s", Shape2String(*shapeA).c_str(), Shape2String(*shapeB).c_str()).c_str(),
                Ops::NN::FormatString("The batch dims of %s cannot broadcast", "a, b").c_str()),
            return ge::GRAPH_FAILED);
        shapeOut->SetDim(0, std::max(batchA, batchB));
        shapeOut->SetDim(1, shapeA->GetDim(idxM));
        shapeOut->SetDim(2, shapeB->GetDim(idxN));
    }
    const size_t outAxisOffset = outputDimNum - rankC;
    for (size_t cAxis = 0; cAxis < rankC; ++cAxis) {
        const int64_t cDim = shapeC->GetDim(cAxis);
        const int64_t outDim = shapeOut->GetDim(outAxisOffset + cAxis);
        OP_CHECK_IF(
            cDim != 1 && cDim != outDim,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "c, output",
                Ops::NN::FormatString("%s, %s", Shape2String(*shapeC).c_str(), Shape2String(*shapeOut).c_str()).c_str(),
                Ops::NN::FormatString("The dim of %s must be broadcastable to the output dim", "c").c_str()),
            return ge::GRAPH_FAILED);
    }

    OP_LOGI(opName, "End infershape for GemmV3.");
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(GemmV3).InferShape(InferShapeForGemmV3);
}
