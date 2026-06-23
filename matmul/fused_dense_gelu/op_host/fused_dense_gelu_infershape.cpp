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
 * \file fused_dense_gelu_infershape.cpp
 * \brief
 */
#include <cstring>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

using namespace gert;

namespace {
const size_t kMatMulX1Idx = 0;
const size_t kMatMulX2Idx = 1;
const size_t kMatMulX3Idx = 2;
const size_t kMatmulV2BiasShapeSize = 1;
const size_t kMatmulV2MinShapeSize = 2;
const size_t kFusedDenseGeluX3Idx = 3;
const size_t kOutputIdx = 0;

struct MatMulAxisIdx {
    int idxM;
    int idxKA;
    int idxKB;
    int idxN;
};

bool IsValidFusedOpType(const char* fusedOpType)
{
    return std::strcmp(fusedOpType, "") == 0 || std::strcmp(fusedOpType, "add") == 0 ||
           std::strcmp(fusedOpType, "mul") == 0 || std::strcmp(fusedOpType, "gelu_erf") == 0 ||
           std::strcmp(fusedOpType, "gelu_tanh") == 0 || std::strcmp(fusedOpType, "relu") == 0;
}

bool NeedX3Input(const char* fusedOpType)
{
    return std::strcmp(fusedOpType, "add") == 0 || std::strcmp(fusedOpType, "mul") == 0;
}

bool ForbidX3Input(const char* fusedOpType)
{
    return std::strcmp(fusedOpType, "") == 0 || std::strcmp(fusedOpType, "gelu_tanh") == 0 ||
           std::strcmp(fusedOpType, "gelu_erf") == 0 || std::strcmp(fusedOpType, "relu") == 0;
}

template <typename ShapeType>
ge::graphStatus CheckFusedOpTypeAndX3(const char* opName, const char* fusedOpType, const ShapeType* shapeC)
{
    OP_CHECK_IF(
        !IsValidFusedOpType(fusedOpType),
        CUBE_INNER_ERR_REPORT(opName, "fusedOpType must be in the type of /add/mul/gelu_erf/gelu_tanh/relu"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        NeedX3Input(fusedOpType) && (shapeC == nullptr || shapeC->GetDimNum() == 0),
        CUBE_INNER_ERR_REPORT(opName, "shape c must have some data when fused_op_type is add or mul "),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        ForbidX3Input(fusedOpType) && shapeC != nullptr && shapeC->GetDimNum() != 0,
        CUBE_INNER_ERR_REPORT(opName, "shape c must have no data when fused_op_type is '', gelu_tanh, gelu_erf or relu"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

template <typename ShapeType>
ge::graphStatus CheckInputDimNum(const char* opName, const ShapeType* shapeA, const ShapeType* shapeB)
{
    OP_CHECK_IF(
        shapeA->GetDimNum() != kMatmulV2MinShapeSize || shapeB->GetDimNum() != kMatmulV2MinShapeSize,
        CUBE_INNER_ERR_REPORT(opName, "input dim num[%zu] [%zu] is not 2!", shapeA->GetDimNum(), shapeB->GetDimNum()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

MatMulAxisIdx GetMatMulAxisIdx(bool transA, bool transB)
{
    return {transA ? 1 : 0, transA ? 0 : 1, transB ? 1 : 0, transB ? 0 : 1};
}

template <typename ShapeType>
ge::graphStatus CheckMatMulKDim(const char* opName, const ShapeType* shapeA, const ShapeType* shapeB,
    const MatMulAxisIdx& axisIdx)
{
    OP_CHECK_IF(
        shapeA->GetDim(axisIdx.idxKA) != shapeB->GetDim(axisIdx.idxKB),
        CUBE_INNER_ERR_REPORT(
            opName, "The k-axis of a(%ld) and b(%ld) tensors must be the same", shapeA->GetDim(axisIdx.idxKA),
            shapeB->GetDim(axisIdx.idxKB)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

template <typename ShapeType>
ge::graphStatus CheckBiasShape(const char* opName, const ShapeType* shapeB, const ShapeType* shapeBias,
    const MatMulAxisIdx& axisIdx)
{
    if (shapeBias == nullptr || shapeBias->GetDimNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        shapeBias->GetDimNum() != kMatmulV2BiasShapeSize,
        CUBE_INNER_ERR_REPORT(opName, "input dim num[%zu] of bias is not 1!", shapeBias->GetDimNum()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        shapeB->GetDim(axisIdx.idxN) != shapeBias->GetDim(0),
        CUBE_INNER_ERR_REPORT(
            opName, "The n(%ld) tensors must be the same bias(%ld,)", shapeB->GetDim(axisIdx.idxN),
            shapeBias->GetDim(0)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

template <typename ShapeType>
ge::graphStatus CheckX3Shape(const char* opName, const ShapeType* shapeA, const ShapeType* shapeB,
    const ShapeType* shapeC, const MatMulAxisIdx& axisIdx)
{
    if (shapeC == nullptr || shapeC->GetDimNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        shapeC->GetDimNum() != kMatmulV2MinShapeSize,
        CUBE_INNER_ERR_REPORT(opName, "input dim num[%zu] is not 2!", shapeC->GetDimNum()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        shapeA->GetDim(axisIdx.idxM) != shapeC->GetDim(0) || shapeB->GetDim(axisIdx.idxN) != shapeC->GetDim(1),
        CUBE_INNER_ERR_REPORT(
            opName, "The m(%ld), n(%ld) tensors must be the same c(%ld, %ld)", shapeA->GetDim(axisIdx.idxM),
            shapeB->GetDim(axisIdx.idxN), shapeC->GetDim(0), shapeC->GetDim(1)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

template <typename ShapeType>
void SetOutputShape(ShapeType* shapeOut, int64_t dimM, int64_t dimN)
{
    shapeOut->SetDimNum(kMatmulV2MinShapeSize);
    shapeOut->SetDim(0, dimM);
    shapeOut->SetDim(1, dimN);
}


template <typename ShapeType>
ge::graphStatus CheckFusedDenseGeluShapeRules(const char* opName, const char* fusedOpType,
    const ShapeType* shapeA, const ShapeType* shapeB, const ShapeType* shapeBias, const ShapeType* shapeC,
    const MatMulAxisIdx& axisIdx)
{
    if (CheckFusedOpTypeAndX3(opName, fusedOpType, shapeC) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckInputDimNum(opName, shapeA, shapeB) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckMatMulKDim(opName, shapeA, shapeB, axisIdx) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckBiasShape(opName, shapeB, shapeBias, axisIdx) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckX3Shape(opName, shapeA, shapeB, shapeC, axisIdx) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeForFusedDenseGelu(InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("FusedDenseGelu", "context is null"), return ge::GRAPH_FAILED);
    auto opName = context->GetNodeName();
    auto shapeA = context->GetInputShape(kMatMulX1Idx);
    auto shapeB = context->GetInputShape(kMatMulX2Idx);
    auto shapeBias = context->GetOptionalInputShape(kMatMulX3Idx);
    auto shapeC = context->GetOptionalInputShape(kFusedDenseGeluX3Idx);
    auto shapeOut = context->GetOutputShape(kOutputIdx);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        shapeA == nullptr || shapeB == nullptr || shapeOut == nullptr || attrs == nullptr,
        CUBE_INNER_ERR_REPORT(opName, "shape or attrs is null"), return ge::GRAPH_FAILED);

    const bool* transA = attrs->GetAttrPointer<bool>(kMatMulX1Idx);
    const bool* transB = attrs->GetAttrPointer<bool>(kMatMulX2Idx);
    const char* fusedOpType = attrs->GetAttrPointer<char>(kFusedDenseGeluX3Idx);
    OP_CHECK_IF(
        transA == nullptr || transB == nullptr || fusedOpType == nullptr,
        CUBE_INNER_ERR_REPORT(opName, "attribute is null"), return ge::GRAPH_FAILED);

    OP_LOGD(opName, "a_shape: %s, b_shape: %s, transpose_a: %d, transpose_b: %d",
        Shape2String(*shapeA).c_str(), Shape2String(*shapeB).c_str(), *transA, *transB);
    const auto axisIdx = GetMatMulAxisIdx(*transA, *transB);
    if (CheckFusedDenseGeluShapeRules(opName, fusedOpType, shapeA, shapeB, shapeBias, shapeC, axisIdx) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (shapeC != nullptr && shapeC->GetDimNum() != 0) {
        OP_LOGD(opName, "c_shape: %s", Shape2String(*shapeC).c_str());
    }
    SetOutputShape(shapeOut, shapeA->GetDim(axisIdx.idxM), shapeB->GetDim(axisIdx.idxN));

    OP_LOGI(opName, "end infershape.");
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(FusedDenseGelu).InferShape(InferShapeForFusedDenseGelu);
} // namespace Ops::NN::MatMul
