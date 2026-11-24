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
 * \file hadamard_dynamic_quant_v3_infershape.cpp
 * \brief HadamardDynamicQuantV3算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "error_util.h"
#include "log/log.h"
#include "util/math_util.h"

namespace ops {

constexpr int64_t X_INDEX = 0;
constexpr int64_t SIGN_H_INDEX = 1;
constexpr int64_t Y_INDEX = 0;
constexpr int64_t SCALE_INDEX = 1;

constexpr int32_t MIN_X_DIM_NUM = 1;
constexpr int32_t MAX_X_DIM_NUM = 7;
constexpr int32_t MIN_SIGN_H_DIM_NUM = 2;
constexpr int32_t MAX_SIGN_H_DIM_NUM = 3;
constexpr int32_t NZ_SIGN_H_DIM_NUM = 5;
constexpr int32_t NZ_INNER_DIM = 16;

constexpr size_t ATTR_INDEX_BLOCK_SIZE = 0;
constexpr size_t ATTR_INDEX_DST_TYPE = 1;
constexpr size_t ATTR_INDEX_IS_SIGN_H_NZ = 2;
constexpr uint32_t OUTPUT_NUM = 2;
constexpr uint32_t INPUT_NUM = 2;

constexpr int64_t DEFAULT_BLOCK_SIZE = 128;
constexpr int64_t MX_BLOCK_SIZE = 64;
constexpr int64_t MX_SCALE_LAST_DIM = 2;

static ge::graphStatus CheckComputeNodeNum(gert::InferShapeContext* context)
{
    if (context->GetComputeNodeInputNum() != INPUT_NUM) {
        OP_LOGE(context, "Input num must be %u, but got %zu", INPUT_NUM, context->GetComputeNodeInputNum());
        return ge::GRAPH_FAILED;
    }

    if (context->GetComputeNodeOutputNum() != OUTPUT_NUM) {
        OP_LOGE(context, "Output num must be %u, but got %zu", OUTPUT_NUM, context->GetComputeNodeOutputNum());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeCheck(gert::InferShapeContext* context)
{
    if (context == nullptr || CheckComputeNodeNum(context) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }

    for (uint32_t i = 0; i < OUTPUT_NUM; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            OP_LOGE(context, "Output shape %u is nullptr", i);
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

static bool IsSignHShapeValid(const gert::Shape* signHShape, int64_t blockSize, int64_t nKRatio, bool isSignHNz)
{
    size_t dimNum = signHShape->GetDimNum();
    if (dimNum == MIN_SIGN_H_DIM_NUM) {
        return signHShape->GetDim(0) == blockSize && signHShape->GetDim(1) == blockSize;
    }
    if (dimNum == MAX_SIGN_H_DIM_NUM) {
        return signHShape->GetDim(0) == nKRatio && signHShape->GetDim(1) == blockSize &&
               signHShape->GetDim(2) == blockSize;
    }
    if (isSignHNz && dimNum == NZ_SIGN_H_DIM_NUM) {
        // NZ 数据: [nKRatio, blockSize / 16, blockSize / 16, 16, 16]
        return signHShape->GetDim(0) == nKRatio && signHShape->GetDim(1) == blockSize / NZ_INNER_DIM &&
               signHShape->GetDim(2) == blockSize / NZ_INNER_DIM && signHShape->GetDim(3) == NZ_INNER_DIM &&
               signHShape->GetDim(4) == NZ_INNER_DIM;
    }
    return false;
}

static ge::graphStatus CheckInputShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    const gert::Shape* signHShape = context->GetInputShape(SIGN_H_INDEX);
    if (xShape == nullptr || signHShape == nullptr) {
        OP_LOGE(context, "Input shape is nullptr");
        return ge::GRAPH_FAILED;
    }

    size_t xDimNum = xShape->GetDimNum();
    if (xDimNum < MIN_X_DIM_NUM || xDimNum > MAX_X_DIM_NUM) {
        OP_LOGE(context, "x shape dimension must be in [%d, %d], but got %zu", MIN_X_DIM_NUM, MAX_X_DIM_NUM, xDimNum);
        return ge::GRAPH_FAILED;
    }

    int64_t blockSize = DEFAULT_BLOCK_SIZE;
    bool isSignHNz = true;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pBlockSize = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_BLOCK_SIZE);
        blockSize = (pBlockSize != nullptr) ? *pBlockSize : DEFAULT_BLOCK_SIZE;
        const bool* pIsSignHNz = attrs->GetAttrPointer<bool>(ATTR_INDEX_IS_SIGN_H_NZ);
        isSignHNz = (pIsSignHNz != nullptr) ? *pIsSignHNz : true;
    }
    if (blockSize <= 0) {
        OP_LOGE(context, "block_size must be positive, but got %ld", blockSize);
        return ge::GRAPH_FAILED;
    }

    int64_t xN = xShape->GetDim(xDimNum - 1);
    if (xN % blockSize != 0) {
        OP_LOGE(context, "x last dimension (%ld) must be divisible by block_size (%ld)", xN, blockSize);
        return ge::GRAPH_FAILED;
    }

    if (!IsSignHShapeValid(signHShape, blockSize, xN / blockSize, isSignHNz)) {
        OP_LOGE(context, "sign_h shape is invalid, block_size is %ld, nKRatio is %ld, is_sign_h_nz is %d", blockSize,
                xN / blockSize, static_cast<int32_t>(isSignHNz));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeMx(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    gert::Shape* yShape = context->GetOutputShape(Y_INDEX);
    gert::Shape* scaleShape = context->GetOutputShape(SCALE_INDEX);

    size_t xDimNum = xShape->GetDimNum();
    int64_t xN = xShape->GetDim(xDimNum - 1);

    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; ++i) {
        yShape->SetDim(i, xShape->GetDim(i));
    }

    scaleShape->SetDimNum(xDimNum + 1);
    for (size_t i = 0; i < xDimNum - 1; ++i) {
        scaleShape->SetDim(i, xShape->GetDim(i));
    }
    scaleShape->SetDim(xDimNum - 1, Ops::Base::CeilDiv(xN, MX_BLOCK_SIZE));
    scaleShape->SetDim(xDimNum, MX_SCALE_LAST_DIM);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HadamardDynamicQuantV3InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape HadamardDynamicQuantV3");
    if (InferShapeCheck(context) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }

    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pDstDtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DST_TYPE);
        if (pDstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*pDstDtype);
        }
    }

    if (yDtype != ge::DT_FLOAT4_E2M1 && yDtype != ge::DT_FLOAT8_E4M3FN) {
        OP_LOGE(context, "dst_type must be float4_e2m1 or float8_e4m3fn, but got %d", static_cast<int32_t>(yDtype));
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckInputShape(context) == ge::GRAPH_FAILED, OP_LOGE(context, "Invalid input shape for mxfp8"),
                return ge::GRAPH_FAILED);
    return InferShapeMx(context);
}

static ge::graphStatus HadamardDynamicQuantV3InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "HadamardDynamicQuantV3InferDataType begin");

    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pDstDtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DST_TYPE);
        if (pDstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*pDstDtype);
        }
    }
    if (yDtype != ge::DT_FLOAT4_E2M1 && yDtype != ge::DT_FLOAT8_E4M3FN) {
        OP_LOGE(context, "dst_type must be float4_e2m1 or float8_e4m3fn");
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(Y_INDEX, yDtype);
    context->SetOutputDataType(SCALE_INDEX, ge::DT_FLOAT8_E8M0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HadamardDynamicQuantV3)
    .InferShape(HadamardDynamicQuantV3InferShape)
    .InferDataType(HadamardDynamicQuantV3InferDataType);

} // namespace ops
