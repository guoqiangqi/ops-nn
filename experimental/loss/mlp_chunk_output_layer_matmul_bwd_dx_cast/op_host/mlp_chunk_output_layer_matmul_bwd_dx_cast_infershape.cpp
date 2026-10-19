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
 * \file mlp_chunk_output_layer_matmul_bwd_dx_cast_infershape.cpp
 * \brief MlpChunkOutputLayerMatmulBwdDXCast shape/dtype 推导：C = [M, N]，输出 fp32
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t DXCAST_IN_A = 0;
static constexpr size_t DXCAST_IN_B = 1;
static constexpr size_t DXCAST_OUT_C = 0;
static constexpr size_t DXCAST_ATTR_TRANS_A = 0;
static constexpr size_t DXCAST_ATTR_TRANS_B = 1;

static ge::graphStatus InferShape4MlpChunkOutputLayerMatmulBwdDXCast(gert::InferShapeContext* context)
{
    const gert::Shape* aShape = context->GetInputShape(DXCAST_IN_A);
    const gert::Shape* bShape = context->GetInputShape(DXCAST_IN_B);
    gert::Shape* cShape = context->GetOutputShape(DXCAST_OUT_C);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cShape);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* transAPtr = attrs->GetAttrPointer<bool>(DXCAST_ATTR_TRANS_A);
    const bool* transBPtr = attrs->GetAttrPointer<bool>(DXCAST_ATTR_TRANS_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, transAPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transBPtr);
    const bool transA = *transAPtr;
    const bool transB = *transBPtr;

    const int64_t m = transA ? aShape->GetDim(2) : aShape->GetDim(1);
    const int64_t n = transB ? bShape->GetDim(1) : bShape->GetDim(2);
    *cShape = gert::Shape({m, n});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpChunkOutputLayerMatmulBwdDXCast(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(DXCAST_OUT_C, context->GetInputDataType(DXCAST_IN_A));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpChunkOutputLayerMatmulBwdDXCast)
    .InferShape(InferShape4MlpChunkOutputLayerMatmulBwdDXCast)
    .InferDataType(InferDataType4MlpChunkOutputLayerMatmulBwdDXCast);
} // namespace ops
