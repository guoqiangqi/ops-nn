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
 * \file mlp_chunk_output_layer_matmul_bwd_dw_add_infershape.cpp
 * \brief MlpChunkOutputLayerMatmulBwdDWAdd shape/dtype 推导：D = [chunk, M, N]
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t DWADD_IN_A = 0;
static constexpr size_t DWADD_IN_B = 1;
static constexpr size_t DWADD_OUT_D = 0;
static constexpr size_t DWADD_ATTR_TRANS_A = 0;
static constexpr size_t DWADD_ATTR_TRANS_B = 1;

static ge::graphStatus InferShape4MlpChunkOutputLayerMatmulBwdDWAdd(gert::InferShapeContext* context)
{
    const gert::Shape* aShape = context->GetInputShape(DWADD_IN_A);
    const gert::Shape* bShape = context->GetInputShape(DWADD_IN_B);
    gert::Shape* dShape = context->GetOutputShape(DWADD_OUT_D);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, dShape);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* transAPtr = attrs->GetAttrPointer<bool>(DWADD_ATTR_TRANS_A);
    const bool* transBPtr = attrs->GetAttrPointer<bool>(DWADD_ATTR_TRANS_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, transAPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transBPtr);
    const bool transA = *transAPtr;
    const bool transB = *transBPtr;

    const int64_t chunk = aShape->GetDim(0);
    const int64_t m = transA ? aShape->GetDim(2) : aShape->GetDim(1);
    const int64_t n = transB ? bShape->GetDim(0) : bShape->GetDim(1);
    *dShape = gert::Shape({chunk, m, n});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpChunkOutputLayerMatmulBwdDWAdd(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(DWADD_OUT_D, context->GetInputDataType(DWADD_IN_A));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpChunkOutputLayerMatmulBwdDWAdd)
    .InferShape(InferShape4MlpChunkOutputLayerMatmulBwdDWAdd)
    .InferDataType(InferDataType4MlpChunkOutputLayerMatmulBwdDWAdd);
} // namespace ops
