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
 * \file lstm_grad_infershape.cpp
 * \brief LstmGrad InferShape / InferDataType.
 *
 * Every output mirrors the shape of the input it differentiates, so the shapes are COPIED from those
 * inputs rather than recomputed from T / B / I / H. Recomputing would let the same number arrive from
 * two directions, and one of them could be wrong without contradicting the other.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t IDX_IN_X = 0;
constexpr size_t IDX_IN_W = 1;
constexpr size_t IDX_IN_B = 2;
constexpr size_t IDX_IN_INIT_H = 3;
constexpr size_t IDX_IN_INIT_C = 4;

constexpr size_t OUT_COUNT = 5;

/* output index -> the input whose shape it mirrors:
 *   0 dw      <- w        [I+H, 4H]
 *   1 db      <- b        [4H]
 *   2 dx      <- x        [T, B, I]
 *   3 dh_prev <- init_h   [B, H]
 *   4 dc_prev <- init_c   [B, H]  */
constexpr size_t MIRROR[OUT_COUNT] = {IDX_IN_W, IDX_IN_B, IDX_IN_X, IDX_IN_INIT_H, IDX_IN_INIT_C};
} // namespace

static ge::graphStatus InferShapeLstmGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLstmGrad");

    for (size_t k = 0; k < OUT_COUNT; ++k) {
        const gert::Shape* inShape = context->GetInputShape(MIRROR[k]);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        gert::Shape* outShape = context->GetOutputShape(k);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *inShape;
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLstmGrad");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLstmGrad(gert::InferDataTypeContext* context)
{
    const ge::DataType dtype = context->GetInputDataType(IDX_IN_X);
    for (size_t k = 0; k < OUT_COUNT; ++k) {
        context->SetOutputDataType(k, dtype);
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LstmGrad).InferShape(InferShapeLstmGrad).InferDataType(InferDataTypeLstmGrad);

} // namespace ops
