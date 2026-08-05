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
 * \file l2norm_gated_proto.cpp
 * \brief InferShape / InferDataType: output y has the same shape and dtype as input x.
 */
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace gert;
namespace ops {

const size_t X_INDEX = 0;
const size_t OUTPUT_Y_IDX = 0;

static ge::graphStatus InferShapeL2normGated(InferShapeContext *context)
{
    if (context == nullptr) {
        OP_LOGE("L2normGated", "inference context is null");
        return ge::GRAPH_FAILED;
    }
    auto opName = context->GetNodeName();
    auto shapeX = context->GetInputShape(X_INDEX);
    auto shapeY = context->GetOutputShape(OUTPUT_Y_IDX);
    if (shapeX == nullptr || shapeY == nullptr) {
        OP_LOGE(opName, "[InferShape] shape is null");
        return ge::GRAPH_FAILED;
    }
    // y has the same shape as x
    size_t dimNum = shapeX->GetDimNum();
    shapeY->SetDimNum(dimNum);
    for (size_t i = 0; i < dimNum; ++i) {
        shapeY->SetDim(i, shapeX->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeL2normGated(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        OP_LOGE("L2normGated", "inference context is null");
        return ge::GRAPH_FAILED;
    }
    // y follows x's dtype
    context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(X_INDEX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L2normGated)
    .InferShape(InferShapeL2normGated)
    .InferDataType(InferDataTypeL2normGated);
}  // namespace ops
