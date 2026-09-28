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
 * \file masked_scatter_v2_infershape.cpp
 * \brief MaskedScatterV2 infershape：y 的 shape 与 dtype 均跟随输入 x
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
namespace {
constexpr int64_t IDX_X = 0;
constexpr int64_t IDX_Y = 0;
constexpr const char *OP_NAME = "MaskedScatterV2";
}  // namespace

static graphStatus InferShapeMaskedScatterV2(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "context is null");
        return GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(IDX_X);
    if (xShape == nullptr) {
        OP_LOGE(OP_NAME, "x shape is null");
        return GRAPH_FAILED;
    }
    gert::Shape *yShape = context->GetOutputShape(IDX_Y);
    if (yShape == nullptr) {
        OP_LOGE(OP_NAME, "y shape is null");
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    OP_LOGD(OP_NAME, "MaskedScatterV2 infershape done, dimNum=%d", static_cast<int32_t>(yShape->GetDimNum()));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeMaskedScatterV2(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "context is null");
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(IDX_Y, context->GetInputDataType(IDX_X));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaskedScatterV2).InferShape(InferShapeMaskedScatterV2).InferDataType(InferDataTypeMaskedScatterV2);
}  // namespace ops
