/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

namespace {

constexpr size_t IDX_MODE = 0;
constexpr size_t IDX_GLOBAL_POOLING = 1;
constexpr size_t IDX_WINDOW_H = 2;
constexpr size_t IDX_WINDOW_W = 3;
constexpr size_t IDX_STRIDE_H = 4;
constexpr size_t IDX_STRIDE_W = 5;
constexpr size_t IDX_PAD_LEFT = 6;
constexpr size_t IDX_PAD_RIGHT = 7;
constexpr size_t IDX_PAD_TOP = 8;
constexpr size_t IDX_PAD_BOTTOM = 9;
constexpr size_t IDX_CEIL_MODE = 10;

static int64_t GetIntAttr(const gert::RuntimeAttrs* attrs, size_t idx, int64_t defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const int64_t* value = attrs->GetInt(idx);
    return (value == nullptr) ? defaultValue : *value;
}

static bool GetBoolAttr(const gert::RuntimeAttrs* attrs, size_t idx, bool defaultValue)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const bool* value = attrs->GetBool(idx);
    return (value == nullptr) ? defaultValue : *value;
}

static int64_t CalcOutDim(int64_t input, int64_t padBefore, int64_t padAfter,
    int64_t window, int64_t stride, bool ceilMode)
{
    if (input <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }
    int64_t numerator = input + padBefore + padAfter - window;
    if (numerator < 0) {
        return 0;
    }
    if (ceilMode) {
        return (numerator + stride - 1) / stride + 1;
    }
    return numerator / stride + 1;
}

}  // namespace

static ge::graphStatus InferShape4Pooling(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr || xShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const bool globalPooling = GetBoolAttr(attrs, IDX_GLOBAL_POOLING, false);
    const int64_t windowH = GetIntAttr(attrs, IDX_WINDOW_H, 3);
    const int64_t windowW = GetIntAttr(attrs, IDX_WINDOW_W, 3);
    const int64_t strideH = GetIntAttr(attrs, IDX_STRIDE_H, 2);
    const int64_t strideW = GetIntAttr(attrs, IDX_STRIDE_W, 2);
    const int64_t padLeft = GetIntAttr(attrs, IDX_PAD_LEFT, 0);
    const int64_t padRight = GetIntAttr(attrs, IDX_PAD_RIGHT, 0);
    const int64_t padTop = GetIntAttr(attrs, IDX_PAD_TOP, 0);
    const int64_t padBottom = GetIntAttr(attrs, IDX_PAD_BOTTOM, 0);
    const bool ceilMode = GetBoolAttr(attrs, IDX_CEIL_MODE, false);

    const int64_t batch = xShape->GetDim(0);
    const int64_t height = xShape->GetDim(1);
    const int64_t width = xShape->GetDim(2);
    const int64_t channels = xShape->GetDim(3);

    const int64_t outH = globalPooling ? 1 : CalcOutDim(height, padTop, padBottom, windowH, strideH, ceilMode);
    const int64_t outW = globalPooling ? 1 : CalcOutDim(width, padLeft, padRight, windowW, strideW, ceilMode);

    yShape->SetDimNum(4);
    yShape->SetDim(0, batch);
    yShape->SetDim(1, outH);
    yShape->SetDim(2, outW);
    yShape->SetDim(3, channels);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4Pooling(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Pooling).InferShape(InferShape4Pooling).InferDataType(InferDataType4Pooling);

}  // namespace ops
