/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQ InferShape（design/InferShapeDtype.md 契约）
// 四路输出 shape 恒等 x.shape（未知维原样继承）；静态 shape 下校验 clamp_min/clamp_max size=1，
// 动态 shape（含 -1/-2）跳过该校验；x 为未知 rank 时四路输出同为未知 rank。
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;
constexpr size_t kInputClampMin = 1;
constexpr size_t kInputClampMax = 2;
constexpr size_t kOutputNum = 4;

bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0U) == ge::UNKNOWN_DIM_NUM;
}

void SetUnknownRank(gert::Shape& shape)
{
    shape.SetDimNum(1U);
    shape.SetDim(0U, ge::UNKNOWN_DIM_NUM);
}

bool IsDynamicShape(const gert::Shape& shape)
{
    for (size_t d = 0; d < shape.GetDimNum(); d++) {
        const int64_t dim = shape.GetDim(d);
        if (dim == ge::UNKNOWN_DIM || dim == ge::UNKNOWN_DIM_NUM) {
            return true;
        }
    }
    return false;
}

int64_t GetShapeSize(const gert::Shape& shape)
{
    int64_t size = 1;
    for (size_t d = 0; d < shape.GetDimNum(); d++) {
        const int64_t dim = shape.GetDim(d);
        if (dim < 0) {
            return -1;
        }
        size *= dim;
    }
    return size;
}
} // namespace

static ge::graphStatus InferShapeActsUlq(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(kInputX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    if (IsUnknownRank(*xShape)) {
        for (size_t i = 0; i < kOutputNum; i++) {
            gert::Shape* outputShape = context->GetOutputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
            SetUnknownRank(*outputShape);
        }
        OP_LOGI(context->GetNodeName(), "ActsULQ: input x is unknown rank, outputs set to unknown rank.");
        return ge::GRAPH_SUCCESS;
    }

    const bool xDynamic = IsDynamicShape(*xShape);
    const gert::Shape* clampShapes[2] = {context->GetInputShape(kInputClampMin),
                                         context->GetInputShape(kInputClampMax)};
    const char* clampNames[2] = {"clamp_min", "clamp_max"};
    for (size_t i = 0; i < 2; i++) {
        OP_CHECK_NULL_WITH_CONTEXT(context, clampShapes[i]);
        // 动态 shape 口径跳过 clamp 标量 size 校验（design/InferShapeDtype.md）
        if (xDynamic || IsDynamicShape(*clampShapes[i])) {
            continue;
        }
        OP_CHECK_IF(GetShapeSize(*clampShapes[i]) != 1, OP_LOGE(context, "The size of %s must be 1!", clampNames[i]),
                    return ge::GRAPH_FAILED);
    }

    for (size_t i = 0; i < kOutputNum; i++) {
        gert::Shape* outputShape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
        *outputShape = *xShape; // 恒等推导：四路输出 shape = x.shape（未知维原样继承）
    }
    OP_LOGI(context->GetNodeName(), "ActsULQ output shape: rank=%zu.", static_cast<size_t>(xShape->GetDimNum()));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ActsUlq).InferShape(InferShapeActsUlq);

} // namespace ops
