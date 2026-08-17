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
 * \file apply_came_part3_infershape.cpp
 * \brief ApplyCamePart3 shape and dtype inference.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "runtime/infer_shape_context.h"
#include "util/shape_util.h"

#include <string>

namespace ops {
namespace {
constexpr size_t INPUT_U = 0;
constexpr size_t INPUT_M = 1;
constexpr size_t OUTPUT_M = 0;
constexpr size_t OUTPUT_R = 1;
constexpr size_t OUTPUT_C = 2;
constexpr size_t OUTPUT_RC = 3;

bool CompatibleDim(int64_t lhs, int64_t rhs)
{
    return lhs < 0 || rhs < 0 || lhs == rhs;
}
} // namespace

static ge::graphStatus InferShapeApplyCamePart3(gert::InferShapeContext* context)
{
    auto uShape = context->GetInputShape(INPUT_U);
    OP_CHECK_NULL_WITH_CONTEXT(context, uShape);
    auto mShape = context->GetInputShape(INPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mShape);
    auto mOutShape = context->GetOutputShape(OUTPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    auto rowShape = context->GetOutputShape(OUTPUT_R);
    OP_CHECK_NULL_WITH_CONTEXT(context, rowShape);
    auto colShape = context->GetOutputShape(OUTPUT_C);
    OP_CHECK_NULL_WITH_CONTEXT(context, colShape);
    auto totalShape = context->GetOutputShape(OUTPUT_RC);
    OP_CHECK_NULL_WITH_CONTEXT(context, totalShape);

    if (Ops::Base::IsUnknownRank(*uShape) || Ops::Base::IsUnknownRank(*mShape)) {
        Ops::Base::SetUnknownRank(*mOutShape);
        Ops::Base::SetUnknownRank(*rowShape);
        Ops::Base::SetUnknownRank(*colShape);
        *totalShape = gert::Shape({1});
        return ge::GRAPH_SUCCESS;
    }
    if (uShape->GetDimNum() != 2 || mShape->GetDimNum() != 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "u and m",
                                                 (std::to_string(uShape->GetDimNum()) + " and " +
                                                  std::to_string(mShape->GetDimNum()))
                                                     .c_str(),
                                                 "u and m should both have rank 2");
        return ge::GRAPH_FAILED;
    }
    if (!CompatibleDim(uShape->GetDim(0), mShape->GetDim(0)) ||
        !CompatibleDim(uShape->GetDim(1), mShape->GetDim(1))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "u and m", "different shapes",
                                               "u and m should have the same shape");
        return ge::GRAPH_FAILED;
    }

    *mOutShape = *mShape;
    *rowShape = gert::Shape({uShape->GetDim(0)});
    *colShape = gert::Shape({uShape->GetDim(1)});
    *totalShape = gert::Shape({1});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeApplyCamePart3(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_M, context->GetInputDataType(INPUT_M));
    context->SetOutputDataType(OUTPUT_R, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_C, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_RC, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyCamePart3)
    .InferShape(InferShapeApplyCamePart3)
    .InferDataType(InferDataTypeApplyCamePart3);
} // namespace ops
