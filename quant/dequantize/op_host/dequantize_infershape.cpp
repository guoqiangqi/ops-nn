/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "base/err_msg.h"
#include "util/shape_util.h"
#include <algorithm>

using namespace ge;

namespace ops {

static constexpr int64_t UNKNOWN_RANK_DIM_VALUE = -2LL;

static const char* GetNodeNameSafe(gert::InferShapeContext* context)
{
    return (context == nullptr || context->GetNodeName() == nullptr) ? "Dequantize" : context->GetNodeName();
}

static inline bool IsUnknownRank(const gert::Shape* shape)
{
    return shape->GetDimNum() == 1 && shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE;
}

static bool BroadcastCompatible(const gert::Shape& a, const gert::Shape& b)
{
    int64_t ra = a.GetDimNum();
    int64_t rb = b.GetDimNum();
    int64_t maxR = std::max(ra, rb);
    for (int64_t d = 0; d < maxR; d++) {
        int64_t dimA = (d < (maxR - ra)) ? 1 : a.GetDim(d - (maxR - ra));
        int64_t dimB = (d < (maxR - rb)) ? 1 : b.GetDim(d - (maxR - rb));
        if (dimA == -1 || dimB == -1)
            continue;
        if (dimA != dimB && dimA != 1 && dimB != 1)
            return false;
    }
    return true;
}

static ge::graphStatus InferShape4Dequantize(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_IF(x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetNodeNameSafe(context), "x"), return ge::GRAPH_FAILED);
    const gert::Shape* min_shape = context->GetInputShape(1);
    OP_CHECK_IF(min_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetNodeNameSafe(context), "min_range"),
                return ge::GRAPH_FAILED);
    const gert::Shape* max_shape = context->GetInputShape(2);
    OP_CHECK_IF(max_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetNodeNameSafe(context), "max_range"),
                return ge::GRAPH_FAILED);

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_IF(output_shape == nullptr,
                REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                          (std::vector<const char*>{
                                              GetNodeNameSafe(context),
                                              "GetOutputShape(0) is null; InferShape cannot continue"})),
                return ge::GRAPH_FAILED);

    *output_shape = *x_shape;

    // Unknown rank (-2) only exists at compile time: pass through x shape and skip broadcast checks.
    const bool xUnknownRank = IsUnknownRank(x_shape);
    const bool minUnknownRank = IsUnknownRank(min_shape);
    const bool maxUnknownRank = IsUnknownRank(max_shape);
    if (xUnknownRank || minUnknownRank || maxUnknownRank) {
        OP_LOGI(context->GetNodeName(),
                "Dequantize: unknown rank inputs: x=%d, min_range=%d, max_range=%d, skip broadcast check.",
                static_cast<int>(xUnknownRank), static_cast<int>(minUnknownRank), static_cast<int>(maxUnknownRank));
        OP_LOGI(context->GetNodeName(), "Dequantize output shape: %s.", Ops::Base::ToString(*output_shape).c_str());
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(!BroadcastCompatible(*x_shape, *min_shape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(GetNodeNameSafe(context), "x, min_range",
                                                       (Ops::Base::ToString(*x_shape) + ", " +
                                                        Ops::Base::ToString(*min_shape))
                                                           .c_str(),
                                                       "the shapes of x and min_range must be broadcast compatible"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!BroadcastCompatible(*x_shape, *max_shape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(GetNodeNameSafe(context), "x, max_range",
                                                       (Ops::Base::ToString(*x_shape) + ", " +
                                                        Ops::Base::ToString(*max_shape))
                                                           .c_str(),
                                                       "the shapes of x and max_range must be broadcast compatible"),
                return ge::GRAPH_FAILED);

    OP_LOGI(context->GetNodeName(), "Dequantize output shape: %s.", Ops::Base::ToString(*output_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype4Dequantize(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Dequantize).InferShape(InferShape4Dequantize).InferDataType(InferDtype4Dequantize);

} // namespace ops
