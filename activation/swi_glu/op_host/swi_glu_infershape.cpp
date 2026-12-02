/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swi_glu_infer.cc
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_ATTR_DIM = 0;
constexpr int64_t SPLIT_NUM = 2;

const char* GetInferShapeNodeName(const gert::InferShapeContext* context)
{
    return (context == nullptr || context->GetNodeName() == nullptr) ? "swi_glu" : context->GetNodeName();
}

void ReportInferShapeError(gert::InferShapeContext* context, const std::string& msgReason)
{
    const std::string msgOpName = std::string(GetInferShapeNodeName(context));
    OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
}

bool NormalizeAndCheckSplitDim(int64_t& splitDim, const gert::Shape* xShape, int64_t rawSplitDim)
{
    if (splitDim < 0) {
        splitDim += xShape->GetDimNum();
    }
    if (splitDim < 0 || splitDim >= static_cast<int64_t>(xShape->GetDimNum())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "SwiGlu", "dim", std::to_string(rawSplitDim),
            ("The value of attr [dim] must be in the range [-" + std::to_string(xShape->GetDimNum()) + ", " +
             std::to_string(xShape->GetDimNum() - 1) + "], but got [" + std::to_string(splitDim) + "]."));
        return false;
    }
    return true;
}

bool CheckSplitDivisibility(const gert::Shape* xShape, int64_t splitDim, int64_t& halfSize)
{
    gert::Shape suffix;
    bool hasUnknownDim = false;
    for (size_t i = static_cast<size_t>(splitDim); i < xShape->GetDimNum(); ++i) {
        const auto size = xShape->GetDim(i);
        if (size == 0) {
            halfSize = 0;
            return true;
        }
        hasUnknownDim |= size == ge::UNKNOWN_DIM;
        suffix.AppendDim(size);
    }
    if (hasUnknownDim) {
        halfSize = ge::UNKNOWN_DIM;
        return true;
    }
    const auto suffixSize = suffix.GetShapeSize();
    if (suffixSize < 0 || suffixSize % SPLIT_NUM != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("SwiGlu", "x", Ops::Base::ToString(*xShape),
                                              "The flattened split dimensions must have an even element count");
        return false;
    }
    halfSize = suffixSize / SPLIT_NUM;
    return true;
}
} // namespace

namespace ops {
static ge::graphStatus InferShapeForSwiGlu(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetInferShapeNodeName(context), "x"),
                return ge::GRAPH_FAILED);
    auto y_shape = context->GetOutputShape(GLU_OUT_Y);
    if (y_shape == nullptr) {
        ReportInferShapeError(context,
                              "InferShape framework object y_shape is unavailable; check the operator registration "
                              "and context construction.");
        return ge::GRAPH_FAILED;
    };
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        ReportInferShapeError(context,
                              "InferShape framework object attrs is unavailable; check the operator registration and "
                              "context construction.");
        return ge::GRAPH_FAILED;
    };

    auto split_dim_ptr = attrs->GetAttrPointer<int64_t>(GLU_ATTR_DIM);
    const int64_t rawSplitDim = split_dim_ptr == nullptr ? -1 : *split_dim_ptr;
    int64_t split_dim = rawSplitDim;

    if (Ops::Base::IsUnknownRank(*x_shape)) {
        OP_LOGD("SwiGlu", "inputs have unknown rank, no need check.");
        *y_shape = *x_shape;
        return ge::GRAPH_SUCCESS;
    }

    if (!NormalizeAndCheckSplitDim(split_dim, x_shape, rawSplitDim)) {
        return GRAPH_FAILED;
    }

    *y_shape = *x_shape;
    const auto axisSize = x_shape->GetDim(split_dim);
    if (axisSize == ge::UNKNOWN_DIM) {
        // An odd split axis collapses the suffix to one dimension.
        if (static_cast<size_t>(split_dim + 1) < x_shape->GetDimNum()) {
            Ops::Base::SetUnknownRank(*y_shape);
        }
        return ge::GRAPH_SUCCESS;
    }
    if (axisSize % SPLIT_NUM == 0) {
        y_shape->SetDim(split_dim, axisSize / SPLIT_NUM);
        return ge::GRAPH_SUCCESS;
    }

    int64_t halfSize = 0;
    if (!CheckSplitDivisibility(x_shape, split_dim, halfSize)) {
        return ge::GRAPH_FAILED;
    }
    y_shape->SetDimNum(split_dim + 1);
    y_shape->SetDim(split_dim, halfSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwiGlu).InferShape(InferShapeForSwiGlu);
} // namespace ops
