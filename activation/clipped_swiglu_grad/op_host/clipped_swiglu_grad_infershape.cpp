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
 * \file clipped_swiglu_grad_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"
#include <string>
#include <vector>
#include "base/err_msg.h"
#include <cstdarg>
#include <cstdio>

namespace {
inline std::string FormatE9ClippedSwigluGradInfershapeReason(const char* format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    const int length = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (length < 0) {
        va_end(arguments);
        return format;
    }
    std::vector<char> buffer(static_cast<size_t>(length) + 1U);
    std::vsnprintf(buffer.data(), buffer.size(), format, arguments);
    va_end(arguments);
    return std::string(buffer.data(), static_cast<size_t>(length));
}
} // namespace

namespace {
inline void ReportE9ClippedSwigluGradInfershapeFailure(const std::string& opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName.c_str(), "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName.c_str(), reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}
} // namespace
using namespace ge;

namespace {
constexpr size_t GRAD_IN_X = 1;       // x is the second input (index 1)
constexpr size_t GRAD_OUT_GRAD_X = 0; // grad_x is the first output (index 0)
constexpr size_t GRAD_ATTR_DIM = 0;
const size_t SPLIT_NUM = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForClippedSwigluGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForClippedSwigluGrad");
    auto xShape = context->GetInputShape(GRAD_IN_X);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(((context) == nullptr || (context)->GetNodeName() == nullptr ? "clipped_swiglu_grad" : (context)->GetNodeName()), "x"), return ge::GRAPH_FAILED);
    auto gradXOutShape = context->GetOutputShape(GRAD_OUT_GRAD_X);
    OP_CHECK_IF(gradXOutShape == nullptr, ReportE9ClippedSwigluGradInfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "clipped_swiglu_grad" : (context)->GetNodeName()), "InferShape framework object gradXOutShape is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, ReportE9ClippedSwigluGradInfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "clipped_swiglu_grad" : (context)->GetNodeName()), "InferShape framework object attrs is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);

    auto splitDimPtr = attrs->GetAttrPointer<int64_t>(GRAD_ATTR_DIM);
    OP_CHECK_IF(splitDimPtr == nullptr, ReportE9ClippedSwigluGradInfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "clipped_swiglu_grad" : (context)->GetNodeName()), "InferShape framework object splitDimPtr is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*gradXOutShape);
        return ge::GRAPH_SUCCESS;
    }
    auto splitDim = *splitDimPtr;
    if (splitDim < 0) {
        splitDim += xShape->GetDimNum();
    }
    if (splitDim < 0 || splitDim >= static_cast<int64_t>(xShape->GetDimNum())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ClippedSwigluGrad", "dim", std::to_string(*splitDimPtr), FormatE9ClippedSwigluGradInfershapeReason("The value of attr [dim] must be in the range [-%zu, %zu], but got [%ld].", xShape->GetDimNum(), xShape->GetDimNum() - 1, splitDim));
        return GRAPH_FAILED;
    }
    int64_t splitDimSize = xShape->GetDim(splitDim);
    if (splitDimSize >= 0 && splitDimSize % static_cast<int64_t>(SPLIT_NUM) != 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON("ClippedSwigluGrad", "x", std::to_string(splitDimSize), FormatE9ClippedSwigluGradInfershapeReason("The size of x[dim] must be divisible by %zu, but got [%ld].", SPLIT_NUM, splitDimSize));
        return GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Begin to generate gradXOutShape");
    // grad_x has the same shape as x
    *gradXOutShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForClippedSwigluGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForClippedSwigluGrad");
    const ge::DataType dtype = context->GetInputDataType(1); // x is index 1
    ge::graphStatus ret = context->SetOutputDataType(0, dtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForClippedSwigluGrad");
    return ret;
}

IMPL_OP_INFERSHAPE(ClippedSwigluGrad)
    .InferShape(InferShapeForClippedSwigluGrad)
    .InferDataType(InferDataTypeForClippedSwigluGrad);
} // namespace ops
