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
 * \file ge_glu_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include "base/err_msg.h"
#include <cstdarg>
#include <cstdio>

namespace {
inline std::string FormatE9GeGluV2InfershapeReason(const char* format, ...)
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
inline void ReportE9GeGluV2InfershapeFailure(const std::string& opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName.c_str(), "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName.c_str(), reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}
} // namespace

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_OUT_Y_GLU = 1;
constexpr size_t GLU_ATTR_DIM = 0;
const size_t SPLIT_NUM = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForGeGluV2(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(((context) == nullptr || (context)->GetNodeName() == nullptr ? "ge_glu_v2" : (context)->GetNodeName()), "x"), return ge::GRAPH_FAILED);
    auto out_shape_y = context->GetOutputShape(GLU_ATTR_DIM);
    OP_CHECK_IF(out_shape_y == nullptr, ReportE9GeGluV2InfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "ge_glu_v2" : (context)->GetNodeName()), "InferShape framework object out_shape_y is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);
    auto out_shape_y_glu = context->GetOutputShape(GLU_OUT_Y_GLU);
    OP_CHECK_IF(out_shape_y_glu == nullptr, ReportE9GeGluV2InfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "ge_glu_v2" : (context)->GetNodeName()), "InferShape framework object out_shape_y_glu is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, ReportE9GeGluV2InfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "ge_glu_v2" : (context)->GetNodeName()), "InferShape framework object attrs is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);

    auto split_dim_ptr = attrs->GetAttrPointer<int64_t>(GLU_ATTR_DIM);
    OP_CHECK_IF(split_dim_ptr == nullptr, ReportE9GeGluV2InfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "ge_glu_v2" : (context)->GetNodeName()), "InferShape framework object split_dim_ptr is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);

    auto split_dim = *split_dim_ptr;
    *out_shape_y = *x_shape;
    *out_shape_y_glu = *x_shape;
    size_t x_dim_num = x_shape->GetDimNum();

    OP_CHECK_IF(x_dim_num == 0, OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("GEGLUV2", "x", std::to_string(x_dim_num), FormatE9GeGluV2InfershapeReason("input x dim num is %zu, not support input x is scalar", x_dim_num)),
                return GRAPH_FAILED);

    OP_CHECK_IF(Ops::Base::IsUnknownRank(*x_shape), OP_LOGD("GEGLUV2", "input x is unknown rank, no need check."),
                return GRAPH_SUCCESS);

    if (split_dim < 0) {
        split_dim += x_dim_num;
    }

    OP_CHECK_IF((split_dim < 0 || split_dim >= static_cast<int64_t>(x_dim_num)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("GEGLUV2", "dim", std::to_string(*split_dim_ptr), FormatE9GeGluV2InfershapeReason("The value of attr [dim] must be in the range [-%zu, %zu], but got [%ld].", x_dim_num, x_dim_num - 1, split_dim)),
                return GRAPH_FAILED);

    // 动态shape场景split_dim_value传入-1不做处理
    auto split_dim_value = x_shape->GetDim(split_dim);
    if (split_dim_value == -1) {
        return GRAPH_SUCCESS;
    }
    OP_CHECK_IF(split_dim_value < 0 || split_dim_value % SPLIT_NUM != 0,
                OP_LOGE("GEGLUV2", "The length of the split dimension [%ld] must be an even number.", split_dim_value),
                return GRAPH_FAILED);
    out_shape_y->SetDim(split_dim, split_dim_value / SPLIT_NUM);
    out_shape_y_glu->SetDim(split_dim, split_dim_value / SPLIT_NUM);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GeGluV2).InferShape(InferShapeForGeGluV2);
} // namespace ops
