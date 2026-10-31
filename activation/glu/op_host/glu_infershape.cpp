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
 * \file glu_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_ATTR_DIM = 0;
const size_t SPLIT_NUM = 2;
constexpr int64_t UNKNOWN_RANK_DIM_VALUE = -2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForGlu(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(
        x_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "glu" : (context)->GetNodeName()), "x"),
        return ge::GRAPH_FAILED);
    auto out_shape_y = context->GetOutputShape(GLU_ATTR_DIM);
    if (out_shape_y == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "glu" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object out_shape_y is unavailable; check the operator "
                               "registration and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object out_shape_y is unavailable; "
                                                         "check the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "glu" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object attrs is unavailable; check the operator registration and "
                               "context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object attrs is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };

    auto split_dim_ptr = attrs->GetAttrPointer<int64_t>(GLU_ATTR_DIM);
    if (split_dim_ptr == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "glu" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object split_dim_ptr is unavailable; check the operator "
                               "registration and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object split_dim_ptr is unavailable; "
                                                         "check the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };

    auto split_dim = *split_dim_ptr;
    *out_shape_y = *x_shape;
    size_t x_dim_num = x_shape->GetDimNum();
    OP_LOGI(context->GetNodeName(), "shape diagnostic: shape=%s, dim_num=%zu, dim0=%ld, dim1=%ld",
            Ops::Base::ToString(*x_shape).c_str(), x_dim_num, x_shape->GetDim(0), x_shape->GetDim(1));

    OP_CHECK_IF(x_dim_num == 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(x_dim_num),
                                                         "scalar input is not supported"),
                return GRAPH_FAILED);

    // Unknown rank is represented only by the single-element shape [-2].
    OP_CHECK_IF(x_dim_num == 1 && x_shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE,
                OP_LOGD(context->GetNodeName(), "input x has unknown rank, no need check."), return GRAPH_SUCCESS);

    for (size_t dim_index = 0; dim_index < x_dim_num; ++dim_index) {
        const auto input_dim_value = x_shape->GetDim(dim_index);
        OP_CHECK_IF(input_dim_value < -1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "x", Ops::Base::ToString(*x_shape).c_str(),
                        (std::string("dimension=") + std::to_string(dim_index) +
                         ", size=" + std::to_string(input_dim_value) + " must be -1 or non-negative")
                            .c_str()),
                    return GRAPH_FAILED);
    }

    const auto original_split_dim = split_dim;
    if (split_dim < 0) {
        split_dim += x_dim_num;
    }

    OP_CHECK_IF((split_dim < 0 || split_dim >= static_cast<int64_t>(x_dim_num)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "dim", std::to_string(original_split_dim),
                    ("The value of attr [dim] must be in the range [-" + std::to_string(x_dim_num) + ", " +
                     std::to_string(x_dim_num - 1) + "], but got [" + std::to_string(split_dim) + "].")),
                return GRAPH_FAILED);

    // 动态shape场景split_dim_value传入-1不做处理
    auto split_dim_value = x_shape->GetDim(split_dim);
    OP_CHECK_IF((split_dim_value != -1 && (split_dim_value < 0 || split_dim_value % SPLIT_NUM != 0)),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "x", Ops::Base::ToString(*x_shape).c_str(),
                    (std::string("split_dim=") + std::to_string(split_dim) + ", size=" +
                     std::to_string(split_dim_value) + " must be non-negative or unknown, and even when known")
                        .c_str()),
                return GRAPH_FAILED);

    if (split_dim_value > 0) {
        out_shape_y->SetDim(split_dim, split_dim_value / SPLIT_NUM);
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GLU).InferShape(InferShapeForGlu);
} // namespace ops
