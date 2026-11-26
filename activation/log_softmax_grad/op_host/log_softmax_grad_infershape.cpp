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
 * \file log_softmax_grad_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;
namespace ops {
static constexpr size_t MAX_DIM_NUM = 8;

static ge::graphStatus CopyShapeInput2OutputWithIdx(gert::InferShapeContext* context, int64_t input_idx,
                                                    int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_IF(
        in_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "log_softmax_grad" :
                                                                           (context)->GetNodeName()),
            (input_idx == 0 ? std::string("grad") :
                              (input_idx == 1 ? std::string("x") : "input[" + std::to_string(input_idx) + "]"))),
        return ge::GRAPH_FAILED);
    auto out_shape = context->GetOutputShape(output_idx);
    if (out_shape == nullptr) {
        const std::string msgOpName = std::string(((context) == nullptr || (context)->GetNodeName() == nullptr ?
                                                       "log_softmax_grad" :
                                                       (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object out_shape is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object out_shape is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForLogSoftmaxGrad(gert::InferShapeContext* context)
{
    // Public contract: rank must be <= 8.
    const gert::Shape* gradShape = context->GetInputShape(0);
    OP_CHECK_IF(gradShape != nullptr && gradShape->GetDimNum() > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() :
                                                                                   "log_softmax_grad"),
                    "grad", (std::to_string(gradShape->GetDimNum()) + "D").c_str(),
                    "the dim num of grad must be less than or equal to 8"),
                return ge::GRAPH_FAILED);
    const gert::Shape* xShape = context->GetInputShape(1);
    OP_CHECK_IF(xShape != nullptr && xShape->GetDimNum() > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() :
                                                                                   "log_softmax_grad"),
                    "x", (std::to_string(xShape->GetDimNum()) + "D").c_str(),
                    "the dim num of x must be less than or equal to 8"),
                return ge::GRAPH_FAILED);
    return CopyShapeInput2OutputWithIdx(context, 1, 0);
}
IMPL_OP_INFERSHAPE(LogSoftmaxGrad).InferShape(InferShapeForLogSoftmaxGrad);
} // namespace ops
