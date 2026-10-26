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
 * \file elu_grad_v2_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

namespace {
inline void ReportE9EluGradV2InfershapeFailure(const std::string& opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName.c_str(), "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName.c_str(), reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}
} // namespace

using namespace ge;

inline ge::graphStatus CopyShapeInputToOutputWithIdx(gert::InferShapeContext* context, int64_t input_idx,
                                                     int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_IF(in_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(((context) == nullptr || (context)->GetNodeName() == nullptr ? "elu_grad_v2" : (context)->GetNodeName()), (input_idx == 0 ? std::string("grads") : (input_idx == 1 ? std::string("activations") : "input[" + std::to_string(input_idx) + "]"))), return ge::GRAPH_FAILED);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_IF(out_shape == nullptr, ReportE9EluGradV2InfershapeFailure(((context) == nullptr || (context)->GetNodeName() == nullptr ? "elu_grad_v2" : (context)->GetNodeName()), "InferShape framework object out_shape is unavailable; check the operator registration and context construction."), return ge::GRAPH_FAILED);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}

namespace ops {
constexpr size_t INPUT_INDEX = 1;
constexpr size_t OUTPUT_INDEX = 0;

static ge::graphStatus InferShape4EluGradV2(gert::InferShapeContext* context)
{
    return CopyShapeInputToOutputWithIdx(context, INPUT_INDEX, OUTPUT_INDEX);
}

IMPL_OP_INFERSHAPE(EluGradV2).InferShape(InferShape4EluGradV2);
} // namespace ops
