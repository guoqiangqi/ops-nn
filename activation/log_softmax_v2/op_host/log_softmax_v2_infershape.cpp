/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "infershape_elewise_util.h"
#include <string>

using namespace ge;
namespace ops {
static constexpr size_t MAX_DIM_NUM = 8;

static ge::graphStatus InferShape4LogSoftmaxV2(gert::InferShapeContext* context)
{
    // Public contract: rank must be <= 8.
    const gert::Shape* inputShape = context->GetInputShape(0);
    OP_CHECK_IF(
        inputShape != nullptr && inputShape->GetDimNum() > MAX_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() : "log_softmax_v2"),
            "logits", (std::to_string(inputShape->GetDimNum()) + "D").c_str(),
            "the dim num of logits must be less than or equal to 8"),
        return ge::GRAPH_FAILED);
    return Ops::Base::InferShape4Elewise(context);
}

IMPL_OP_INFERSHAPE(LogSoftmaxV2).InferShape(InferShape4LogSoftmaxV2);
} // namespace ops
