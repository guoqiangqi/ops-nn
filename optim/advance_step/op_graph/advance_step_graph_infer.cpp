/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file advance_step_graph_infer.cpp
 * \brief AdvanceStep 算子 RT2.0 InferDataType 实现（按转测布局规则自 op_host 拆分）
 *
 * 输出 dtype 推导规则：4 个 inplace 状态张量输出与输入同型，均取 input_tokens 的 dtype。
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

#include "advance_step_proto.h"

namespace ops {
namespace {
constexpr size_t ADVANCE_STEP_INPUT_IDX = 0;
constexpr size_t ADVANCE_STEP_OUTPUT_NUM = 4;
} // namespace

ge::graphStatus InferDataType4AdvanceStep(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("AdvanceStep", "context is null.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Begin InferDataType4AdvanceStep.");

    const ge::DataType inputDtype = context->GetInputDataType(ADVANCE_STEP_INPUT_IDX);
    for (size_t i = 0; i < ADVANCE_STEP_OUTPUT_NUM; i++) {
        context->SetOutputDataType(i, inputDtype);
    }

    OP_LOGD(context->GetNodeName(), "Set 4 output dtype: %s success.", Ops::Base::ToString(inputDtype).c_str());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(AdvanceStep).InferDataType(InferDataType4AdvanceStep);
} // namespace ops
