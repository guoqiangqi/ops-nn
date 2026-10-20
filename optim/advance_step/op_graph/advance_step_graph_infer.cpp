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
 * Host dtype 门：算子仅支持 INT64，非 INT64 输入（必选必查、可选已连接时查）直接拒绝。
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

#include "advance_step_proto.h"

namespace ops {
namespace {
constexpr size_t ADVANCE_STEP_INPUT_IDX = 0;
constexpr size_t ADVANCE_STEP_REQUIRED_INPUT_NUM = 6;
constexpr size_t ADVANCE_STEP_INPUT_NUM = 8;
constexpr size_t ADVANCE_STEP_OUTPUT_NUM = 4;
} // namespace

ge::graphStatus InferDataType4AdvanceStep(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("AdvanceStep", "context is null.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Begin InferDataType4AdvanceStep.");

    // Host dtype 门（GE 图模式早期校验）：算子仅支持 INT64；必选输入必须为
    // DT_INT64，可选输入通过 GetOptionalInputDataType 按实例化状态访问
    // （未连接返回 DT_UNDEFINED），已连接时同样必须为 DT_INT64
    for (size_t i = 0; i < ADVANCE_STEP_REQUIRED_INPUT_NUM; i++) {
        if (context->GetInputDataType(i) != ge::DT_INT64) {
            OP_LOGE(context->GetNodeName(), "input %zu dtype must be INT64.", i);
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = ADVANCE_STEP_REQUIRED_INPUT_NUM; i < ADVANCE_STEP_INPUT_NUM; i++) {
        const ge::DataType dtype = context->GetOptionalInputDataType(i);
        if (dtype != ge::DT_UNDEFINED && dtype != ge::DT_INT64) {
            OP_LOGE(context->GetNodeName(), "optional input %zu dtype must be INT64 when connected.", i);
            return ge::GRAPH_FAILED;
        }
    }

    const ge::DataType inputDtype = context->GetInputDataType(ADVANCE_STEP_INPUT_IDX);
    for (size_t i = 0; i < ADVANCE_STEP_OUTPUT_NUM; i++) {
        context->SetOutputDataType(i, inputDtype);
    }

    OP_LOGD(context->GetNodeName(), "Set 4 output dtype: %s success.", Ops::Base::ToString(inputDtype).c_str());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(AdvanceStep).InferDataType(InferDataType4AdvanceStep);
} // namespace ops
