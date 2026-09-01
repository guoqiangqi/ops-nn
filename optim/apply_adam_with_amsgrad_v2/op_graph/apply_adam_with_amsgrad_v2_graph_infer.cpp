/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adam_with_amsgrad_v2_graph_infer.cpp
 * \brief ApplyAdamWithAmsgradV2 算子输出数据类型推导
 *
 * 输出 dtype 推导规则：var / m / v / vhat 为 ref 输出，分别跟随同名输入
 *
 * 说明：算子原型（REG_OP）定义于 common/inc/op_graph/op_nn_proto_extend.h（DT_FLOAT），
 * 本文件仅注册图模式 InferDataType 推导。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_VAR = 0;
static constexpr int64_t IDX_M = 1;
static constexpr int64_t IDX_V = 2;
static constexpr int64_t IDX_VHAT = 3;

static ge::graphStatus InferDataTypeApplyAdamWithAmsgradV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeApplyAdamWithAmsgradV2");
    context->SetOutputDataType(IDX_VAR, context->GetInputDataType(IDX_VAR));
    context->SetOutputDataType(IDX_M, context->GetInputDataType(IDX_M));
    context->SetOutputDataType(IDX_V, context->GetInputDataType(IDX_V));
    context->SetOutputDataType(IDX_VHAT, context->GetInputDataType(IDX_VHAT));
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeApplyAdamWithAmsgradV2");
    return GRAPH_SUCCESS;
}

IMPL_OP(ApplyAdamWithAmsgradV2).InferDataType(InferDataTypeApplyAdamWithAmsgradV2);
} // namespace ops
