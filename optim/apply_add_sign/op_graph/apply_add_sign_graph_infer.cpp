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
 * \file apply_add_sign_graph_infer.cpp
 * \brief ApplyAddSign 算子输出数据类型推导
 *
 * 输出 dtype 推导规则：var 为 ref 输出，跟随 var 输入
 *
 * 说明：算子原型（REG_OP）定义于 common/inc/op_graph/op_nn_proto_extend.h（NumberType），
 * 本文件仅注册图模式 InferDataType 推导。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_VAR = 0;

static ge::graphStatus InferDataTypeApplyAddSign(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeApplyAddSign");
    context->SetOutputDataType(IDX_VAR, context->GetInputDataType(IDX_VAR));
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeApplyAddSign");
    return GRAPH_SUCCESS;
}

IMPL_OP(ApplyAddSign).InferDataType(InferDataTypeApplyAddSign);
} // namespace ops
