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
 * \file lamb_next_right_graph_infer.cpp
 * \brief LambNextRight InferDataType：两个输出的 dtype 均等于输入 input_square。
 *        InferDataType 仅图场景使用，故落在 op_graph；InferShape 图与单算子共用，留在 op_host。
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
ge::graphStatus InferDataType4LambNextRight(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "InferDataType4LambNextRight enter");
    // y1 与 input_square 同类型
    context->SetOutputDataType(0, context->GetInputDataType(0));
    // y2 与 input_square 同类型
    context->SetOutputDataType(1, context->GetInputDataType(0));
    OP_LOGD(context->GetNodeName(), "InferDataType4LambNextRight end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(LambNextRight).InferDataType(InferDataType4LambNextRight);
} // namespace ops
