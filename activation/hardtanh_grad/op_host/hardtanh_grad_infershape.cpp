/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "infershape_elewise_util.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferDataType4HardtanhGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do HardtanhGradInferDataType");
    // 输出 y 语义随梯度输入 grad(输入1); 1.0 与 aclnn 层均要求 result 与 grad dtype 一致, 取 grad 为更精确契约
    context->SetOutputDataType(0, context->GetInputDataType(1));
    OP_LOGD(context->GetNodeName(), "HardtanhGradInferDataType end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HardtanhGrad).InferShape(Ops::Base::InferShape4Elewise).InferDataType(InferDataType4HardtanhGrad);
} // namespace ops
