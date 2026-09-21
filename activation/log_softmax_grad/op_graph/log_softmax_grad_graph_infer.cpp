/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_graph_infer.cpp
 * \brief InferDataType for LogSoftmaxGrad synced from rt1.0 (canndev) dtype strategy: y=x (grad is input 0)
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferDataTypeForLogSoftmaxGrad(gert::InferDataTypeContext* context)
{
    OP_LOGI("Begin InferDataTypeForLogSoftmaxGrad");
    context->SetOutputDataType(0, context->GetInputDataType(1));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP(LogSoftmaxGrad).InferDataType(InferDataTypeForLogSoftmaxGrad);
} // namespace ops
