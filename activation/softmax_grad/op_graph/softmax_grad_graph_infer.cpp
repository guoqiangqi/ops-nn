/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_grad_graph_infer.cpp
 * \brief InferDataType for SoftmaxGrad synced from rt1.0 (canndev) dtype strategy: grad_x=softmax
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferDataTypeForSoftmaxGrad(gert::InferDataTypeContext* context)
{
    OP_LOGI("Begin InferDataTypeForSoftmaxGrad");
    auto yGradDtype = context->GetInputDataType(0);
    auto yDtype = context->GetInputDataType(1);
    OP_CHECK_IF(yGradDtype != yDtype, OP_LOGE(context->GetNodeName(), "yGrad and y datatypes are not the same"),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, yGradDtype);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP(SoftmaxGrad).InferDataType(InferDataTypeForSoftmaxGrad);
} // namespace ops
