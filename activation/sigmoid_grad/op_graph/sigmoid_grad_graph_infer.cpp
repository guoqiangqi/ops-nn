/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_graph_infer.cpp
 * \brief sigmoid_grad operater graph infer resource
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_0 = 0;

/**
 * @brief InferDataType for SigmoidGrad in graph mode
 * 
 * For element-wise operation, output dtype is the same as input dtype
 */
static ge::graphStatus InferDataTypeSigmoidGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSigmoidGrad");

    // Set output dtype same as input dtype
    ge::DataType inputDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, inputDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSigmoidGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP(SigmoidGrad).InferDataType(InferDataTypeSigmoidGrad);

} // namespace ops
