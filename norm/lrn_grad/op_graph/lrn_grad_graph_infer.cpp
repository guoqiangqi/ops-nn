/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_graph_infer.cpp
 * \brief LRNGrad算子graph侧dtype推导（IMPL_OP独立链）
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferDataTypeLRNGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeLRNGrad");

    ge::DataType gradsDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, gradsDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeLRNGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP(LRNGrad).InferDataType(InferDataTypeLRNGrad);

}; // namespace ops
