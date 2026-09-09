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
 * \file sparse_apply_adagrad_graph_infer.cpp
 * \brief sparse_apply_adagrad operator graph infer resource
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

static constexpr int64_t IDX_VAR = 0;
static constexpr int64_t IDX_ACCUM = 1;

static ge::graphStatus InferDataTypeSparseApplyAdagradGraph(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSparseApplyAdagradGraph");
    context->SetOutputDataType(0, context->GetInputDataType(IDX_VAR));
    context->SetOutputDataType(1, context->GetInputDataType(IDX_ACCUM));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(SparseApplyAdagrad).InferDataType(InferDataTypeSparseApplyAdagradGraph);

} // namespace ops
