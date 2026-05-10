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
 * \file apply_adam_w_graph_infer.cpp
 * \brief InferDataType for ApplyAdamW
 *   All three outputs have the same dtype as input[0] (var).
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferDataTypeApplyAdamW(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferDataTypeApplyAdamW");

    ge::DataType varDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, varDtype);  // var output
    context->SetOutputDataType(IDX_1, varDtype);  // m output
    context->SetOutputDataType(IDX_2, varDtype);  // v output

    OP_LOGD(context->GetNodeName(), "End InferDataTypeApplyAdamW");
    return GRAPH_SUCCESS;
}

IMPL_OP(ApplyAdamW).InferDataType(InferDataTypeApplyAdamW);

} // namespace ops
