/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file advance_step_infer_datatype.cpp
 * \brief AdvanceStep 算子输出数据类型推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;
static constexpr int64_t IDX_3 = 3;

static graphStatus InferDataType4AdvanceStep(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AdvanceStep");

    auto input_dtype = context->GetInputDataType(IDX_0);

    context->SetOutputDataType(IDX_0, input_dtype);
    context->SetOutputDataType(IDX_1, input_dtype);
    context->SetOutputDataType(IDX_2, input_dtype);
    context->SetOutputDataType(IDX_3, input_dtype);

    OP_LOGD(context, "End to do InferDataType4AdvanceStep");

    return GRAPH_SUCCESS;
}

IMPL_OP(AdvanceStep).InferDataType(InferDataType4AdvanceStep);

} // namespace ops
