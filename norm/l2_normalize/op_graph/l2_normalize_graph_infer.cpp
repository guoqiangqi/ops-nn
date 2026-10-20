/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file l2_normalize_graph_infer.cpp
 * \brief Runtime 2.0 data type inference for L2Normalize.
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"

namespace ops {
namespace {
constexpr size_t INPUT_X_IDX = 0;
constexpr size_t OUTPUT_Y_IDX = 0;
} // namespace

ge::graphStatus InferDataTypeForL2Normalize(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto inputType = context->GetInputDataType(INPUT_X_IDX);
    const auto outputType = context->GetOutputDataType(OUTPUT_Y_IDX);
    // An undeclared output is inferred from x; an explicitly declared type must agree.
    if (outputType != ge::DT_UNDEFINED && outputType < ge::DT_MAX && outputType != inputType) {
        OP_LOGE(context, "y dtype must be the same as x dtype.");
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(OUTPUT_Y_IDX, inputType);
}

IMPL_OP(L2Normalize).InferDataType(InferDataTypeForL2Normalize);
} // namespace ops
