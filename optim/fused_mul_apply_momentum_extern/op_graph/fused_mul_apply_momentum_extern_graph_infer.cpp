/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t IDX_VAR = 0;
static constexpr size_t IDX_ACCUM = 1;
static constexpr size_t IDX_VAR_COPY = 6;
static constexpr size_t OUT_VAR = 0;
static constexpr size_t OUT_VAR_COPY = 1;
static constexpr size_t OUT_ACCUM = 2;

static ge::graphStatus InferDataType4FusedMulApplyMomentumExtern(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUT_VAR, context->GetInputDataType(IDX_VAR));
    context->SetOutputDataType(OUT_VAR_COPY, context->GetInputDataType(IDX_VAR_COPY));
    context->SetOutputDataType(OUT_ACCUM, context->GetInputDataType(IDX_ACCUM));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FusedMulApplyMomentumExtern).InferDataType(InferDataType4FusedMulApplyMomentumExtern);

} // namespace ops
