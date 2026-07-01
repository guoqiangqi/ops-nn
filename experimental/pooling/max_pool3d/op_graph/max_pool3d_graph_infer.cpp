/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <cstddef>

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t INPUT_X = 0;
constexpr size_t OUTPUT_Y = 0;

ge::graphStatus InferDataTypeMaxPool3d(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(OUTPUT_Y, context->GetInputDataType(INPUT_X));
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP(MaxPool3d).InferDataType(InferDataTypeMaxPool3d);
}  // namespace ops
