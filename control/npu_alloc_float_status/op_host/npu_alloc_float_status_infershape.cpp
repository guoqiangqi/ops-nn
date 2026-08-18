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
 * \file npu_alloc_float_status_infershape.cpp
 * \brief Shape/Dtype inference for NPUAllocFloatStatus (MDE §7.2 / SE §6.4 / §6.5)
 *
 * 输出 shape 固定为 {8}，dtype 固定为 DT_FLOAT。
 * 算子无输入、无属性，infershape 无需校验输入参数。
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr int32_t OUTPUT_ELEMENT_COUNT = 8;
// SE §6.4: 输出 shape 固定为 {8}
// SE §6.5: 输出 dtype 固定为 DT_FLOAT
static ge::graphStatus NPUAllocFloatStatusInferShape(gert::InferShapeContext* context)
{
    // SE §6.4: 输出 shape 固定为 {8}
    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    outputShape->SetDimNum(1);
    outputShape->SetDim(0, OUTPUT_ELEMENT_COUNT);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NPUAllocFloatStatusInferDataType(gert::InferDataTypeContext* context)
{
    // SE §6.5: 输出 dtype 固定为 DT_FLOAT
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NPUAllocFloatStatus)
    .InferShape(NPUAllocFloatStatusInferShape)
    .InferDataType(NPUAllocFloatStatusInferDataType);
} // namespace ops
