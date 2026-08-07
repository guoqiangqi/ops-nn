/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ada_layer_norm_infershape.cpp
 * \brief AdaLayerNorm 算子的 output shape / dtype 推理：输出 out 与输入 x 同形同类型。
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t kInputXIdx = 0;
constexpr size_t kOutputOutIdx = 0;
} // namespace

static ge::graphStatus InferShape4AdaLayerNorm(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(kInputXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* outShape = context->GetOutputShape(kOutputOutIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    *outShape = *xShape;
    OP_LOGI(context->GetNodeName(), "[InferShape] output0 dimNum=%ld", static_cast<int64_t>(outShape->GetDimNum()));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4AdaLayerNorm(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kOutputOutIdx, context->GetInputDataType(kInputXIdx));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaLayerNorm).InferShape(InferShape4AdaLayerNorm).InferDataType(InferDataType4AdaLayerNorm);

} // namespace ops
