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
 * \file fast_gelu_v2_infershape.cpp
 * \brief FastGeluV2 shape inference: output shape = input shape
 *
 * This is an elementwise operator with no broadcasting, so the output shape
 * is always identical to the input shape. Scalar inputs (dim=0) are handled
 * transparently by the framework and the Tiling layer (EnsureNotScalar).
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4FastGeluV2(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *output_shape = *input_shape;

    return ge::GRAPH_SUCCESS;
}

// 输出 dtype 与输入一致；同时校验输入 dtype 在支持列表内（OpDef 声明面），
// 避免图模式下 x=FP16/y=FP32 之类的组合绕过类型一致性约束
static ge::graphStatus InferDataType4FastGeluV2(gert::InferDataTypeContext* context)
{
    const ge::DataType input_dtype = context->GetInputDataType(0);
    if (input_dtype != ge::DT_FLOAT && input_dtype != ge::DT_FLOAT16 && input_dtype != ge::DT_BF16) {
        OP_LOGE(context->GetNodeName(), "FastGeluV2 only supports FLOAT/FLOAT16/BF16, got input dtype %d.",
                static_cast<int>(input_dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, input_dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FastGeluV2).InferShape(InferShape4FastGeluV2).InferDataType(InferDataType4FastGeluV2);

} // namespace ops
