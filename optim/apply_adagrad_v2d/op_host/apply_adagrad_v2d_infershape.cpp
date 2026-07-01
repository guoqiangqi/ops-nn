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
 * \file apply_adagrad_v2d_infershape.cpp
 * \brief ApplyAdagradV2d 形状推导
 *
 * lr/epsilon 为标量 Tensor 输入（input 2/3），不影响输出 shape。
 * 输出 shape = var shape（inplace 语义，1 输出）：
 *   var.shape = input var.shape
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// 输入数量: var, accum, lr, epsilon, grad
constexpr uint32_t INPUT_COUNT = 5;

static ge::graphStatus InferShape4ApplyAdagradV2d(gert::InferShapeContext* context)
{
    // Format 校验 — 仅支持 ND format（检查全部输入: var, accum, lr, epsilon, grad）
    for (uint32_t i = 0; i < INPUT_COUNT; ++i) {
        const auto* inputTensor = context->GetInputTensor(i);
        if (inputTensor != nullptr) {
            auto format = inputTensor->GetStorageFormat();
            OP_CHECK_IF(format != ge::FORMAT_ND,
                        OP_LOGE(context, "ApplyAdagradV2d: unsupported format on input %u: %d, only ND is supported",
                                i, static_cast<int>(format)),
                        return ge::GRAPH_FAILED);
        }
    }

    // var shape → output var shape（inplace，1 输出）
    const gert::Shape* varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    gert::Shape* outVarShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outVarShape);
    *outVarShape = *varShape;

    return ge::GRAPH_SUCCESS;
}

// 输出 dtype 跟随输入 var (input 0)
static ge::graphStatus InferDataType4ApplyAdagradV2d(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdagradV2d)
    .InferShape(InferShape4ApplyAdagradV2d)
    .InferDataType(InferDataType4ApplyAdagradV2d);

} // namespace ops
