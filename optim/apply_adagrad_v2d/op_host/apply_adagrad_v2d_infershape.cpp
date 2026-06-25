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
 * \brief ApplyAdagradV2D 形状推导
 *
 * CACHE-SAFE: lr/epsilon 为标量 Tensor 输入（input 3/4），不影响输出 shape。
 * 输出 shape = 对应输入 shape（无广播）：
 *   out_var.shape = var.shape
 *   out_accum.shape = accum.shape
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAdagradV2D(gert::InferShapeContext* context)
{
    // Format 校验 — 仅支持 ND format（检查 5 个输入: var, accum, grad, lr, epsilon）
    for (uint32_t i = 0; i < 5; ++i) {
        const auto* inputTensor = context->GetInputTensor(i);
        if (inputTensor != nullptr) {
            auto format = inputTensor->GetStorageFormat();
            OP_CHECK_IF(format != ge::FORMAT_ND,
                        OP_LOGE(context, "ApplyAdagradV2D: unsupported format on input %u: %d, only ND is supported",
                                i, static_cast<int>(format)),
                        return ge::GRAPH_FAILED);
        }
    }

    // var shape → out_var shape
    const gert::Shape* varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    gert::Shape* outVarShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outVarShape);
    *outVarShape = *varShape;

    // accum shape → out_accum shape
    const gert::Shape* accumShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, accumShape);

    gert::Shape* outAccumShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outAccumShape);
    *outAccumShape = *accumShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdagradV2D).InferShape(InferShape4ApplyAdagradV2D);

} // namespace ops
