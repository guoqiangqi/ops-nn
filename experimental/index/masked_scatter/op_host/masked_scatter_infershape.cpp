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
 * \file masked_scatter_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr const char* OP_NAME = "MaskedScatter";

static ge::graphStatus InferShapeMaskedScatter(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* xDesc = context->GetInputDesc(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const auto* yDesc = context->GetOutputDesc(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);

    // 这里不改 dtype，只做输入输出一致性校验
    if (xDesc->GetDataType() != yDesc->GetDataType()) {
        OP_LOGE(OP_NAME, "x and y must have the same dtype");
        return GRAPH_FAILED;
    }

    OP_LOGD(OP_NAME, "Begin to do InferShapeMaskedScatter");
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;
    OP_LOGD(OP_NAME, "End to do InferShapeMaskedScatter");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaskedScatter).InferShape(InferShapeMaskedScatter);
} // namespace ops
