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
 * \file apply_adam_w_infershape.cpp
 * \brief InferShape for ApplyAdamW
 *   output[0] (var) = input[0] (var) shape
 *   output[1] (m)   = input[1] (m)   shape
 *   output[2] (v)   = input[2] (v)   shape
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace gert;

namespace ops {

static ge::graphStatus InferShapeApplyAdamW(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeApplyAdamW");

    constexpr size_t INPUT_VAR_IDX  = 0;
    constexpr size_t INPUT_M_IDX    = 1;
    constexpr size_t INPUT_V_IDX    = 2;
    constexpr size_t OUTPUT_VAR_IDX = 0;
    constexpr size_t OUTPUT_M_IDX   = 1;
    constexpr size_t OUTPUT_V_IDX   = 2;

    const gert::Shape* varInShape = context->GetInputShape(INPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varInShape);
    gert::Shape* varOutShape = context->GetOutputShape(OUTPUT_VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    *varOutShape = *varInShape;

    const gert::Shape* mInShape = context->GetInputShape(INPUT_M_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mInShape);
    gert::Shape* mOutShape = context->GetOutputShape(OUTPUT_M_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    *mOutShape = *mInShape;

    const gert::Shape* vInShape = context->GetInputShape(INPUT_V_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, vInShape);
    gert::Shape* vOutShape = context->GetOutputShape(OUTPUT_V_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);
    *vOutShape = *vInShape;

    OP_LOGD(context->GetNodeName(), "End InferShapeApplyAdamW");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdamW).InferShape(InferShapeApplyAdamW);

} // namespace ops
