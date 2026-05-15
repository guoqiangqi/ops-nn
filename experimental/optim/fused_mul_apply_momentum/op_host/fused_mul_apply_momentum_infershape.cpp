/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_momentum_infershape.cpp
 * \brief FusedMulApplyMomentum shape inference
 *
 * var/accum/x1 share shape; lr/momentum/x2 are scalar (shape (1,)).
 * Outputs var_out/accum_out match var's shape exactly.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t INPUT_IDX_VAR   = 0;
static constexpr size_t INPUT_IDX_ACCUM = 1;
static constexpr size_t INPUT_IDX_X1    = 3;

static constexpr size_t OUTPUT_IDX_VAR   = 0;
static constexpr size_t OUTPUT_IDX_ACCUM = 1;

static bool ShapeEqual(const gert::Shape& a, const gert::Shape& b)
{
    if (a.GetDimNum() != b.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < a.GetDimNum(); ++i) {
        if (a.GetDim(i) != b.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShape4FusedMulApplyMomentum(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    const gert::Shape* accumShape = context->GetInputShape(INPUT_IDX_ACCUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, accumShape);
    OP_CHECK_IF(!ShapeEqual(*varShape, *accumShape),
        OP_LOGE(context, "FusedMulApplyMomentum InferShape: accum shape must equal var shape"),
        return ge::GRAPH_FAILED);

    const gert::Shape* x1Shape = context->GetInputShape(INPUT_IDX_X1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_IF(!ShapeEqual(*varShape, *x1Shape),
        OP_LOGE(context, "FusedMulApplyMomentum InferShape: x1 shape must equal var shape"),
        return ge::GRAPH_FAILED);

    gert::Shape* varOutShape = context->GetOutputShape(OUTPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    gert::Shape* accumOutShape = context->GetOutputShape(OUTPUT_IDX_ACCUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, accumOutShape);

    *varOutShape   = *varShape;
    *accumOutShape = *varShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMulApplyMomentum).InferShape(InferShape4FusedMulApplyMomentum);

}  // namespace ops
