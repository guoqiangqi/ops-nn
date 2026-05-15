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
 * \file lars_v2_update_infershape.cpp
 * \brief LarsV2Update shape / dtype inference.
 *
 * y.shape = g.shape (input index 1)
 * y.dtype = g.dtype (must be float32 in the iteration-1 binary)
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t INPUT_IDX_W = 0;
static constexpr size_t INPUT_IDX_G = 1;

static ge::graphStatus InferShape4LarsV2Update(gert::InferShapeContext* context)
{
    const gert::Shape* g_shape = context->GetInputShape(INPUT_IDX_G);
    OP_CHECK_NULL_WITH_CONTEXT(context, g_shape);

    const gert::Shape* w_shape = context->GetInputShape(INPUT_IDX_W);
    OP_CHECK_NULL_WITH_CONTEXT(context, w_shape);
    OP_CHECK_IF(w_shape->GetShapeSize() != g_shape->GetShapeSize(),
        OP_LOGE(context, "LarsV2Update InferShape: w numel must equal g numel"),
        return ge::GRAPH_FAILED);

    gert::Shape* y_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    *y_shape = *g_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4LarsV2Update(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(INPUT_IDX_G));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LarsV2Update)
    .InferShape(InferShape4LarsV2Update)
    .InferDataType(InferDataType4LarsV2Update);

}  // namespace ops
