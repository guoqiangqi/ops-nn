/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_add_infershape.cpp
 * \brief ScatterAdd infer shape.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

namespace ops {
static constexpr size_t VAR_IDX = 0;
static constexpr size_t OUT_IDX = 0;

static ge::graphStatus InferDataType4ScatterAdd(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4ScatterAdd enter");
    context->SetOutputDataType(OUT_IDX, context->GetInputDataType(VAR_IDX));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ScatterAdd(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4ScatterAdd enter");
    const gert::Shape* varShape = context->GetInputShape(VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    gert::Shape* outShape = context->GetOutputShape(OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    if (Ops::Base::IsUnknownRank(*varShape)) {
        Ops::Base::SetUnknownRank(*outShape);
        return ge::GRAPH_SUCCESS;
    }
    *outShape = *varShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterAddCustom).InferShape(InferShape4ScatterAdd).InferDataType(InferDataType4ScatterAdd);
}  // namespace ops
