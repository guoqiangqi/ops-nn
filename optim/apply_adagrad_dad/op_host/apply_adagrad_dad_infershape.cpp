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
 * \file apply_adagrad_dad_infershape.cpp
 * \brief ApplyAdagradDAD shape inference
 *
 * All 3 outputs have the same shape as input var (input 0).
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAdagradDAD(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    // All 3 outputs have the same shape as var
    for (uint32_t i = 0; i < 3; ++i) {
        gert::Shape* outShape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *varShape;
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdagradDAD).InferShape(InferShape4ApplyAdagradDAD);

} // namespace ops
