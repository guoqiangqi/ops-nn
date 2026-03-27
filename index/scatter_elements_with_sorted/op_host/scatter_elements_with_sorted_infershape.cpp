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
 * \file scatter_elements_with_sorted_infershape.cpp
 * \brief ScatterElementsWithSorted shape inference
 *
 * Output shape = data shape (same shape and dtype)
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ScatterElementsWithSorted(gert::InferShapeContext* context)
{
    // Output shape = data shape (input 0)
    const gert::Shape* dataShape = context->GetInputShape(0);
    if (dataShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *dataShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterElementsWithSorted).InferShape(InferShape4ScatterElementsWithSorted);

} // namespace ops
