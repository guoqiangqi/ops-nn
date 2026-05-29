/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file elu_grad_v2_infershape.cpp
 */
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeEluGradV2(gert::InferShapeContext* context)
{
    const gert::Shape* dyShape = context->GetInputShape(0);
    if (dyShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *yShape = *dyShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeEluGradV2(gert::InferDataTypeContext* context)
{
    const auto outputDataType = context->GetOutputDataType(0);
    if (outputDataType != ge::DT_UNDEFINED) {
        return ge::GRAPH_SUCCESS;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EluGradV2).InferShape(InferShapeEluGradV2).InferDataType(InferDataTypeEluGradV2);
} // namespace ops
