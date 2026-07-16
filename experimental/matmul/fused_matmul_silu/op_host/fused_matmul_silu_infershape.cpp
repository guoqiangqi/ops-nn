/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_impl_registry.h"

namespace {

ge::graphStatus InferShapeForFusedMatmulSilu(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* weightShape = context->GetInputShape(1);
    const gert::Shape* biasShape = context->GetInputShape(2);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || weightShape == nullptr || biasShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (xShape->GetDimNum() != 2 || weightShape->GetDimNum() != 2 || biasShape->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    if (xShape->GetDim(1) != weightShape->GetDim(1) || biasShape->GetDim(0) != weightShape->GetDim(0)) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(2);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, weightShape->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(FusedMatmulSilu).InferShape(InferShapeForFusedMatmulSilu);
