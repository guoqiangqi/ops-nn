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
 * \file diag_infershape.cpp
 * \brief infer shape implementation for Diag
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeDiag(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDiag");
    
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    
    auto xShapeSize = xShape->GetDimNum();
    if (xShapeSize != 1) {
        OP_LOGE(context, "Diag input shape must be 1D, but got %zu dims", xShapeSize);
        return GRAPH_FAILED;
    }
    
    int64_t n = xShape->GetDim(0);
    
    yShape->SetDimNum(2);
    yShape->SetDim(0, n);
    yShape->SetDim(1, n);
    
    OP_LOGD(context->GetNodeName(), "End to do InferShapeDiag");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Diag).InferShape(InferShapeDiag);

}