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
 * \file foreach_abs_infershape.cpp
 * \brief infer shape implementation for ForeachAbs
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t INPUT_IDX = 0;

static ge::graphStatus InferShapeForeachAbs(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForeachAbs");
    
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    
    auto inputInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputInstanceInfoPtr);
    
    uint64_t tensorNum = inputInstanceInfoPtr->GetInstanceNum();
    
    for (uint64_t i = 0; i < tensorNum; i++) {
        auto inputShapePtr = context->GetDynamicInputShape(INPUT_IDX, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
        
        auto outputShapePtr = context->GetDynamicOutputShape(INPUT_IDX, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outputShapePtr);
        
        auto inputShape = inputShapePtr->GetStorageShape();
        
        outputShapePtr->SetDimNum(inputShape.GetDimNum());
        for (size_t d = 0; d < inputShape.GetDimNum(); d++) {
            outputShapePtr->SetDim(d, inputShape.GetDim(d));
        }
    }
    
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForeachAbs");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ForeachAbs).InferShape(InferShapeForeachAbs);

}