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
 * \file foreach_add_list_infershape.cpp
 * \brief InferShape implementation for ForeachAddList
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr uint32_t INPUT_IDX_0 = 0;
static constexpr uint32_t INPUT_IDX_1 = 1;

static ge::graphStatus InferShapeForeachAddList(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForeachAddList");
    
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    
    auto input1InstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input1InstanceInfoPtr);
    auto input2InstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, input2InstanceInfoPtr);
    
    uint64_t tensorNum1 = input1InstanceInfoPtr->GetInstanceNum();
    uint64_t tensorNum2 = input2InstanceInfoPtr->GetInstanceNum();
    
    if (tensorNum1 != tensorNum2) {
        OP_LOGE(context, "TensorList数量不一�? %lu vs %lu", tensorNum1, tensorNum2);
        return ge::GRAPH_FAILED;
    }
    
    auto outputStorageShape = context->GetOutputStorageShape(0);
    if (tensorNum1 > 0) {
        auto input1Desc = context->GetDynamicInputDesc(INPUT_IDX_0, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, input1Desc);
        outputStorageShape.SetDataType(input1Desc->GetDataType());
    }
    
    for (uint64_t i = 0; i < tensorNum1; i++) {
        auto inputShape = context->GetDynamicInputShape(INPUT_IDX_0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
        auto outputShape = context->GetDynamicOutputShape(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
        outputShape->SetStorageShape(inputShape->GetStorageShape());
    }
    
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForeachAddList");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ForeachAddList).InferShape(InferShapeForeachAddList);

} // namespace ops
