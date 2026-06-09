/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lamb_apply_weight_assign_graph_infer.cpp
 * \brief LambApplyWeightAssign InferDataType（5-in / 1-out）
 *
 * 1 路输出 dtype = input0 (wNorm) dtype（Phase 1 §1.1.4 路径 A 不降精度）
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr size_t kLambApplyWeightAssignOutputNum = 1;

static ge::graphStatus InferDataTypeForLambApplyWeightAssign(gert::InferDataTypeContext* context)
{
    OP_LOGI("LambApplyWeightAssign", "Begin InferDataTypeForLambApplyWeightAssign");
    auto dt = context->GetInputDataType(0);  // wNorm
    for (size_t i = 0; i < kLambApplyWeightAssignOutputNum; ++i) {
        context->SetOutputDataType(i, dt);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(LambApplyWeightAssign).InferDataType(InferDataTypeForLambApplyWeightAssign);

}  // namespace ops
