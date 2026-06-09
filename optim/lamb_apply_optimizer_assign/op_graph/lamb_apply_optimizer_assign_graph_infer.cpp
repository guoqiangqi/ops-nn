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
 * \file lamb_apply_optimizer_assign_graph_infer.cpp
 * \brief LambApplyOptimizerAssign InferDataType（12-in / 3-out）
 *
 * 3 路输出 dtype 全部 = input0 (grad) dtype（Phase 1 §1.1.4 路径 A 不降精度）
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr size_t kLambApplyOptimizerAssignOutputNum = 3;

static ge::graphStatus InferDataTypeForLambApplyOptimizerAssign(gert::InferDataTypeContext* context)
{
    OP_LOGI("LambApplyOptimizerAssign", "Begin InferDataTypeForLambApplyOptimizerAssign");
    auto dt = context->GetInputDataType(0);  // grad
    for (size_t i = 0; i < kLambApplyOptimizerAssignOutputNum; ++i) {
        context->SetOutputDataType(i, dt);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(LambApplyOptimizerAssign).InferDataType(InferDataTypeForLambApplyOptimizerAssign);

}  // namespace ops
