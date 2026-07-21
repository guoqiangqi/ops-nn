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
 * \file fused_adamw_proto.cpp
 * \brief
 */
#include "fused_adamw_op_proto.h"
#include "register/op_impl_registry.h"

namespace ge {
REGISTER_OP_IMPL(FusedAdamW).InferShapeFn([](Operator& op) -> graphStatus {
    AscendString opName;
    op.GetName(opName);
    auto inputDesc = op.GetInputDescByName("params");
    auto outputDesc = op.GetInputDescByName("grads");
    auto expAvgsDesc = op.GetInputDescByName("exp_avgs");
    auto expAvgSqsDesc = op.GetInputDescByName("exp_avg_sqs");
    auto stateStepsDesc = op.GetInputDescByName("state_steps");

    op.UpdateOutputDesc("params_ref", inputDesc);
    op.UpdateOutputDesc("grads_ref", outputDesc);
    op.UpdateOutputDesc("exp_avgs_ref", expAvgsDesc);
    op.UpdateOutputDesc("exp_avg_sqs_ref", expAvgSqsDesc);
    if (amsgrad) {
        auto maxExpAvgSqsDesc = op.GetInputDescByName("max_exp_avg_sqs");
        op.UpdateOutputDesc("max_exp_avg_sqs_ref", maxExpAvgSqsDesc);
    }
    return GRAPH_SUCCESS;
});
} // namespace ge