/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_api/in_training_update_v2.cpp
// =============================================================================
//
// ROLE: L0 (level-0) implementation for INTrainingUpdateV2.
//   Registers the op type, allocates the three outputs on the executor using
//   the shared shape helper, and records the AICore kernel in the executor
//   launch list. Never touches streams or memcpy — stage 2 of the L2 API
//   launches the recorded list.
//
//   Output paradigm: derivable (default skeleton). y is a view-shaped copy of
//   x; batch_mean / batch_variance share sum's [N, C, 1, ...] shape and are
//   always fp32.
// =============================================================================

#include "in_training_update_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(INTrainingUpdateV2);

static std::array<const aclTensor*, 3> INTrainingUpdateV2AiCore(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* gamma, const aclTensor* beta,
    const aclTensor* mean, const aclTensor* variance, double momentum, double epsilon, const aclTensor* y,
    const aclTensor* batchMean, const aclTensor* batchVariance, aclOpExecutor* executor)
{
    L0_DFX(INTrainingUpdateV2AiCore, x, sum, squareSum, gamma, beta, mean, variance, momentum, epsilon, y, batchMean,
           batchVariance);

    // Attr values are positional and follow the *Def.cpp declaration order
    // (momentum, epsilon). The OpDef declares both as Float, so the aclnn
    // double parameters are narrowed to float before the launch.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(INTrainingUpdateV2, OP_INPUT(x, sum, squareSum, gamma, beta, mean, variance),
                                           OP_OUTPUT(y, batchMean, batchVariance),
                                           OP_ATTR(static_cast<float>(momentum), static_cast<float>(epsilon)));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return {},
                                         "INTrainingUpdateV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return {y, batchMean, batchVariance};
}

std::array<const aclTensor*, 3> INTrainingUpdateV2(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum,
                                                   const aclTensor* gamma, const aclTensor* beta, const aclTensor* mean,
                                                   const aclTensor* variance, double momentum, double epsilon,
                                                   aclOpExecutor* executor)
{
    OP_CHECK_NULL(x, return {});
    OP_CHECK_NULL(sum, return {});
    OP_CHECK_NULL(squareSum, return {});
    OP_CHECK_NULL(executor, return {});

    op::Shape yShape;
    op::Shape statShape;
    if (!INTrainingUpdateV2OutShape(x, sum, yShape, statShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "INTrainingUpdateV2 output shape derivation failed.");
        return {};
    }

    auto y = executor->AllocTensor(yShape, x->GetDataType(), op::Format::FORMAT_ND);
    auto batchMean = executor->AllocTensor(statShape, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto batchVariance = executor->AllocTensor(statShape, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    if (y == nullptr || batchMean == nullptr || batchVariance == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "INTrainingUpdateV2 output allocation failed.");
        return {};
    }

    return INTrainingUpdateV2AiCore(x, sum, squareSum, gamma, beta, mean, variance, momentum, epsilon, y, batchMean,
                                    batchVariance, executor);
}

} // namespace l0op
