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
 * \file bn3d_training_update.cpp
 * \brief
 */
#include "bn3d_training_update.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(Bn3dTrainingUpdate);

const std::array<aclTensor*, BN3D_TRAINING_UPDATE_OUT_NUM> Bn3dTrainingUpdate(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* scale,
    const aclTensor* offset, const aclTensor* mean, const aclTensor* variance, double factor, double epsilon,
    aclOpExecutor* executor)
{
    L0_DFX(Bn3dTrainingUpdate, x, sum, squareSum, scale, offset, mean, variance, factor, epsilon);

    auto y = executor->AllocTensor(x->GetViewShape(), x->GetDataType(), op::Format::FORMAT_ND);
    auto meanOut = executor->AllocTensor(mean->GetViewShape(), mean->GetDataType(), op::Format::FORMAT_ND);
    auto varianceOut = executor->AllocTensor(variance->GetViewShape(), variance->GetDataType(), op::Format::FORMAT_ND);
    auto batchMean = executor->AllocTensor(mean->GetViewShape(), mean->GetDataType(), op::Format::FORMAT_ND);
    auto batchVariance = executor->AllocTensor(variance->GetViewShape(), variance->GetDataType(), op::Format::FORMAT_ND);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        Bn3dTrainingUpdate, OP_INPUT(x, sum, squareSum, scale, offset, mean, variance),
        OP_OUTPUT(y, meanOut, varianceOut, batchMean, batchVariance),
        OP_ATTR(static_cast<float>(factor), static_cast<float>(epsilon)));
    const std::array<aclTensor*, BN3D_TRAINING_UPDATE_OUT_NUM> nullOuts = {
        nullptr, nullptr, nullptr, nullptr, nullptr};
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Bn3dTrainingUpdate ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullOuts);
    return {y, meanOut, varianceOut, batchMean, batchVariance};
}
} // namespace l0op
