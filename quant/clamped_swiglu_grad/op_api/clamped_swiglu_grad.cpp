/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "clamped_swiglu_grad.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ClampedSwigluGrad);

std::array<aclTensor*, CLAMPED_SWIGLU_GRAD_OUT_NUM> ClampedSwigluGrad(
    const aclTensor* gradOutput, const aclTensor* x, const aclTensor* weightOptional, const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional, float clampLimit, bool hasClamp, aclOpExecutor* executor)
{
    L0_DFX(ClampedSwigluGrad, gradOutput, x, weightOptional, yOriginOptional, groupIndexOptional, clampLimit, hasClamp);

    // Allocate gradXOut: shape = x.shape, dtype = gradOutput.dtype, format = ND
    auto gradXOut = executor->AllocTensor(x->GetViewShape(), gradOutput->GetDataType(), Format::FORMAT_ND);
    if (gradXOut == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc gradXOut tensor failed.");
        return {nullptr, nullptr};
    }

    // Determine whether weight is present
    bool isWeight = (weightOptional != nullptr);
    bool isYOrigin = (yOriginOptional != nullptr);
    bool isGroupIndex = (groupIndexOptional != nullptr);

    // Allocate gradWeightOutOptional when weight is present
    // When not present, allocate a dummy empty tensor (the kernel will ignore it)
    aclTensor* gradWeightOutOptional = nullptr;
    if (isWeight) {
        Shape gWeightShape({x->GetViewShape().GetDim(0), 1}); // (T, 1)
        gradWeightOutOptional = executor->AllocTensor(gWeightShape, DataType::DT_FLOAT, Format::FORMAT_ND);
        if (gradWeightOutOptional == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc gradWeightOutOptional tensor failed.");
            return {nullptr, nullptr};
        }
    } else {
        // Allocate a dummy shape-1 tensor for the kernel (unused)
        Shape dummyShape({1});
        gradWeightOutOptional = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, Format::FORMAT_ND);
    }

    // Launch kernel with all inputs (including optional ones as nullptr when not present)
    // The kernel uses tiling data flags (isWeight, hasClamp, isGroupIndex) to determine
    // which optional inputs are valid, and template parameters to compile-time prune unused paths.
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(
        ClampedSwigluGrad, OP_INPUT(grad_output, x, weight, y_origin, group_index), OP_OUTPUT(grad_x, grad_weight),
        OP_ATTR(clamp_limit));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        retAicore != ACLNN_SUCCESS, return {nullptr, nullptr}, "ClampedSwigluGrad ADD_TO_LAUNCHER_LIST_AICORE failed.");

    return {gradXOut, gradWeightOutOptional};
}

} // namespace l0op