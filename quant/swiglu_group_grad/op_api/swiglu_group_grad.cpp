/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "swiglu_group_grad.h"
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

OP_TYPE_REGISTER(SwigluGroupGrad);

aclnnStatus SwigluGroupGrad(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* weightOptional, const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional, float clampLimit, bool hasClamp,
    aclTensor* gradXOut, aclTensor* gradWeightOutOptional, aclOpExecutor* executor)
{
    L0_DFX(SwigluGroupGrad, gradY, x, weightOptional, yOriginOptional, groupIndexOptional, clampLimit, hasClamp);

    // When gradWeightOutOptional is nullptr, allocate a dummy for kernel compatibility
    if (gradWeightOutOptional == nullptr) {
        Shape dummyShape({1});
        gradWeightOutOptional = executor->AllocTensor(dummyShape, DataType::DT_FLOAT, Format::FORMAT_ND);
        if (gradWeightOutOptional == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc dummy gradWeightOut tensor failed.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    // Directly launch kernel with user output tensors (no intermediate allocation, no ViewCopy)
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(
        SwigluGroupGrad,
        OP_INPUT(gradY, x, weightOptional, yOriginOptional, groupIndexOptional),
        OP_OUTPUT(gradXOut, gradWeightOutOptional),
        OP_ATTR(clampLimit, hasClamp));
    OP_CHECK(retAicore == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SwigluGroupGrad ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

} // namespace l0op