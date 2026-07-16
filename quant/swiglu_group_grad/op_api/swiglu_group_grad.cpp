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
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SwigluGroupGrad);

const aclTensor* SwigluGroupGrad(const aclTensor* gradY, const aclTensor* x, const aclTensor* weightOptional,
                                 const aclTensor* yOriginOptional, const aclTensor* groupIndexOptional,
                                 float clampLimit, const aclTensor* gradXOut, const aclTensor* gradWeightOutOptional,
                                 aclOpExecutor* executor)
{
    L0_DFX(SwigluGroupGrad, gradY, x, weightOptional, yOriginOptional, groupIndexOptional, clampLimit, gradXOut,
           gradWeightOutOptional);
    OP_CHECK(gradXOut != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "gradXOut is nullptr."), return nullptr);
    OP_CHECK(weightOptional == nullptr || gradWeightOutOptional != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "gradWeightOutOptional is nullptr while weight is present."),
             return nullptr);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SwigluGroupGrad,
                                           OP_INPUT(gradY, x, weightOptional, yOriginOptional, groupIndexOptional),
                                           OP_OUTPUT(gradXOut, gradWeightOutOptional), OP_ATTR(clampLimit));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SwigluGroupGrad add to launcher failed."),
             return nullptr);
    return gradXOut;
}

} // namespace l0op
