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
 * \file apply_adagrad_dad.cpp
 * \brief ACLNN L0 API implementation for ApplyAdagradDAD
 *
 * L0 API responsibilities: kernel dispatch via ADD_TO_LAUNCHER_LIST_AICORE.
 * In-place semantics: OP_OUTPUT uses the same tensor variables as OP_INPUT
 * to inform the framework that input and output share the same memory.
 * This follows the ops-nn standard pattern for in-place operators.
 */

#include "apply_adagrad_dad.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAdagradDAD);

std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> ApplyAdagradDAD(const aclTensor* varRef,
                                                                                 const aclTensor* gradientAccumulatorRef,
                                                                                 const aclTensor* gradientSquaredAccumulatorRef,
                                                                                 const aclTensor* grad, const aclTensor* lr,
                                                                                 const aclTensor* l1, const aclTensor* l2,
                                                                                 const aclTensor* globalStep, bool useLocking,
                                                                                 aclOpExecutor* executor)
{
    L0_DFX(ApplyAdagradDAD, varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
           grad, lr, l1, l2, globalStep, useLocking);

    // OP_OUTPUT uses the same Ref tensors as OP_INPUT to establish in-place alias.
    // This tells the framework that input 0,1,2 and output 0,1,2 share the same memory.
    // The kernel will write results back to the same device memory addresses.
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdagradDAD,
        OP_INPUT(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
                 grad, lr, l1, l2, globalStep),
        OP_OUTPUT(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef),
        OP_ATTR(useLocking));

    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdagradDAD ADD_TO_LAUNCHER_LIST_AICORE failed.");
    }

    return std::tuple<const aclTensor*, const aclTensor*, const aclTensor*>(
        varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef);
}

}  // namespace l0op
