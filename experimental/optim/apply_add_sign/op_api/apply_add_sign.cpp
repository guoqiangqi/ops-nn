/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file apply_add_sign.cpp
 * @brief ACLNN L0 API implementation for ApplyAddSign
 *
 * L0 API responsibilities: shape inference, kernel dispatch, scalar-to-tensor conversion.
 * L2 API responsibilities: parameter check, Contiguous/ViewCopy handling.
 *
 * Scalar parameters (lr, sign_decay, alpha, beta) are converted to 1-element tensors
 * and passed as kernel inputs. The kernel reads them from GM.
 *
 * var and m are inplace: the kernel writes back to the same GM addresses.
 * The kernel function signature is: (var, m, lr, sign_decay, alpha, beta, grad, workspace, tiling).
 */

#include "apply_add_sign.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAddSign);

static const std::initializer_list<op::DataType> SUPPORTED_DTYPES = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

static bool IsAiCoreSupport(const aclTensor* var)
{
    return CheckType(var->GetDataType(), SUPPORTED_DTYPES);
}

static std::pair<const aclTensor*, const aclTensor*> ApplyAddSignAiCore(
    const aclTensor* var, const aclTensor* m,
    const aclTensor* lr, const aclTensor* signDecay,
    const aclTensor* alpha, const aclTensor* beta,
    const aclTensor* grad,
    const aclTensor* varOut, const aclTensor* mOut,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAddSignAiCore, var, m, grad, varOut, mOut);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAddSign,
        OP_INPUT(var, m, lr, signDecay, alpha, beta, grad),
        OP_OUTPUT(varOut, mOut));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAddSignAiCore failed."),
        return std::make_pair(nullptr, nullptr));
    return std::make_pair(varOut, mOut);
}

std::pair<const aclTensor*, const aclTensor*> ApplyAddSign(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* lr,
    const aclTensor* signDecay,
    const aclTensor* alpha,
    const aclTensor* beta,
    const aclTensor* grad,
    aclOpExecutor* executor)
{
    if (!IsAiCoreSupport(var)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAddSign not supported: dtype=%d.",
                static_cast<int>(var->GetDataType()));
        return std::make_pair(nullptr, nullptr);
    }

    // For inplace: output tensors share the same storage as input tensors
    // AllocTensor with var's shape and dtype for output placeholders
    Shape outShape = var->GetViewShape();
    const aclTensor* varOut = executor->AllocTensor(outShape, var->GetDataType());
    const aclTensor* mOut = executor->AllocTensor(outShape, var->GetDataType());

    return ApplyAddSignAiCore(var, m, lr, signDecay, alpha, beta, grad,
                              varOut, mOut, executor);
}

} // namespace l0op
